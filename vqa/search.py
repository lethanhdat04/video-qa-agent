"""Temporal search over one indexed video.

Every result is a segment (a shot, or an at most 8 s piece of a long shot) with its time span,
its best-matching keyframe and the transcript lines that overlap it.

- visual: CLIP text embedding vs. keyframe embeddings, segment score = best frame
- speech: BM25 + MiniLM over transcript lines, fused with reciprocal rank fusion (RRF),
          projected onto the segments each line overlaps
- hybrid: RRF of the visual and speech rankings
"""
import json
import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .embed import embed_texts, get_clip
from .ingest import model_slug

RRF_K = 60
SPEECH_MIN_COS = 0.35  # MiniLM cosine below this is treated as "not about this line"
STOP = set("a an the of to in on at is are was were be and or for with by it this that what who "
           "how does do did when where which why there their his her its from as into".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP]


def rrf(rankings: list[list[int]], top: int = 50) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking[:top]):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    return scores


@dataclass
class Hit:
    segment_id: int
    start: float
    end: float
    score: float
    frame_id: int
    transcript: str = ""
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"segment_id": self.segment_id, "start": self.start, "end": self.end,
                "score": round(self.score, 4), "frame_id": self.frame_id,
                "transcript": self.transcript, "sources": self.sources}


class VideoIndex:
    def __init__(self, video_id: str, clip_model: str = config.CLIP_MODEL, emb_variant: str = ""):
        """`emb_variant` selects frame embeddings computed another way for the same model,
        e.g. "_ort-int8" for the quantized ONNX encoder; text queries always use PyTorch."""
        self.dir = config.INDEX_DIR / video_id
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.video_id = video_id
        self.clip_model = clip_model
        self.frame_times = np.array(self.meta["frame_times"])
        self.segments = self.meta["segments"]
        self.transcript = self.meta["transcript"]
        self.frame_emb = np.load(self.dir / f"clip_{model_slug(clip_model)}{emb_variant}.npy").astype(np.float32)
        self.seg_of_frame = np.zeros(len(self.frame_times), dtype=int)
        for s in self.segments:
            self.seg_of_frame[s["frame_ids"]] = s["id"]

    @property
    def duration(self) -> float:
        return self.meta["duration"]

    def frame_path(self, frame_id: int):
        return self.dir / "frames" / f"{frame_id:05d}.jpg"

    # ---- transcript side -------------------------------------------------
    @cached_property
    def _bm25(self):
        return BM25Okapi([tokenize(t["text"]) or ["_"] for t in self.transcript]) if self.transcript else None

    @cached_property
    def _line_emb(self) -> np.ndarray:
        return embed_texts([t["text"] for t in self.transcript])

    def transcript_between(self, start: float, end: float) -> list[dict]:
        return [t for t in self.transcript if t["end"] > start and t["start"] < end]

    def _speech_line_ranking(self, query: str) -> list[int]:
        """Transcript lines that plausibly match: a shared keyword or a close sentence embedding.

        Without this filter every line gets a dense rank, so a query about something visual
        still drags arbitrary speech into the hybrid ranking."""
        if not self.transcript:
            return []
        bm25 = self._bm25.get_scores(tokenize(query))
        dense = self._line_emb @ embed_texts([query])[0]
        bm25_rank = [int(i) for i in np.argsort(-bm25) if bm25[i] > 0]
        dense_rank = [int(i) for i in np.argsort(-dense) if dense[i] >= SPEECH_MIN_COS]
        fused = rrf([bm25_rank, dense_rank])
        return sorted(fused, key=fused.get, reverse=True)

    def _segments_overlapping(self, start: float, end: float) -> list[int]:
        return [s["id"] for s in self.segments if s["end"] > start and s["start"] < end]

    # ---- rankings over segments -----------------------------------------
    def visual_scores(self, query: str) -> np.ndarray:
        q = get_clip(self.clip_model).texts([query])[0]
        frame_sims = self.frame_emb @ q
        seg_scores = np.full(len(self.segments), -1.0)
        np.maximum.at(seg_scores, self.seg_of_frame, frame_sims)
        return seg_scores

    def visual_ranking(self, query: str) -> list[int]:
        return list(np.argsort(-self.visual_scores(query)))

    def speech_ranking(self, query: str) -> list[int]:
        ranking, seen = [], set()
        for line in self._speech_line_ranking(query):
            t = self.transcript[line]
            for sid in self._segments_overlapping(t["start"], t["end"]):
                if sid not in seen:
                    seen.add(sid)
                    ranking.append(sid)
        return ranking

    def search(self, query: str, mode: str = "hybrid", k: int = 5, nms_gap: float = 1.0) -> list[Hit]:
        if mode == "visual":
            scores = self.visual_scores(query)
            ranked = {int(i): float(scores[i]) for i in np.argsort(-scores)[:50]}
            sources = {i: ["visual"] for i in ranked}
        elif mode == "speech":
            ranking = self.speech_ranking(query)
            ranked = rrf([ranking])
            sources = {i: ["speech"] for i in ranked}
        elif mode == "hybrid":
            vis, sp = self.visual_ranking(query), self.speech_ranking(query)
            ranked = rrf([vis, sp])
            top_v, top_s = set(vis[:50]), set(sp[:50])
            sources = {i: [n for n, s in (("visual", top_v), ("speech", top_s)) if i in s] for i in ranked}
        else:
            raise ValueError(f"unknown mode {mode!r}")

        q_emb = None
        hits: list[Hit] = []
        for sid in sorted(ranked, key=ranked.get, reverse=True):
            seg = self.segments[sid]
            # temporal non-maximum suppression: skip segments touching an already selected one
            if any(seg["start"] < h.end + nms_gap and seg["end"] > h.start - nms_gap for h in hits):
                continue
            if q_emb is None:
                q_emb = get_clip(self.clip_model).texts([query])[0]
            best_frame = max(seg["frame_ids"], key=lambda f: float(self.frame_emb[f] @ q_emb))
            text = " ".join(t["text"] for t in self.transcript_between(seg["start"], seg["end"]))
            hits.append(Hit(sid, seg["start"], seg["end"], ranked[sid], int(best_frame), text, sources[sid]))
            if len(hits) == k:
                break
        return hits
