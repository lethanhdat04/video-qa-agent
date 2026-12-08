"""Temporal retrieval on the hand-annotated long-video queries (eval/data/queries.jsonl).

A query is a hit at k if any of the top-k returned segments overlaps a ground-truth span
(1 s tolerance, the keyframe sampling period).

  python -m eval.retrieval --models ViT-B-32:openai ViT-B-16-SigLIP:webli
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from vqa import config
from vqa.search import VideoIndex

QUERIES = config.ROOT / "eval" / "data" / "queries.jsonl"
TOL = 1.0


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_hit_rank(hits, spans) -> int | None:
    for rank, h in enumerate(hits, 1):
        if any(h.start < e + TOL and h.end > s - TOL for s, e in spans):
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict:
    r = np.array([x if x else 10**6 for x in ranks])
    return {"n": len(r), "R@1": round(100 * float(np.mean(r <= 1)), 1), "R@5": round(100 * float(np.mean(r <= 5)), 1),
            "MRR": round(float(np.mean([1 / x if x else 0 for x in ranks])), 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[config.CLIP_MODEL])
    p.add_argument("--modes", nargs="+", default=["visual", "speech", "hybrid"])
    args = p.parse_args()

    queries = load_jsonl(QUERIES)
    rows = []
    for model in args.models:
        indexes = {}
        for mode in args.modes:
            by_type = defaultdict(list)
            for q in queries:
                idx = indexes.setdefault(q["video"], VideoIndex(q["video"], clip_model=model))
                rank = first_hit_rank(idx.search(q["query"], mode=mode, k=10), q["spans"])
                by_type["all"].append(rank)
                by_type[q["type"]].append(rank)
            for qtype, ranks in by_type.items():
                row = {"model": model, "mode": mode, "query_type": qtype, **summarize(ranks)}
                rows.append(row)
                print(row)
    # merge with earlier runs so models can be evaluated in separate processes
    out = config.RESULTS_DIR / "retrieval.json"
    out.parent.mkdir(exist_ok=True)
    keep = [r for r in (json.loads(out.read_text()) if out.exists() else [])
            if (r["model"], r["mode"]) not in {(m, mo) for m in args.models for mo in args.modes}]
    out.write_text(json.dumps(keep + rows, indent=1))


if __name__ == "__main__":
    main()
