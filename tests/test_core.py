"""Unit tests that need no video, no model download and no API key."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from vqa import agent as agent_mod
from vqa import config, search
from vqa.video import build_segments, shot_boundaries

# ---- segmentation ----------------------------------------------------------

def test_long_shots_are_split_and_spans_are_contiguous():
    times = [float(t) for t in range(20)]
    segs = build_segments(times, cuts=[0, 5], frame_period=1.0, max_len=8.0)
    assert [(s.start, s.end) for s in segs] == [(0, 5), (5, 13), (13, 20)]
    assert sum(len(s.frame_ids) for s in segs) == 20


def test_shot_boundary_on_histogram_change():
    a, b = np.zeros(256, np.float32), np.zeros(256, np.float32)
    a[:10], b[200:] = 1, 1
    assert shot_boundaries([a, a, b, b], threshold=0.45) == [0, 2]


# ---- ranking ---------------------------------------------------------------

def test_rrf_rewards_items_ranked_high_in_both_lists():
    scores = search.rrf([[1, 2, 3], [3, 1, 2]])
    assert max(scores, key=scores.get) == 1
    assert scores[1] > scores[2]


class FakeClip:
    """Maps a query to a fixed direction so visual search is deterministic."""
    def texts(self, texts):
        v = np.zeros((1, 4), np.float32)
        v[0, 0 if "robot" in texts[0] else 1] = 1
        return v


@pytest.fixture
def tiny_index(tmp_path, monkeypatch):
    vid = tmp_path / "vid"
    (vid / "frames").mkdir(parents=True)
    times = list(range(12))
    meta = {
        "video_id": "vid", "duration": 12.0, "frame_times": times,
        "segments": [{"id": i, "start": i * 2.0, "end": i * 2.0 + 2, "frame_ids": [2 * i, 2 * i + 1]}
                     for i in range(6)],
        "transcript": [{"start": 8.0, "end": 10.0, "text": "the robot is broken"},
                       {"start": 0.5, "end": 1.5, "text": "good morning"}],
    }
    (vid / "meta.json").write_text(json.dumps(meta))
    emb = np.zeros((12, 4), np.float16)
    emb[:, 1] = 0.1
    emb[3, 0] = 1.0   # robot visible at t=3  (segment 1)
    emb[5, 0] = 0.9   # and at t=5            (segment 2, adjacent to segment 1)
    emb[10, 0] = 0.5  # and at t=10           (segment 5)
    np.save(vid / "clip_m_x.npy", emb)
    for f in range(12):
        (vid / "frames" / f"{f:05d}.jpg").write_bytes(b"\xff\xd8fake")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(search, "get_clip", lambda name: FakeClip())
    monkeypatch.setattr(search, "embed_texts",
                        lambda texts: np.array([[1.0, 0] if "robot" in t else [0, 1.0] for t in texts]))
    return search.VideoIndex("vid", clip_model="m:x")


def test_visual_search_suppresses_adjacent_segments(tiny_index):
    hits = tiny_index.search("a robot", mode="visual", k=3)
    assert hits[0].segment_id == 1 and hits[0].frame_id == 3
    # segment 2 touches segment 1, so temporal NMS skips it
    assert 2 not in [h.segment_id for h in hits]


def test_speech_search_maps_lines_to_segments(tiny_index):
    hits = tiny_index.search("robot broken", mode="speech", k=1)
    assert (hits[0].start, hits[0].end) == (8.0, 10.0)
    assert "robot" in hits[0].transcript


def test_hybrid_marks_sources(tiny_index):
    hits = tiny_index.search("robot", mode="hybrid", k=6)
    assert any(set(h.sources) == {"visual", "speech"} for h in hits)


# ---- agent loop ------------------------------------------------------------

def block(type_, **kw):
    return SimpleNamespace(type=type_, **kw)


class FakeLLM:
    """Replays scripted responses and records the messages it was sent."""
    model = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.usage = SimpleNamespace(to_dict=lambda model: {"calls": len(self.sent)})

    def create(self, *, system, messages, tools, max_tokens=8000):
        self.sent.append([dict(m) for m in messages])
        content = self.script.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return SimpleNamespace(content=content, stop_reason=stop)


def test_agent_runs_tools_then_submits(tiny_index):
    llm = FakeLLM([
        [block("tool_use", id="1", name="search_video", input={"query": "robot", "mode": "visual", "k": 2})],
        [block("tool_use", id="2", name="view_frames", input={"start": 2, "end": 4, "count": 2})],
        [block("tool_use", id="3", name="submit_answer",
               input={"answer": "a robot", "choice": "B", "evidence": [{"start": 2, "end": 4},
                                                                      {"start": 100, "end": 110}]})],
    ])
    result = agent_mod.run_agent(tiny_index, "What is shown?", llm=llm)
    assert result.choice == "B"
    assert [t["tool"] for t in result.trace] == ["search_video", "view_frames"]
    assert result.grounded == 0.5  # the second evidence span was never inspected
    # the view_frames result carried images back to the model
    tool_result = llm.sent[2][-1]["content"][0]
    assert any(b["type"] == "image" for b in tool_result["content"])


def test_agent_reports_tool_errors_and_forces_answer_at_budget(tiny_index):
    bad = [block("tool_use", id=str(i), name="view_frames", input={"start": 0, "end": 1, "count": "x"})
           for i in range(3)]
    llm = FakeLLM([[bad[0]], [bad[1]],
                   [block("tool_use", id="9", name="submit_answer",
                          input={"answer": "unsure", "choice": "N/A", "evidence": []})]])
    result = agent_mod.run_agent(tiny_index, "q", llm=llm, max_steps=2)
    assert result.answer == "unsure" and result.grounded is None
    last_user = llm.sent[-1][-1]["content"]
    assert last_user[0]["is_error"] is True
    assert "budget" in last_user[-1]["text"]
