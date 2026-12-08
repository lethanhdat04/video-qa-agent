"""Video question answering: a tool-calling agent and a single-step RAG baseline.

Both end with the same `submit_answer` tool, so they are scored the same way.
Evidence the model cites is checked against what it actually inspected (see `grounded`).
"""
import base64
import json
from dataclasses import dataclass, field

from .llm import Claude
from .search import VideoIndex

MAX_STEPS = 8
MAX_FRAMES_PER_VIEW = 6


def fmt_t(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


SPAN = {
    "type": "object",
    "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
    "required": ["start", "end"],
    "additionalProperties": False,
}

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": "Submit the final answer. Call this exactly once, when you are done.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "Short answer in one or two sentences."},
            "choice": {"type": "string", "enum": ["A", "B", "C", "D", "N/A"],
                       "description": "Letter of the chosen option for multiple-choice questions, else N/A."},
            "evidence": {"type": "array", "items": SPAN,
                         "description": "Time spans (seconds) that support the answer."},
        },
        "required": ["answer", "choice", "evidence"],
        "additionalProperties": False,
    },
}

AGENT_TOOLS = [
    {
        "name": "search_video",
        "description": (
            "Search the video and return the best-matching segments with time spans and the speech "
            "that overlaps them. mode=visual matches what is on screen (CLIP), mode=speech matches "
            "the transcript, mode=hybrid fuses both. Queries describing visible things work best "
            "as short captions, e.g. 'a robot hand on a bridge'."),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "mode": {"type": "string", "enum": ["visual", "speech", "hybrid"]},
                "k": {"type": "integer", "description": "Number of segments, 1-8."},
            },
            "required": ["query", "mode", "k"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_frames",
        "description": "Look at evenly spaced keyframes between start and end (seconds). count is 1-6.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"start": {"type": "number"}, "end": {"type": "number"},
                           "count": {"type": "integer"}},
            "required": ["start", "end", "count"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_transcript",
        "description": "Read the speech transcript between start and end (seconds).",
        "strict": True,
        "input_schema": {"type": "object", "properties": SPAN["properties"],
                         "required": ["start", "end"], "additionalProperties": False},
    },
    SUBMIT_TOOL,
]

AGENT_SYSTEM = """You answer questions about one video by investigating it with tools.
The video is {duration:.0f} seconds long ({dur_fmt}). {speech_note}
Work like this:
1. Search for the moment the question is about. Try both visual and speech search when unsure.
2. Look at the frames of the candidate segments before answering anything about what is visible.
   Search scores are only hints; candidates are often wrong.
3. For questions about order or what happens before/after, inspect the neighbouring time ranges.
4. Call submit_answer once. Cite as evidence only time spans you actually viewed or read.
You have at most {max_steps} tool rounds."""

BLIND_SYSTEM = """You answer questions about a short open movie without being able to watch it.
Answer from what you already know, or make your best guess. Call submit_answer once with an empty evidence list."""

BASELINE_SYSTEM = """You answer questions about one video. You are given the {k} segments that a
search engine retrieved for the question, with keyframes and speech. Answer from this material only.
Call submit_answer once and cite as evidence the spans of the segments you used."""


def image_block(path) -> dict:
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def overlaps(a: dict, b: dict, tol: float = 1.0) -> bool:
    return a["start"] < b["end"] + tol and a["end"] > b["start"] - tol


@dataclass
class Result:
    answer: str = ""
    choice: str = "N/A"
    evidence: list[dict] = field(default_factory=list)
    inspected: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    error: str = ""

    @property
    def grounded(self) -> float | None:
        """Share of cited evidence spans that overlap something the model actually inspected."""
        if not self.evidence:
            return None
        ok = sum(any(overlaps(e, s) for s in self.inspected) for e in self.evidence)
        return ok / len(self.evidence)

    def to_dict(self) -> dict:
        return {"answer": self.answer, "choice": self.choice, "evidence": self.evidence,
                "grounded": self.grounded, "inspected": self.inspected, "trace": self.trace,
                "usage": self.usage, "error": self.error}


class Tools:
    def __init__(self, index: VideoIndex):
        self.index = index
        self.inspected: list[dict] = []

    def search_video(self, query: str, mode: str, k: int):
        hits = self.index.search(query, mode=mode, k=max(1, min(int(k), 8)))
        return json.dumps([{"start": h.start, "end": h.end, "time": f"{fmt_t(h.start)}-{fmt_t(h.end)}",
                            "score": round(h.score, 3), "speech": h.transcript[:300]} for h in hits])

    def view_frames(self, start: float, end: float, count: int):
        idx = self.index
        start, end = max(0.0, float(start)), min(float(end), idx.duration)
        if end <= start:
            end = start + 1.0
        count = max(1, min(int(count), MAX_FRAMES_PER_VIEW))
        times = [start + (end - start) * (i + 0.5) / count for i in range(count)]
        frame_ids = sorted({int(abs(idx.frame_times - t).argmin()) for t in times})
        self.inspected.append({"start": start, "end": end})
        blocks = []
        for f in frame_ids:
            t = float(idx.frame_times[f])
            blocks.append({"type": "text", "text": f"frame at {t:.0f}s ({fmt_t(t)})"})
            blocks.append(image_block(idx.frame_path(f)))
        return blocks

    def read_transcript(self, start: float, end: float):
        self.inspected.append({"start": float(start), "end": float(end)})
        lines = self.index.transcript_between(float(start), float(end))
        if not lines:
            return "(no speech in this range)"
        return "\n".join(f"[{fmt_t(t['start'])}-{fmt_t(t['end'])}] {t['text']}" for t in lines)

    def run(self, name: str, args: dict):
        return getattr(self, name)(**args)


def _finish(result: Result, args: dict) -> Result:
    result.answer = args.get("answer", "")
    result.choice = args.get("choice", "N/A")
    result.evidence = [{"start": float(e["start"]), "end": float(e["end"])} for e in args.get("evidence", [])]
    return result


def run_agent(index: VideoIndex, question: str, llm: Claude | None = None,
              max_steps: int = MAX_STEPS) -> Result:
    llm = llm or Claude()
    tools = Tools(index)
    has_speech = bool(index.transcript)
    system = AGENT_SYSTEM.format(
        duration=index.duration, dur_fmt=fmt_t(index.duration), max_steps=max_steps,
        speech_note="It has speech; a transcript is available." if has_speech else "It has no usable speech.")
    messages = [{"role": "user", "content": question}]
    result = Result()

    for step in range(max_steps + 1):
        if step == max_steps:  # last round: tool results are the final user turn, add the nudge to it
            messages[-1]["content"].append({"type": "text", "text": "Tool budget used up. Call submit_answer now."})
        response = llm.create(system=system, messages=messages, tools=AGENT_TOOLS)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            result.error = "refusal"
            break
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Please call submit_answer with your final answer."}]})
            continue
        submit = next((c for c in calls if c.name == "submit_answer"), None)
        if submit:
            _finish(result, submit.input)
            break
        tool_results = []
        for call in calls:
            result.trace.append({"step": step, "tool": call.name, "input": call.input})
            try:
                content = tools.run(call.name, call.input)
                tool_results.append({"type": "tool_result", "tool_use_id": call.id, "content": content})
            except Exception as e:  # report tool errors to the model instead of crashing the run
                tool_results.append({"type": "tool_result", "tool_use_id": call.id,
                                     "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": tool_results})
    else:
        result.error = "no answer"

    result.inspected = tools.inspected
    result.usage = llm.usage.to_dict(llm.model)
    return result


def run_blind(index: VideoIndex, question: str, llm: Claude | None = None) -> Result:
    """Control: the question and the film's title only, no access to the video.
    Measures how much the model already knows about these public films."""
    llm = llm or Claude()
    title = index.video_id.replace("_", " ").title()
    messages = [{"role": "user", "content": f"Film: {title}\n{question}"}]
    result = Result()
    for _ in range(2):
        response = llm.create(system=BLIND_SYSTEM, messages=messages, tools=[SUBMIT_TOOL])
        submit = next((b for b in response.content if b.type == "tool_use"), None)
        if submit:
            _finish(result, submit.input)
            break
        messages += [{"role": "assistant", "content": response.content},
                     {"role": "user", "content": "Please call submit_answer."}]
    else:
        result.error = "no answer"
    result.usage = llm.usage.to_dict(llm.model)
    return result


def run_baseline(index: VideoIndex, question: str, llm: Claude | None = None, k: int = 3,
                 frames_per_hit: int = 2) -> Result:
    """Single-step RAG: hybrid search on the question, then one call with the retrieved material."""
    llm = llm or Claude()
    hits = index.search(question, mode="hybrid", k=k)
    content: list[dict] = []
    for h in hits:
        seg = index.segments[h.segment_id]
        ids = seg["frame_ids"]
        picks = sorted({h.frame_id, ids[len(ids) // 2]})[:frames_per_hit]
        content.append({"type": "text", "text": f"Segment {fmt_t(h.start)}-{fmt_t(h.end)} "
                                                f"(start={h.start}, end={h.end}). Speech: {h.transcript or '(none)'}"})
        content += [image_block(index.frame_path(f)) for f in picks]
    content.append({"type": "text", "text": f"Question: {question}"})
    result = Result(inspected=[{"start": h.start, "end": h.end} for h in hits])

    messages = [{"role": "user", "content": content}]
    for _ in range(2):
        response = llm.create(system=BASELINE_SYSTEM.format(k=k), messages=messages, tools=[SUBMIT_TOOL])
        submit = next((b for b in response.content if b.type == "tool_use"), None)
        if submit:
            _finish(result, submit.input)
            break
        messages += [{"role": "assistant", "content": response.content},
                     {"role": "user", "content": "Please call submit_answer."}]
    else:
        result.error = "no answer"
    result.usage = llm.usage.to_dict(llm.model)
    return result
