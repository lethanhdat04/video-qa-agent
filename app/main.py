"""Small web demo: search a video and ask questions, results jump to the timestamp.

  uvicorn app.main:app --port 8000
"""
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from vqa import config
from vqa.agent import run_agent, run_baseline
from vqa.search import VideoIndex

app = FastAPI(title="Video Search & QA")
STATIC = Path(__file__).parent / "static"


@lru_cache(maxsize=8)
def get_index(video_id: str) -> VideoIndex:
    if not (config.INDEX_DIR / video_id / "meta.json").exists():
        raise HTTPException(404, f"video {video_id!r} is not indexed")
    return VideoIndex(video_id)


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/videos")
def videos():
    out = []
    for meta in sorted(config.INDEX_DIR.glob("*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        out.append({"id": m["video_id"], "duration": m["duration"], "segments": len(m["segments"]),
                    "has_speech": bool(m["transcript"])})
    return out


@app.get("/api/search")
def search(video: str, q: str, mode: str = "hybrid", k: int = 6):
    if mode not in ("visual", "speech", "hybrid"):
        raise HTTPException(400, "mode must be visual, speech or hybrid")
    return [{**h.to_dict(), "frame_url": f"/frames/{video}/{h.frame_id}"}
            for h in get_index(video).search(q, mode=mode, k=max(1, min(k, 20)))]


class Ask(BaseModel):
    video: str
    question: str
    system: str = "agent"


@app.post("/api/ask")
def ask(body: Ask):
    fn = run_baseline if body.system == "baseline" else run_agent
    return fn(get_index(body.video), body.question).to_dict()


@app.get("/frames/{video}/{frame_id}")
def frame(video: str, frame_id: int):
    path = get_index(video).frame_path(frame_id)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/media/{video}")
def media(video: str):
    return FileResponse(get_index(video).meta["path"])
