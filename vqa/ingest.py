"""Index one video: sampled keyframes, shot segments, CLIP embeddings and a transcript.

Output in data/index/<video_id>/:
  meta.json              frame times, segments, transcript, timings
  frames/<n>.jpg         keyframe thumbnails (what the agent "sees")
  clip_<model>.npy       one normalized embedding per keyframe
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config
from .embed import get_clip
from .video import build_segments, hsv_histogram, sample_frames, shot_boundaries, video_duration


def model_slug(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def load_audio(path: Path, rate: int = 16000) -> np.ndarray:
    """Decode the audio track to 16 kHz mono float32 with PyAV.

    Done here rather than by faster-whisper, whose own decoder passes an argument
    that recent PyAV versions no longer accept."""
    import av

    chunks = []
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(path: Path, model_name: str, vad: bool = True, audio: np.ndarray | None = None) -> list[dict]:
    """Speech segments timed by their first and last word.

    Whisper's segment-level times can stretch across long silences (one 3 s line came back
    spanning 70 s), which made speech hits point at the wrong moment; word times are tight."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(load_audio(path) if audio is None else audio, language="en",
                                   vad_filter=vad, vad_parameters={"threshold": config.VAD_THRESHOLD},
                                   beam_size=5, word_timestamps=True)
    out = []
    for s in segments:
        words = [w for w in (s.words or []) if w.word.strip()]
        if not s.text.strip() or not words:
            continue
        out.append({"start": round(words[0].start, 2), "end": round(words[-1].end, 2), "text": s.text.strip()})
    return out


def transcribe_existing(video_id: str, model_name: str = config.WHISPER_MODEL) -> Path:
    """Redo only the transcript of an indexed video."""
    out = config.INDEX_DIR / video_id
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    meta["transcript"] = transcribe(Path(meta["path"]), model_name)
    meta["timings"]["asr_s"] = round(time.perf_counter() - t0, 1)
    meta["asr_model"] = model_name
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def ingest(video_path: Path, video_id: str | None = None, clip_model: str = config.CLIP_MODEL,
           with_asr: bool = True) -> Path:
    video_id = video_id or video_path.stem
    out = config.INDEX_DIR / video_id
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    t0 = time.perf_counter()
    times, hists, thumbs = [], [], []
    for t, frame in sample_frames(video_path, config.SAMPLE_FPS):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (config.THUMB_WIDTH, round(h * config.THUMB_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(frames_dir / f"{len(times):05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        times.append(round(t, 2))
        hists.append(hsv_histogram(small))
        thumbs.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    timings["decode_s"] = round(time.perf_counter() - t0, 1)

    period = 1.0 / config.SAMPLE_FPS
    cuts = shot_boundaries(hists, config.SHOT_THRESHOLD)
    segments = build_segments(times, cuts, period, config.MAX_SEGMENT_S)

    t0 = time.perf_counter()
    if config.IMAGE_ENCODER == "onnx-int8":
        from .onnx_encoder import OnnxImageEncoder
        encoder = OnnxImageEncoder(clip_model, int8=True)
    else:
        encoder = get_clip(clip_model)
    emb = encoder.images(thumbs)
    np.save(out / f"clip_{model_slug(clip_model)}.npy", emb.astype(np.float16))
    timings[f"clip_{model_slug(clip_model)}_s"] = round(time.perf_counter() - t0, 1)

    transcript = []
    if with_asr:
        t0 = time.perf_counter()
        transcript = transcribe(video_path, config.WHISPER_MODEL)
        timings["asr_s"] = round(time.perf_counter() - t0, 1)

    meta = {
        "video_id": video_id,
        "image_encoder": config.IMAGE_ENCODER,
        "path": str(video_path.resolve()),
        "duration": round(video_duration(video_path), 2),
        "sample_fps": config.SAMPLE_FPS,
        "frame_times": times,
        "shots": len(cuts),
        "segments": [s.__dict__ for s in segments],
        "transcript": transcript,
        "timings": timings,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def embed_existing(video_id: str, clip_model: str) -> Path:
    """Add embeddings from another CLIP model to an already ingested video (for model comparison)."""
    out = config.INDEX_DIR / video_id
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    frames = [Image.open(out / "frames" / f"{i:05d}.jpg").convert("RGB") for i in range(len(meta["frame_times"]))]
    t0 = time.perf_counter()
    emb = get_clip(clip_model).images(frames)
    np.save(out / f"clip_{model_slug(clip_model)}.npy", emb.astype(np.float16))
    meta["timings"][f"clip_{model_slug(clip_model)}_s"] = round(time.perf_counter() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out
