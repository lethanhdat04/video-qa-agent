"""Frame sampling and shot segmentation with OpenCV (no ffmpeg binary needed)."""
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Segment:
    id: int
    start: float
    end: float
    frame_ids: list[int]


def sample_frames(path: Path, fps: float = 1.0):
    """Yield (time_s, BGR frame) at roughly `fps` frames per second."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(native_fps / fps))
    i = 0
    try:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i / native_fps, frame
            i += 1
    finally:
        cap.release()


def video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return n / fps


def hsv_histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def shot_boundaries(hists: list[np.ndarray], threshold: float) -> list[int]:
    """Indices i where frame i starts a new shot (frame 0 always does)."""
    cuts = [0]
    for i in range(1, len(hists)):
        corr = cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL)
        if 1.0 - corr > threshold:
            cuts.append(i)
    return cuts


def build_segments(times: list[float], cuts: list[int], frame_period: float,
                   max_len: float) -> list[Segment]:
    """Turn shot cuts into segments no longer than `max_len` seconds."""
    per_segment = max(1, int(round(max_len / frame_period)))
    bounds = cuts + [len(times)]
    segments: list[Segment] = []
    for a, b in pairwise(bounds):
        for s in range(a, b, per_segment):
            ids = list(range(s, min(s + per_segment, b)))
            segments.append(Segment(
                id=len(segments),
                start=round(times[ids[0]], 2),
                end=round(times[ids[-1]] + frame_period, 2),
                frame_ids=ids,
            ))
    return segments
