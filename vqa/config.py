"""Paths and settings shared by ingest, search, agent and evaluation."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = ROOT / "results"

# Ingest
SAMPLE_FPS = 1.0          # frames sampled per second for embedding and viewing
THUMB_WIDTH = 448         # stored keyframe width; ~150 image tokens per frame for the VLM
SHOT_THRESHOLD = 0.45     # 1 - HSV histogram correlation above this starts a new shot
MAX_SEGMENT_S = 8.0       # long shots are split so a hit points to a short time window

# Models
CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-16-SigLIP2:webli")  # "<arch>:<pretrained>" for open_clip
# "torch" or "onnx-int8" (1.5x faster indexing on CPU, see results/onnx_bench.json; run eval.onnx_bench first)
IMAGE_ENCODER = os.getenv("IMAGE_ENCODER", "torch")
TEXT_EMBED_MODEL ="sentence-transformers/all-MiniLM-L6-v2"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")  # see results/asr_compare.json
VAD_THRESHOLD = 0.15      # default 0.5 drops speech under loud music; see results/vad_threshold.json

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")
# Server-side refusal fallback (beta). Set USE_FALLBACKS=0 to call the plain Messages API.
USE_FALLBACKS = os.getenv("USE_FALLBACKS", "1") == "1"

# USD per million tokens, used only to report the cost of evaluation runs.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
}
