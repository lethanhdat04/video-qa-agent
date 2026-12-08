"""Zero-shot text-to-video retrieval on MSR-VTT 1k-A (1,000 clips, 1,000 captions).

Checks that the visual search component behaves as published CLIP numbers say it should,
and compares CLIP variants and the number of frames per clip on CPU.

  python -m eval.msrvtt --models ViT-B-32:openai ViT-B-16:openai ViT-B-16-SigLIP:webli
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from vqa import config
from vqa.embed import get_clip
from vqa.ingest import model_slug

DIR = config.DATA_DIR / "msrvtt"
N_FRAMES = 4  # CPU budget: 4,000 frames per model


def load_test() -> list[dict]:
    rows = json.loads((DIR / "msrvtt_test_1k.json").read_text(encoding="utf-8"))
    return [{"video": r["video_id"], "caption": r["caption"]} for r in rows]


def extract_videos(ids: set[str]) -> Path:
    out = DIR / "videos"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(DIR / "MSRVTT_Videos.zip") as z:
        for name in z.namelist():
            stem = Path(name).stem
            if stem in ids and not (out / Path(name).name).exists():
                (out / Path(name).name).write_bytes(z.read(name))
    return out


def clip_frames(path: Path, n: int = N_FRAMES) -> list[Image.Image]:
    """n frames at the centres of n equal chunks of the clip."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
        ok, f = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    frames = frames or [Image.new("RGB", (224, 224))]
    return (frames * n)[:n] if len(frames) < n else frames  # pad unreadable positions


def metrics(sim: np.ndarray) -> dict:
    """sim[i, j] = similarity of caption i and video j; the correct video for caption i is j = i."""
    order = np.argsort(-sim, axis=1)
    ranks = np.where(order == np.arange(len(sim))[:, None])[1] + 1
    return {"R@1": round(100 * np.mean(ranks <= 1), 1), "R@5": round(100 * np.mean(ranks <= 5), 1),
            "R@10": round(100 * np.mean(ranks <= 10), 1), "MdR": float(np.median(ranks)),
            "MnR": round(float(np.mean(ranks)), 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["ViT-B-32:openai"])
    args = p.parse_args()

    test = load_test()
    vids = [t["video"] for t in test]
    video_dir = extract_videos(set(vids))
    frames = [clip_frames(video_dir / f"{v}.mp4") for v in tqdm(vids, desc="decode")]

    results = []
    for name in args.models:
        cache = DIR / f"frames_{model_slug(name)}.npy"
        model = get_clip(name)
        t0 = time.perf_counter()
        if cache.exists():
            emb, img_per_s = np.load(cache), None
        else:
            flat = [im for fs in frames for im in fs]
            emb = model.images(flat).reshape(len(frames), N_FRAMES, -1)
            img_per_s = round(len(flat) / (time.perf_counter() - t0), 1)
            np.save(cache, emb)
        txt = model.texts([t["caption"] for t in test])
        for n in (1, 2, 4):
            pick = np.linspace(0, N_FRAMES - 1, n).round().astype(int) if n > 1 else [N_FRAMES // 2]
            v = emb[:, pick].mean(axis=1)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            row = {"model": name, "frames": n, **metrics(txt @ v.T), "images_per_s_cpu": img_per_s}
            results.append(row)
            print(row)

    out = config.RESULTS_DIR / "msrvtt_1k.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
