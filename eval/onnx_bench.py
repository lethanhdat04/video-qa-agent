"""PyTorch vs. ONNX Runtime (fp32 and INT8) for the SigLIP 2 image tower on CPU.

Measures model-only throughput and latency, embedding agreement with PyTorch, end-to-end
indexing time for the three films, and whether visual search quality survives quantization.

  python -m eval.onnx_bench
"""
import json
import statistics
import time

import numpy as np
import torch
from PIL import Image

from eval.retrieval import QUERIES, first_hit_rank, load_jsonl, summarize
from vqa import config
from vqa.embed import get_clip
from vqa.ingest import model_slug
from vqa.onnx_encoder import OnnxImageEncoder, export, onnx_path
from vqa.search import VideoIndex

MODEL = config.CLIP_MODEL
VIDEOS = ["tears_of_steel", "elephants_dream", "big_buck_bunny"]


def frames(video_id: str) -> list[Image.Image]:
    d = config.INDEX_DIR / video_id
    n = len(json.loads((d / "meta.json").read_text(encoding="utf-8"))["frame_times"])
    return [Image.open(d / "frames" / f"{i:05d}.jpg").convert("RGB") for i in range(n)]


def timed(fn, x, repeats: int) -> list[float]:
    fn(x)  # warm-up
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        out.append(time.perf_counter() - t0)
    return out


def main() -> None:
    export(MODEL)
    clip = get_clip(MODEL)
    sample = frames("tears_of_steel")[::3][:128]
    pixels = torch.stack([clip.preprocess(im) for im in sample])

    @torch.inference_mode()
    def torch_run(x):
        return torch.nn.functional.normalize(clip.model.encode_image(x), dim=-1).numpy()

    onnx_engines = {"onnxruntime_fp32": dict(int8=False), "onnxruntime_int8_naive": dict(int8=True, naive=True),
                    "onnxruntime_int8_fc2_fp32": dict(int8=True)}
    engines = {"pytorch_fp32": lambda x: torch_run(torch.from_numpy(x))}
    for name, kw in onnx_engines.items():
        sess = OnnxImageEncoder(MODEL, **kw).session
        engines[name] = lambda x, s=sess: s.run(None, {"pixels": x})[0]

    x32, x1 = pixels[:32].numpy(), pixels[:1].numpy()
    reference = np.concatenate([torch_run(pixels[i:i + 32]) for i in range(0, len(pixels), 32)])
    rows = []
    for name, fn in engines.items():
        batch_s = timed(fn, x32, repeats=3)
        single_s = timed(fn, x1, repeats=15)
        emb = np.concatenate([fn(pixels[i:i + 32].numpy()) for i in range(0, len(pixels), 32)])
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        cos = (emb * reference).sum(axis=1)
        rows.append({"engine": name,
                     "images_per_s_batch32": round(32 / statistics.median(batch_s), 1),
                     "latency_ms_batch1": round(1000 * statistics.median(single_s), 1),
                     "cosine_vs_pytorch_mean": round(float(cos.mean()), 5),
                     "cosine_vs_pytorch_min": round(float(cos.min()), 5)})
        print(rows[-1], flush=True)

    # End-to-end indexing of the three films (preprocessing included), then search quality.
    encoders = {"pytorch_fp32": clip,
                "onnxruntime_int8_naive": OnnxImageEncoder(MODEL, int8=True, naive=True),
                "onnxruntime_int8_fc2_fp32": OnnxImageEncoder(MODEL, int8=True)}
    variants = {"pytorch_fp32": "", "onnxruntime_int8_naive": "_ort-int8-naive",
                "onnxruntime_int8_fc2_fp32": "_ort-int8"}
    index_s = dict.fromkeys(encoders, 0.0)
    total_frames = 0
    for v in VIDEOS:
        ims = frames(v)
        total_frames += len(ims)
        for name, enc in encoders.items():
            t0 = time.perf_counter()
            emb = enc.images(ims)
            index_s[name] += time.perf_counter() - t0
            if variants[name]:
                np.save(config.INDEX_DIR / v / f"clip_{model_slug(MODEL)}{variants[name]}.npy", emb.astype(np.float16))

    queries = [q for q in load_jsonl(QUERIES) if q["type"] == "visual"]
    search = {}
    for name, variant in variants.items():
        idx = {v: VideoIndex(v, MODEL, emb_variant=variant) for v in VIDEOS}
        ranks = [first_hit_rank(idx[q["video"]].search(q["query"], mode="visual", k=10), q["spans"]) for q in queries]
        search[name] = summarize(ranks)
        print(name, search[name], flush=True)

    result = {"model": MODEL, "cpu": "Intel Core i3-14100 (4 cores)", "threads": torch.get_num_threads(),
              "engines": rows,
              "indexing_seconds": {"frames": total_frames, **{k: round(s, 1) for k, s in index_s.items()}},
              "visual_search_62_queries": search,
              "model_size_mb": {"fp32": round(onnx_path(MODEL).stat().st_size / 1e6, 1),
                                "int8": round(onnx_path(MODEL, int8=True).stat().st_size / 1e6, 1)}}
    (config.RESULTS_DIR / "onnx_bench.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["indexing_seconds"]), json.dumps(result["model_size_mb"]))


if __name__ == "__main__":
    main()
