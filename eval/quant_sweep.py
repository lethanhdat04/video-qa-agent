"""Which INT8 settings keep SigLIP 2 embeddings intact? Default dynamic quantization of every MatMul
was 2.2x faster but dropped cosine similarity to 0.72 and visual R@1 from 77% to 34%.

Each variant is scored by speed (batch 32) and cosine similarity to the fp32 PyTorch embeddings.

  python -m eval.quant_sweep
"""
import json
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from eval.onnx_bench import MODEL, frames
from vqa import config
from vqa.embed import get_clip
from vqa.onnx_encoder import ONNX_DIR, onnx_path


def matmul_names(path) -> list[str]:
    graph = onnx.load(str(path), load_external_data=False).graph
    return [n.name for n in graph.node if n.op_type == "MatMul"]


def main() -> None:
    fp32 = onnx_path(MODEL)
    names = matmul_names(fp32)
    attn_scores = [n for n in names if n.endswith("/attn/MatMul") or n.endswith("/attn/MatMul_1")]
    pool = [n for n in names if "/attn_pool/" in n]
    mlp = [n for n in names if "/mlp/" in n and "/attn_pool/" not in n]

    variants = {
        "all MatMul (default)": dict(),
        "all MatMul, per-channel": dict(per_channel=True),
        "weights only, per-channel": dict(per_channel=True, nodes_to_exclude=attn_scores),
        "weights only, per-channel, fp32 pooling head": dict(per_channel=True, nodes_to_exclude=attn_scores + pool),
        "MLP layers only, per-channel": dict(per_channel=True, nodes_to_quantize=mlp),
        # ViT activations entering fc2 have large outliers; keep that layer in fp32
        "weights only, per-channel, fp32 fc2": dict(per_channel=True,
                                                     nodes_to_exclude=attn_scores + [n for n in mlp if "fc2" in n]),
        # weight-only: int weights, fp32 activations (MatMulNBits); accuracy_level 4 = int8 compute
        "weight-only int8, fp32 compute": dict(nbits=8),
        "weight-only int4, fp32 compute": dict(nbits=4),
        "weight-only int8, int8 compute": dict(nbits=8, accuracy_level=4),
    }

    clip = get_clip(MODEL)
    pixels = torch.stack([clip.preprocess(im) for im in frames("tears_of_steel")[::6][:64]]).numpy()
    with torch.inference_mode():
        ref = torch.nn.functional.normalize(clip.model.encode_image(torch.from_numpy(pixels)), dim=-1).numpy()

    rows = []
    for i, (name, kwargs) in enumerate(variants.items()):
        out = ONNX_DIR / f"sweep_{i}.onnx"
        if "nbits" in kwargs:
            q = MatMulNBitsQuantizer(onnx.load(str(fp32)), bits=kwargs["nbits"], block_size=32, is_symmetric=True,
                                     accuracy_level=kwargs.get("accuracy_level"))
            q.process()
            q.model.save_model_to_file(str(out), True)
            n_quantized = sum(n.op_type == "MatMulNBits" for n in onnx.load(str(out), load_external_data=False)
                              .graph.node)
        else:
            quantize_dynamic(str(fp32), str(out), weight_type=QuantType.QInt8, **kwargs)
            n_quantized = len(kwargs.get("nodes_to_quantize", names)) - len(kwargs.get("nodes_to_exclude", []))
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        run = lambda x, s=sess: s.run(None, {"pixels": x})[0]  # noqa: E731
        emb = np.concatenate([run(pixels[j:j + 32]) for j in range(0, len(pixels), 32)])
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        cos = (emb * ref).sum(axis=1)
        run(pixels[:32])
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            run(pixels[:32])
            times.append(time.perf_counter() - t0)
        rows.append({"variant": name, "quantized_matmuls": n_quantized,
                     "images_per_s_batch32": round(32 / statistics.median(times), 1),
                     "cosine_mean": round(float(cos.mean()), 4), "cosine_min": round(float(cos.min()), 4),
                     "file": out.name})
        print(rows[-1], flush=True)
    (config.RESULTS_DIR / "quant_sweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
