"""SigLIP 2 image encoder on an NVIDIA GPU: PyTorch fp32/fp16 vs. ONNX Runtime CUDA vs. TensorRT fp16.

Self-contained so it can run in a free Kaggle or Colab notebook (T4 GPU):

    !pip install -q open_clip_torch==4.2.2 transformers==4.57.6 huggingface-hub==0.36.2 \
        onnx onnxruntime-gpu tensorrt-cu12
    !python benchmark_gpu.py            # writes gpu_bench.json

Engines that cannot start (for example TensorRT libraries missing) are reported as skipped
with the reason, so a partial environment still produces a result file.
"""
import json
import os
import statistics
import time

import numpy as np
import torch

MODEL, PRETRAINED = "ViT-B-16-SigLIP2", "webli"
BATCH = 32
ONNX_FILE = "siglip2_image.onnx"


class ImageTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return torch.nn.functional.normalize(self.model.encode_image(pixels), dim=-1)


def timed(fn, repeats):
    fn()  # warm-up (TensorRT builds its engine here)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main() -> None:
    import open_clip

    assert torch.cuda.is_available(), "needs an NVIDIA GPU"
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    tower = ImageTower(model).eval()
    torch.manual_seed(0)
    x = torch.randn(BATCH, 3, 224, 224)

    torch.onnx.export(tower, x[:2], ONNX_FILE, input_names=["pixels"], output_names=["embedding"],
                      dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)

    gpu = tower.cuda()
    xg = x.cuda()
    with torch.inference_mode():
        reference = gpu(xg).float().cpu().numpy()

    def torch_fp32(inp):
        with torch.inference_mode():
            return gpu(inp)

    def torch_fp16(inp):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            return gpu(inp)

    engines = {
        "pytorch_cuda_fp32": lambda b: torch_fp32(xg[:b]).float().cpu().numpy(),
        "pytorch_cuda_fp16_autocast": lambda b: torch_fp16(xg[:b]).float().cpu().numpy(),
    }

    import onnxruntime as ort
    xn = x.numpy()
    trt_cache = os.path.abspath("trt_cache")
    providers = {
        "onnxruntime_cuda_fp32": ["CUDAExecutionProvider"],
        "onnxruntime_tensorrt_fp16": [("TensorrtExecutionProvider", {
            "trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": trt_cache,
            "trt_profile_min_shapes": "pixels:1x3x224x224", "trt_profile_opt_shapes": f"pixels:{BATCH}x3x224x224",
            "trt_profile_max_shapes": f"pixels:{BATCH}x3x224x224"}), "CUDAExecutionProvider"],
    }
    skipped = {}
    for name, prov in providers.items():
        try:
            sess = ort.InferenceSession(ONNX_FILE, providers=prov)
            wanted = prov[0] if isinstance(prov[0], str) else prov[0][0]
            if sess.get_providers()[0] != wanted:  # ORT silently falls back to the next provider
                raise RuntimeError(f"{wanted} unavailable, got {sess.get_providers()}")
            engines[name] = lambda b, s=sess: s.run(None, {"pixels": xn[:b]})[0]
        except Exception as e:  # report and continue with the engines that work
            skipped[name] = str(e)[:300]

    rows = []
    for name, fn in engines.items():
        emb = fn(BATCH)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        cos = (emb * reference).sum(axis=1)
        rows.append({
            "engine": name,
            "images_per_s_batch32": round(BATCH / timed(lambda f=fn: f(BATCH), 20), 1),
            "latency_ms_batch1": round(1000 * timed(lambda f=fn: f(1), 50), 2),
            "cosine_vs_fp32_min": round(float(cos.min()), 5),
        })
        print(rows[-1], flush=True)

    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "onnxruntime": ort.__version__,
              "model": f"{MODEL}:{PRETRAINED}",
              "input": "random 224x224 tensors (speed only; quality is in onnx_bench)",
              "engines": rows, "skipped": skipped}
    with open("gpu_bench.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(skipped, indent=1))


if __name__ == "__main__":
    main()
