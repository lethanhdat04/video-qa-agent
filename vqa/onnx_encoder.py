"""ONNX export of the image tower and an ONNX Runtime encoder with the same interface as `Clip.images`.

Indexing time is dominated by the image encoder (SigLIP 2 runs at ~7 images/s on a laptop CPU),
so only the image tower is exported; text queries are short and stay in PyTorch.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config
from .ingest import model_slug

ONNX_DIR = config.ROOT / "models"


class _ImageTower(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return torch.nn.functional.normalize(self.model.encode_image(pixels), dim=-1)


def onnx_path(clip_name: str, int8: bool = False, naive: bool = False) -> Path:
    suffix = ("_int8_naive" if naive else "_int8") if int8 else ""
    return ONNX_DIR / f"{model_slug(clip_name)}_image{suffix}.onnx"


def export(clip_name: str = config.CLIP_MODEL) -> list[Path]:
    """Write the fp32 image tower and two dynamically quantized INT8 copies.

    naive: every MatMul in int8. Fast, but the embeddings drift (cosine 0.73 to fp32), because
    the activations entering each MLP's fc2 have large outliers that per-tensor uint8 cannot hold.
    default: the same, except attention-score MatMuls and every fc2 stay fp32 (cosine 0.98);
    see eval/quant_sweep.py for the other settings that were tried."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from .embed import get_clip

    clip = get_clip(clip_name)
    size = clip.preprocess.transforms[0].size
    side = size if isinstance(size, int) else size[0]
    ONNX_DIR.mkdir(exist_ok=True)
    fp32 = onnx_path(clip_name)
    torch.onnx.export(
        _ImageTower(clip.model).eval(), torch.randn(2, 3, side, side), str(fp32),
        input_names=["pixels"], output_names=["embedding"],
        dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    names = [n.name for n in onnx.load(str(fp32), load_external_data=False).graph.node if n.op_type == "MatMul"]
    keep_fp32 = [n for n in names if n.endswith(("/attn/MatMul", "/attn/MatMul_1"))
                 or ("/mlp/fc2/" in n and "/attn_pool/" not in n)]
    naive = onnx_path(clip_name, int8=True, naive=True)
    quantize_dynamic(str(fp32), str(naive), weight_type=QuantType.QInt8)
    int8 = onnx_path(clip_name, int8=True)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=keep_fp32)
    return [fp32, naive, int8]


class OnnxImageEncoder:
    """Drop-in replacement for `Clip.images` running on ONNX Runtime."""

    def __init__(self, clip_name: str = config.CLIP_MODEL, int8: bool = True, naive: bool = False,
                 providers: list[str] | None = None):
        import onnxruntime as ort

        from .embed import get_clip

        self.preprocess = get_clip(clip_name).preprocess
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path(clip_name, int8, naive)), opts,
                                            providers=providers or ["CPUExecutionProvider"])

    def images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[i:i + batch_size]]).numpy()
            out.append(self.session.run(None, {"pixels": batch})[0])
        return np.concatenate(out).astype(np.float32)
