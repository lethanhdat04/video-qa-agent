"""Image/text embeddings: OpenCLIP (PyTorch) for frames, MiniLM (ONNX) for transcripts."""
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(max(1, torch.get_num_threads()))


class Clip:
    """OpenCLIP model in a shared image-text space. `name` is "<arch>:<pretrained>"."""

    def __init__(self, name: str):
        import open_clip

        arch, pretrained = name.split(":")
        self.name = name
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.model.eval()

    @torch.inference_mode()
    def images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[i:i + batch_size]])
            feats = self.model.encode_image(batch)
            out.append(torch.nn.functional.normalize(feats, dim=-1).float().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    @torch.inference_mode()
    def texts(self, texts: list[str]) -> np.ndarray:
        feats = self.model.encode_text(self.tokenizer(texts))
        return torch.nn.functional.normalize(feats, dim=-1).float().numpy()


@lru_cache(maxsize=4)
def get_clip(name: str) -> Clip:
    return Clip(name)


@lru_cache(maxsize=1)
def _text_model():
    from fastembed import TextEmbedding

    from .config import TEXT_EMBED_MODEL
    return TextEmbedding(TEXT_EMBED_MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), np.float32)
    vecs = np.array(list(_text_model().embed(texts)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
