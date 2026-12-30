"""Extract one 64-dimensional Swin representation per scan."""

import numpy as np
import torch
from models.swin_encoder import load_encoder
from preprocessing.preprocess_mri import normalize_packed


class FeatureExtractor:
    def __init__(self, path, target):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = load_encoder(checkpoint, target)
        self.stats = checkpoint["t2_global_scale"]
        self.target = target

    @torch.inference_mode()
    def __call__(self, packed):
        x = normalize_packed(
            packed.to(self.target), self.stats["shift"], self.stats["scale"]
        )
        z = self.model(x)[2].flatten().cpu().numpy().astype(np.float64)
        if z.shape != (64,) or not np.isfinite(z).all():
            raise ValueError("Invalid Run-2 embedding")
        return z
