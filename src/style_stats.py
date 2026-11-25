"""Style statistics: what each domain does NOT share (Section 5.3).

x is the column coordinate, y the row coordinate (pointing down).
MNIST: ink (mean intensity), slant (mu11 / mu02), width (sqrt of intensity-weighted var of x).
SVHN : brightness (mean intensity), contrast (std over all RGB values), mean R, G, B.
Statistics are standardized with the mean/std of the domain's TRAINING images
(std floored at 1e-6); the same scaler is reused for generated images.
Works on real and generated images: pass float tensors in [0, 1].
"""
from __future__ import annotations

import numpy as np
import torch

STYLE_NAMES = {
    "mnist": ["ink", "slant", "width"],
    "svhn": ["brightness", "contrast", "mean_R", "mean_G", "mean_B"],
}


def _mnist_stats(x: torch.Tensor) -> torch.Tensor:
    img = x[:, 0]                                       # (N,H,W)
    n, h, w = img.shape
    ys = torch.arange(h, dtype=img.dtype, device=img.device).view(1, h, 1)
    xs = torch.arange(w, dtype=img.dtype, device=img.device).view(1, 1, w)
    mass = img.sum((1, 2)).clamp_min(1e-8)
    xbar = (img * xs).sum((1, 2)) / mass
    ybar = (img * ys).sum((1, 2)) / mass
    dx = xs - xbar.view(n, 1, 1)
    dy = ys - ybar.view(n, 1, 1)
    mu20 = (img * dx * dx).sum((1, 2)) / mass
    mu02 = (img * dy * dy).sum((1, 2)) / mass
    mu11 = (img * dx * dy).sum((1, 2)) / mass
    ink = img.mean((1, 2))
    slant = mu11 / mu02.clamp_min(1e-8)
    width = mu20.clamp_min(0).sqrt()
    return torch.stack([ink, slant, width], 1)


def _svhn_stats(x: torch.Tensor) -> torch.Tensor:
    flat = x.flatten(1)
    brightness = flat.mean(1)
    contrast = flat.std(1, unbiased=False)
    color = x.mean((2, 3))                              # (N,3)
    return torch.cat([brightness[:, None], contrast[:, None], color], 1)


@torch.no_grad()
def raw_style(domain: str, x: torch.Tensor, batch: int = 4096) -> np.ndarray:
    """Unstandardized statistics, (N, n_stats) float64 numpy. x: float (N,C,H,W) in [0,1]."""
    f = _mnist_stats if domain == "mnist" else _svhn_stats
    out = [f(x[i:i + batch].double()).cpu() for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


class StyleScaler:
    """Standardize with training-set mean/std; reuse for generated images."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean, self.std = np.asarray(mean), np.maximum(np.asarray(std), 1e-6)

    @classmethod
    def fit(cls, s_train: np.ndarray):
        return cls(s_train.mean(0), s_train.std(0))

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return (s - self.mean) / self.std

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["mean"], f["std"])
