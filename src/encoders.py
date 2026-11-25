"""Contrastive encoders f_M (MLP) and f_S (CNN) and the symmetric InfoNCE loss (Section 5.3)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTEncoder(nn.Module):
    """MLP 784 -> 512 -> 256 -> dim, ReLU between layers. Output is L2-normalized."""

    def __init__(self, dim: int = 64, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Linear(256, dim),
        )

    def forward(self, x):  # x: (B,1,28,28) in [0,1]
        h = self.net(x)
        return F.normalize(h, dim=-1) if self.normalize else h


class SVHNEncoder(nn.Module):
    """Four 4x4 convs (stride 2, padding 1), channels 32-64-128-256, each Conv->BN->ReLU,
    spatial 32->16->8->4->2, then Linear 1024 -> dim. Output is L2-normalized."""

    def __init__(self, dim: int = 64, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
        layers, c_in = [], 3
        for c_out in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(256 * 2 * 2, dim)

    def forward(self, x):  # x: (B,3,32,32) in [0,1]
        h = self.fc(self.conv(x).flatten(1))
        return F.normalize(h, dim=-1) if self.normalize else h


class SymmetricInfoNCE(nn.Module):
    """CLIP-style symmetric InfoNCE with a learnable temperature (init 0.07).

    positives="pair":  only the matching pair in the batch is a positive (main recipe).
    positives="class": every same-digit pair in the batch is a positive (ablation 5c);
                       the target is the uniform distribution over same-digit columns.
    """

    def __init__(self, temp_init: float = 0.07, positives: str = "pair"):
        super().__init__()
        assert positives in ("pair", "class")
        self.positives = positives
        # parameterize the inverse temperature in log space, as in CLIP
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / temp_init)))

    @property
    def temperature(self) -> float:
        return float(torch.exp(-self.log_scale.detach()))

    def forward(self, e_m, e_s, y_m=None, y_s=None):
        scale = self.log_scale.clamp(max=math.log(100.0)).exp()  # cap like CLIP
        logits = scale * e_m @ e_s.t()                          # (B,B): rows MNIST, cols SVHN
        if self.positives == "pair":
            target = torch.arange(len(e_m), device=e_m.device)
            return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))
        # multi-positive soft targets (labels allowed only for this ablation)
        same = (y_m[:, None] == y_s[None, :]).float()
        t_row = same / same.sum(1, keepdim=True)
        t_col = same.t() / same.t().sum(1, keepdim=True)
        loss_r = -(t_row * F.log_softmax(logits, 1)).sum(1).mean()
        loss_c = -(t_col * F.log_softmax(logits.t(), 1)).sum(1).mean()
        return 0.5 * (loss_r + loss_c)


def count_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def embed_all(encoder, x_uint8, device, batch=2048):
    """Embed a uint8 image array with the encoder in eval mode. Returns float32 numpy (N, dim)."""
    import numpy as np
    from src.data import to_float

    encoder.eval()
    out = []
    for i in range(0, len(x_uint8), batch):
        out.append(encoder(to_float(x_uint8[i:i + batch], device)).cpu())
    return torch.cat(out).numpy().astype(np.float32)
