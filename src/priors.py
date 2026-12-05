"""Embedding priors specified in Project 5; outputs for P2 are unnormalized."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class EmbeddingPrior(nn.Module):
    def __init__(self, dim=64, stochastic=False):
        super().__init__()
        self.stochastic = stochastic
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 256),
                                 nn.ReLU(), nn.Linear(256, dim * (2 if stochastic else 1)))

    def forward(self, x):
        out = self.net(x)
        if self.stochastic:
            mu, logvar = out.chunk(2, dim=-1)
            return mu, logvar.clamp(-12, 12)
        return F.normalize(out, dim=-1)

    def sample(self, x):
        out = self(x)
        if not self.stochastic:
            return out
        mu, logvar = out
        return F.normalize(mu + torch.randn_like(mu) * torch.exp(0.5 * logvar), dim=-1)


def gaussian_nll(mu, logvar, target):
    """Diagonal Gaussian NLL, summed over embedding dimensions and averaged."""
    return (0.5 * (math.log(2 * math.pi) + logvar + (target - mu).square() * torch.exp(-logvar))).sum(-1).mean()
