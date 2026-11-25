"""Data loading, splits, cross-domain pairs and prompts (Section 5.2).

Conventions
-----------
* Domains are "mnist" and "svhn".
* "pool" refers to the torchvision set an index points into:
  pool "train" = torchvision training set (our train + val splits),
  pool "test"  = torchvision test set (our test split).
* Every saved index is an index into the original torchvision array of its pool,
  so anyone can rebuild exactly the same images from the index files.
* Images are uint8 in memory and converted to float in [0, 1] per batch
  (no mean/std normalization: decoders use a sigmoid output).
"""
from __future__ import annotations

import numpy as np
import torch

import config as C

DOMAINS = ("mnist", "svhn")
RAW_CACHE = C.DATA_DIR / "raw_cache.npz"


# ---------------------------------------------------------------------------
# raw data
# ---------------------------------------------------------------------------
def load_raw() -> dict[str, np.ndarray]:
    """Return uint8 images and int64 labels for both domains and both pools.

    Keys: mnist_train_x (N,1,28,28), mnist_train_y, mnist_test_x, mnist_test_y,
          svhn_train_x (N,3,32,32), svhn_train_y, svhn_test_x, svhn_test_y.
    The first call downloads via torchvision and caches everything to one .npz.
    """
    if RAW_CACHE.exists():
        with np.load(RAW_CACHE) as f:
            return {k: f[k] for k in f.files}

    from torchvision import datasets  # imported lazily: only needed once

    root = str(C.DATA_DIR)
    out = {}
    for train in (True, False):
        pool = "train" if train else "test"
        mn = datasets.MNIST(root, train=train, download=True)
        out[f"mnist_{pool}_x"] = mn.data.numpy()[:, None].astype(np.uint8)
        out[f"mnist_{pool}_y"] = mn.targets.numpy().astype(np.int64)
        # torchvision already maps SVHN label 10 -> 0; the "extra" set is not used.
        sv = datasets.SVHN(root, split=pool, download=True)
        out[f"svhn_{pool}_x"] = sv.data.astype(np.uint8)
        out[f"svhn_{pool}_y"] = np.asarray(sv.labels, dtype=np.int64)
    np.savez(RAW_CACHE, **out)
    return out


def to_float(x_uint8: np.ndarray | torch.Tensor, device=None) -> torch.Tensor:
    """uint8 (N,C,H,W) -> float32 tensor in [0, 1].
    A tensor stays on its own device unless `device` is given."""
    x = torch.as_tensor(x_uint8)
    if device is not None:
        x = x.to(device)
    return x.float().div_(255.0)

# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------
def make_splits(raw, seed=C.SEED_SPLIT) -> dict[str, np.ndarray]:
    """Hold out a uniformly random 10% of each training set for validation."""
    rng = np.random.default_rng(seed)
    splits = {}
    for d in DOMAINS:
        n = len(raw[f"{d}_train_y"])
        perm = rng.permutation(n)
        n_val = int(round(C.VAL_FRACTION * n))
        splits[f"{d}_val"] = np.sort(perm[:n_val])
        splits[f"{d}_train"] = np.sort(perm[n_val:])
        splits[f"{d}_test"] = np.arange(len(raw[f"{d}_test_y"]))
    return splits


def pool_of(split: str) -> str:
    return "test" if split == "test" else "train"


def labels_of(raw, domain: str, split: str, splits) -> np.ndarray:
    return raw[f"{domain}_{pool_of(split)}_y"][splits[f"{domain}_{split}"]]


# ---------------------------------------------------------------------------
# pairs (MMVAE protocol)
# ---------------------------------------------------------------------------
def _one_direction(src_idx, src_y, tgt_idx, tgt_y, k, rng):
    """Pair every source image with k distinct random same-digit target images."""
    out = []
    for digit in range(10):
        s = src_idx[src_y == digit]
        t = tgt_idx[tgt_y == digit]
        assert len(t) >= k, f"not enough target images for digit {digit}"
        for i in s:
            out.append(np.stack([np.full(k, i), rng.choice(t, k, replace=False)], 1))
    return np.concatenate(out)


def make_pairs(raw, splits, seed=C.SEED_PAIRS) -> dict[str, np.ndarray]:
    """For each split: int32 array (P, 2) of (mnist_index, svhn_index).

    Union of both directions, duplicates kept, as in MMVAE.
    """
    rng = np.random.default_rng(seed)
    pairs = {}
    for split in ("train", "val", "test"):
        m_idx, s_idx = splits[f"mnist_{split}"], splits[f"svhn_{split}"]
        m_y, s_y = labels_of(raw, "mnist", split, splits), labels_of(raw, "svhn", split, splits)
        m2s = _one_direction(m_idx, m_y, s_idx, s_y, C.PAIRS_PER_IMAGE, rng)
        s2m = _one_direction(s_idx, s_y, m_idx, m_y, C.PAIRS_PER_IMAGE, rng)[:, ::-1]
        pairs[split] = np.concatenate([m2s, s2m]).astype(np.int32)
    return pairs


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------
def make_prompts(raw, splits, seed=C.SEED_PROMPTS) -> dict[str, np.ndarray]:
    """Ten fixed training images per digit per domain: int array (10 digits, 10)."""
    rng = np.random.default_rng(seed)
    prompts = {}
    for d in DOMAINS:
        idx, y = splits[f"{d}_train"], labels_of(raw, d, "train", splits)
        prompts[d] = np.stack(
            [np.sort(rng.choice(idx[y == k], C.PROMPTS_PER_DIGIT, replace=False)) for k in range(10)]
        )
    return prompts


# ---------------------------------------------------------------------------
# saved index files
# ---------------------------------------------------------------------------
def save_indices(splits, pairs, prompts):
    np.savez(C.INDEX_DIR / "splits.npz", **splits)
    np.savez_compressed(C.INDEX_DIR / "pairs.npz", **pairs)
    np.savez(C.INDEX_DIR / "prompts.npz", **prompts)


def load_indices():
    def _l(name):
        with np.load(C.INDEX_DIR / name) as f:
            return {k: f[k] for k in f.files}
    return _l("splits.npz"), _l("pairs.npz"), _l("prompts.npz")


def images_of(raw, domain: str, split: str, splits) -> np.ndarray:
    """uint8 images of one domain/split, in the order of splits[f'{domain}_{split}']."""
    return raw[f"{domain}_{pool_of(split)}_x"][splits[f"{domain}_{split}"]]
