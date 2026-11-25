"""Step 1: download data, make splits, pairs, prompts and fixed evaluation/figure images.

Outputs (data/indices/):
  splits.npz   {mnist,svhn}_{train,val,test}: indices into the torchvision pool
  pairs.npz    {train,val,test}: int32 (P,2) = (mnist_index, svhn_index)
  prompts.npz  {mnist,svhn}: (10 digits, 10) training indices
  eval_images.npz  fixed test images for metrics and figures (see below)

Usage: python scripts/01_make_indices.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import config as C
from src.data import DOMAINS, labels_of, load_raw, make_pairs, make_prompts, make_splits, save_indices


def make_eval_images(raw, splits, seed=C.SEED_FIGS):
    """Fixed, pre-selected TEST images (never cherry-picked), shared by the whole team.

    {d}_decoder_1000 : 1,000 test images for decoder metrics (Step 3)
    {d}_gen_1000     : 1,000 source test images for generation metrics (Step 4)
    {d}_per_digit    : (10,) one test image per digit, row/col order of the 10x10 swap grid
    {d}_figure_8     : (10, 8) eight test images per digit for reconstruction/variation figures
    {d}_interp_pairs : (5, 2) source pairs with digits (0,1),(2,3),(4,5),(6,7),(8,9) for Step 5a
    {d}_style_ref_5  : (5,) reference images whose style is used in the 5x5 grids (Step 5b)
    {d}_content_5    : (5,) content images for the 5x5 grids (Step 5b)
    """
    rng = np.random.default_rng(seed)
    out = {}
    for d in DOMAINS:
        idx, y = splits[f"{d}_test"], labels_of(raw, d, "test", splits)
        by_digit = [idx[y == k] for k in range(10)]
        out[f"{d}_decoder_1000"] = np.sort(rng.choice(idx, 1000, replace=False))
        out[f"{d}_gen_1000"] = np.sort(rng.choice(idx, 1000, replace=False))
        out[f"{d}_figure_8"] = np.stack([rng.choice(b, 8, replace=False) for b in by_digit])
        out[f"{d}_per_digit"] = out[f"{d}_figure_8"][:, 0].copy()
        out[f"{d}_interp_pairs"] = np.array(
            [[rng.choice(by_digit[a]), rng.choice(by_digit[a + 1])] for a in range(0, 10, 2)])
        out[f"{d}_style_ref_5"] = rng.choice(idx, 5, replace=False)
        out[f"{d}_content_5"] = np.array([rng.choice(by_digit[k]) for k in (0, 2, 4, 6, 8)])
    return out


def main():
    raw = load_raw()
    splits = make_splits(raw)
    pairs = make_pairs(raw, splits)
    prompts = make_prompts(raw, splits)
    save_indices(splits, pairs, prompts)
    np.savez(C.INDEX_DIR / "eval_images.npz", **make_eval_images(raw, splits))

    for d in DOMAINS:
        print(f"{d}: train {len(splits[f'{d}_train'])}, val {len(splits[f'{d}_val'])}, "
              f"test {len(splits[f'{d}_test'])}")
    for s, p in pairs.items():
        print(f"pairs[{s}]: {len(p):,}")
    print("saved to", C.INDEX_DIR)


if __name__ == "__main__":
    main()
