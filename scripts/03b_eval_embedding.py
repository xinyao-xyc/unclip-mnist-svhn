"""Step 2 evaluation: loss curve, precision@10, prompt-based accuracy, digit and style probes,
and basic embedding geometry, for one or more trained embeddings.

Usage: python scripts/03b_eval_embedding.py                     # main embedding
       python scripts/03b_eval_embedding.py --tags main allpos dim8 dim256   # ablation table

Outputs:
  results/embedding_summary.csv        one row per tag (Table: embedding metrics / ablation)
  results/embedding_style_probes.csv   ridge R^2 per tag, domain and style statistic
  results/embed_{tag}_metrics.json     everything for one tag
  figures/embed_{tag}_loss.png         training-loss curve (with validation loss)
  data/indices/style_scaler_{d}.npz    training-set mean/std of the style statistics (reuse for generated images)
  data/style_stats.npz                 standardized style statistics of every real image (cache)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from src.data import DOMAINS, images_of, load_indices, load_raw, to_float
from src.metrics_embedding import digit_probe, precision_at_k, prompt_accuracy, style_probes
from src.style_stats import STYLE_NAMES, StyleScaler, raw_style

STYLE_CACHE = C.DATA_DIR / "style_stats.npz"
OTHER = {"mnist": "svhn", "svhn": "mnist"}


def style_table(raw, splits):
    """Standardized style statistics for every real image, cached."""
    if STYLE_CACHE.exists():
        with np.load(STYLE_CACHE) as f:
            return {k: f[k] for k in f.files}
    out = {}
    for d in DOMAINS:
        s = {sp: raw_style(d, to_float(images_of(raw, d, sp, splits))) for sp in ("train", "val", "test")}
        scaler = StyleScaler.fit(s["train"])
        scaler.save(C.INDEX_DIR / f"style_scaler_{d}.npz")
        for sp, v in s.items():
            out[f"{d}_{sp}"] = scaler(v)
    np.savez(STYLE_CACHE, **out)
    return out


def plot_loss(tag):
    rows = list(csv.DictReader(open(C.RESULTS_DIR / f"embed_{tag}_trainlog.csv")))
    st = [int(r["step"]) for r in rows]
    tr = [float(r["train_loss"]) for r in rows]
    vs = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["val_loss"] != ""]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(st, tr, lw=1, label="train (mean over 100 steps)")
    if vs:
        ax.plot(*zip(*vs), "o-", ms=3, lw=1, label="validation")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("symmetric InfoNCE loss")
    ax.set_title(f"Contrastive embedding ({tag})"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / f"embed_{tag}_loss.png", dpi=200); plt.close(fig)


def evaluate(tag, raw, splits, prompts, styles):
    with np.load(C.EMB_DIR / f"embed_{tag}.npz") as f:
        E = {k: f[k] for k in f.files}
    res = {"tag": tag}

    # cross-domain retrieval, full test set -> full test set, both directions
    for d in DOMAINS:
        o = OTHER[d]
        res[f"p@10_{d}->{o}"] = precision_at_k(E[f"{d}_test"], E[f"{d}_test_y"], E[f"{o}_test"], E[f"{o}_test_y"])

    # prompt-based accuracy: prototypes from domain d's prompts classify domain o's test images
    for d in DOMAINS:
        o = OTHER[d]
        pos = np.searchsorted(splits[f"{d}_train"], prompts[d])          # (10,10) rows in train embeddings
        res[f"prompt_acc_{d}prompts->{o}"] = prompt_accuracy(E[f"{d}_train"][pos], E[f"{o}_test"], E[f"{o}_test_y"])

    # linear probes
    style_rows = []
    for d in DOMAINS:
        g = lambda sp: (E[f"{d}_{sp}"], E[f"{d}_{sp}_y"])
        pr = digit_probe(*g("train"), *g("val"), *g("test"))
        res[f"digit_probe_{d}"] = pr["test_acc"]
        res[f"digit_probe_{d}_C"] = pr["C"]
        rows = style_probes(E[f"{d}_train"], styles[f"{d}_train"], E[f"{d}_val"], styles[f"{d}_val"],
                            E[f"{d}_test"], styles[f"{d}_test"], STYLE_NAMES[d])
        for r in rows:
            res[f"style_r2_{d}_{r['stat']}"] = r["test_r2"]
            style_rows.append({"tag": tag, "domain": d, **r})

    # embedding geometry (test set)
    _, pairs, _ = load_indices()
    tp = pairs["test"]
    em = E["mnist_test"][np.searchsorted(splits["mnist_test"], tp[:, 0])]
    es = E["svhn_test"][np.searchsorted(splits["svhn_test"], tp[:, 1])]
    rng = np.random.default_rng(C.SEED_PROBE)
    rm = E["mnist_test"][rng.integers(0, len(E["mnist_test"]), 100_000)]
    rs = E["svhn_test"][rng.integers(0, len(E["svhn_test"]), 100_000)]
    res["cos_test_pairs"] = float((em * es).sum(1).mean())
    res["cos_random_pairs"] = float((rm * rs).sum(1).mean())
    res["mean_gap_|mean_eM-mean_eS|"] = float(np.linalg.norm(E["mnist_test"].mean(0) - E["svhn_test"].mean(0)))

    # training info
    import torch
    ck = torch.load(C.CKPT_DIR / f"embed_{tag}.pt", map_location="cpu")
    res["dim"], res["positives"], res["steps"] = ck["dim"], ck["positives"], ck["steps"]
    res["params_f_M"], res["params_f_S"] = ck["params"]["f_m"], ck["params"]["f_s"]
    res["final_temperature"] = float(np.exp(-ck["loss"]["log_scale"].item()))
    log = list(csv.DictReader(open(C.RESULTS_DIR / f"embed_{tag}_trainlog.csv")))
    res["final_train_loss"] = float(log[-1]["train_loss"])
    res["final_val_loss"] = float([r for r in log if r["val_loss"] != ""][-1]["val_loss"])

    json.dump(res, open(C.RESULTS_DIR / f"embed_{tag}_metrics.json", "w"), indent=2)
    plot_loss(tag)
    return res, style_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["main"])
    args = ap.parse_args()

    raw = load_raw()
    splits, _, prompts = load_indices()
    styles = style_table(raw, splits)

    summary, style_all = [], []
    for tag in args.tags:
        res, rows = evaluate(tag, raw, splits, prompts, styles)
        summary.append(res); style_all += rows
        print(f"\n== {tag} ==")
        for k, v in res.items():
            print(f"  {k:32s} {v:.4f}" if isinstance(v, float) else f"  {k:32s} {v}")

    keys = list(summary[0].keys())
    with open(C.RESULTS_DIR / "embedding_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(summary)
    with open(C.RESULTS_DIR / "embedding_style_probes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(style_all[0].keys())); w.writeheader(); w.writerows(style_all)
    print("\nwrote results/embedding_summary.csv and results/embedding_style_probes.csv")


if __name__ == "__main__":
    main()
