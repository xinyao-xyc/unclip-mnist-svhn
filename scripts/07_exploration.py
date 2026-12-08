"""Step 5(c): embedding-dimension ablation of cross-domain generation.

For every (embedding tag, model seed) this script
  1. trains D2 decoders (04) and priors P1/P2 (05) on that embedding,
  2. runs the generation evaluation (06),
  3. archives everything under  {checkpoints,results,figures}/step5c_dimension_ablation/<tag>/,
then combines the archived metrics into
  results/step5c_dimension_generation_ablation_by_seed.csv
  results/step5c_dimension_generation_ablation.csv
  figures/step5c_dimension_style_leakage.png

Scripts 04/05/06 write tag-less file names (decoder_mnist_seed11.pt, generation_seed11.json, ...).
To keep this ablation from overwriting your main results, the shared files are backed up before
the loop and restored afterwards (files created by the ablation are removed after being archived).

Usage (from anywhere):
    python scripts/07_exploration.py
    python scripts/07_exploration.py --tags dim8 main dim256 --seeds 11 12
    python scripts/07_exploration.py --force        # ignore archives and retrain everything

Prerequisites: embeddings/embed_<tag>.npz for every tag, checkpoints/judge_*.torchscript.pt,
data/indices/*.npz and results/embedding_summary.csv (run 03b_eval_embedding.py with the same tags).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

ARCHIVE = "step5c_dimension_ablation"

# Files that 04 / 05 / 06 write without an embedding tag in the name.
SHARED_PATTERNS = [
    (C.CKPT_DIR, "decoder_*_seed*.pt"),
    (C.CKPT_DIR, "prior_*_seed*.pt"),
    (C.RESULTS_DIR, "generation_seed*.json"),
    (C.RESULTS_DIR, "decoder_*_seed*_trainlog.csv"),
    (C.RESULTS_DIR, "prior_*_seed*_trainlog.csv"),
    (C.FIG_DIR, "gen_*_seed*.png"),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_command(command: list[str]) -> None:
    print("\nRunning:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def model_paths(folder: Path, seed: int) -> list[Path]:
    paths = [folder / f"decoder_{d}_seed{seed}.pt" for d in ("mnist", "svhn")]
    paths += [folder / f"prior_{src}_to_{tgt}_{kind}_seed{seed}.pt"
              for src, tgt in (("mnist", "svhn"), ("svhn", "mnist"))
              for kind in ("p1", "p2")]
    return paths


def checkpoint_matches(path: Path, tag: str, digest: str) -> bool:
    if not path.exists():
        return False
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return ck.get("embedding_tag") == tag and ck.get("embedding_sha256") == digest
    except Exception:
        return False


def archive_dirs(tag: str) -> dict[str, Path]:
    dirs = {"results": C.RESULTS_DIR / ARCHIVE / tag,
            "figures": C.FIG_DIR / ARCHIVE / tag,
            "checkpoints": C.CKPT_DIR / ARCHIVE / tag}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


class SharedOutputGuard:
    """Back up the tag-less shared outputs on entry; restore them on exit."""

    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="step5c_backup_", dir=C.ROOT))
        self.saved: dict[Path, Path] = {}
        for folder, pattern in SHARED_PATTERNS:
            for p in sorted(folder.glob(pattern)):
                backup = self.dir / f"{len(self.saved)}_{p.name}"
                shutil.copy2(p, backup)
                self.saved[p] = backup
        print(f"Backed up {len(self.saved)} shared output files to {self.dir}")
        return self

    def __exit__(self, *exc):
        for folder, pattern in SHARED_PATTERNS:
            for p in folder.glob(pattern):
                if p not in self.saved:          # created by the ablation, already archived
                    p.unlink()
        for original, backup in self.saved.items():
            shutil.copy2(backup, original)
        shutil.rmtree(self.dir, ignore_errors=True)
        print(f"Restored {len(self.saved)} shared output files.")
        return False


# ---------------------------------------------------------------------------
# one (tag, seed) run
# ---------------------------------------------------------------------------
def archived_result_ok(tag: str, seed: int, digest: str) -> bool:
    path = C.RESULTS_DIR / ARCHIVE / tag / f"generation_seed{seed}.json"
    if not path.exists():
        return False
    try:
        runs = json.loads(path.read_text())["runs"]
        return all(r["embedding_sha256"] == digest for r in runs)
    except Exception:
        return False


def ensure_models(tag: str, seed: int, digest: str, device: str, force: bool) -> None:
    shared = model_paths(C.CKPT_DIR, seed)
    archived = [C.CKPT_DIR / ARCHIVE / tag / p.name for p in shared]

    if not force and all(checkpoint_matches(a, tag, digest) for a in archived):
        print(f"\n{tag}, seed {seed}: reusing archived checkpoints.")
        for a in archived:
            shutil.copy2(a, C.CKPT_DIR / a.name)
        return

    print(f"\n{'=' * 60}\nTraining D2: {tag}, seed {seed}\n{'=' * 60}")
    run_command([sys.executable, "scripts/04_train_decoders.py",
                 "--embedding-tag", tag, "--seeds", str(seed),
                 "--epochs", "30", "--device", device])

    print(f"\nTraining P1/P2: {tag}, seed {seed}")
    run_command([sys.executable, "scripts/05_train_priors.py",
                 "--embedding-tag", tag, "--seeds", str(seed),
                 "--steps", "5000", "--device", device])

    failed = [p.name for p in shared if not checkpoint_matches(p, tag, digest)]
    if failed:
        raise RuntimeError(f"Checkpoint verification failed: {failed}")


def archive_results(tag: str, seed: int) -> None:
    dirs = archive_dirs(tag)

    source_json = C.RESULTS_DIR / f"generation_seed{seed}.json"
    if not source_json.exists():
        raise FileNotFoundError(source_json)
    shutil.copy2(source_json, dirs["results"] / source_json.name)

    for p in C.RESULTS_DIR.glob(f"decoder_*_seed{seed}_trainlog.csv"):
        shutil.copy2(p, dirs["results"] / p.name)
    for p in C.RESULTS_DIR.glob(f"prior_*_seed{seed}_trainlog.csv"):
        shutil.copy2(p, dirs["results"] / p.name)
    for p in C.FIG_DIR.glob(f"gen_*_seed{seed}.png"):
        shutil.copy2(p, dirs["figures"] / p.name)
    for p in model_paths(C.CKPT_DIR, seed):
        if p.exists():
            shutil.copy2(p, dirs["checkpoints"] / p.name)
    print(f"Archived {tag}, seed {seed}")


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def summarize(tags: list[str], seeds: list[int]) -> None:
    summary_path = C.RESULTS_DIR / "embedding_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} is missing. Run: python scripts/03b_eval_embedding.py --tags {' '.join(tags)}")
    embedding_summary = pd.read_csv(summary_path)
    missing = sorted(set(tags) - set(embedding_summary["tag"]))
    if missing:
        raise ValueError(f"embedding_summary.csv has no rows for {missing}; "
                         f"run 03b_eval_embedding.py --tags {' '.join(tags)}")

    print("\nEmbedding summary:")
    print(embedding_summary[embedding_summary["tag"].isin(tags)]
          [["tag", "dim", "digit_probe_mnist", "digit_probe_svhn"]].to_string(index=False))

    records = []
    for tag in tags:
        emb = embedding_summary[embedding_summary["tag"] == tag].iloc[0]
        for seed in seeds:
            data = json.loads((C.RESULTS_DIR / ARCHIVE / tag / f"generation_seed{seed}.json").read_text())
            for r in data["runs"]:
                raw = np.asarray(r["style_leakage_abs_corr"], dtype=float)           # None -> nan
                within = np.asarray(r["style_leakage_within_digit_abs_corr"], dtype=float)
                records.append({
                    "embedding": tag,
                    "dimension": int(emb["dim"]),
                    "model_seed": seed,
                    "source": r["source"],
                    "target": r["target"],
                    "method": r["method"],
                    "coherence": r["coherence"],
                    "raw_style_leakage": np.nanmean(raw),
                    "within_digit_style_leakage": np.nanmean(within),
                    "style_spread": np.mean(list(r["style_spread_standardized"].values())),
                    "digit_probe_mnist": emb["digit_probe_mnist"],
                    "digit_probe_svhn": emb["digit_probe_svhn"],
                    "precision_mnist_to_svhn": emb["p@10_mnist->svhn"],
                    "precision_svhn_to_mnist": emb["p@10_svhn->mnist"],
                })

    df = pd.DataFrame(records)
    by_seed_path = C.RESULTS_DIR / "step5c_dimension_generation_ablation_by_seed.csv"
    df.to_csv(by_seed_path, index=False)

    group_cols = ["embedding", "dimension", "source", "target", "method"]
    metric_cols = ["coherence", "raw_style_leakage", "within_digit_style_leakage", "style_spread"]
    summary = df.groupby(group_cols)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(str(x) for x in col if x).rstrip("_") if isinstance(col, tuple) else col
                       for col in summary.columns]

    probe_cols = ["digit_probe_mnist", "digit_probe_svhn",
                  "precision_mnist_to_svhn", "precision_svhn_to_mnist"]
    probe_data = df.groupby("embedding")[probe_cols].first().reset_index()
    summary = summary.merge(probe_data, on="embedding", how="left")
    summary_path_out = C.RESULTS_DIR / "step5c_dimension_generation_ablation.csv"
    summary.to_csv(summary_path_out, index=False)

    # ---- P1 style-leakage plot ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (src, tgt) in zip(axes, (("mnist", "svhn"), ("svhn", "mnist"))):
        subset = summary[(summary["source"] == src) & (summary["target"] == tgt)
                         & (summary["method"] == "p1")]
        values = [float(subset[subset["embedding"] == t]["within_digit_style_leakage_mean"].iloc[0])
                  for t in tags]
        x = np.arange(len(tags))
        ax.bar(x, values)
        ax.set_xticks(x, tags)
        ax.set_xlabel("Embedding")
        ax.set_ylabel("Within-digit style leakage")
        ax.set_title(f"{src.upper()} → {tgt.upper()}")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Step 5(c): Style Leakage by Embedding Dimension")
    fig.tight_layout()
    plot_path = C.FIG_DIR / "step5c_dimension_style_leakage.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 70 + "\nSTEP 5(c) COMPLETED\n" + "=" * 70)
    print("\nMean and standard deviation (n = %d seeds):" % len(seeds))
    print(summary.to_string(index=False))
    print("\nSaved files:")
    for p in (by_seed_path, summary_path_out, plot_path):
        print(" ", p)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["dim8", "main", "dim256"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 12],
                    help="the assignment asks for at least two model seeds")
    ap.add_argument("--eval-seed", type=int, default=23)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--force", action="store_true", help="ignore archived results and retrain")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the tables/figure from archives")
    args = ap.parse_args()

    if len(set(args.seeds)) < 2:
        ap.error("provide at least two distinct --seeds")
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Project directory:", ROOT)
    print("Device:", args.device, "| tags:", args.tags, "| seeds:", args.seeds)

    if not args.summary_only:
        required = [C.CKPT_DIR / "judge_mnist.torchscript.pt", C.CKPT_DIR / "judge_svhn.torchscript.pt",
                    C.INDEX_DIR / "eval_images.npz", C.INDEX_DIR / "splits.npz", C.INDEX_DIR / "pairs.npz"]
        required += [C.EMB_DIR / f"embed_{t}.npz" for t in args.tags]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

        digests = {t: sha256(C.EMB_DIR / f"embed_{t}.npz") for t in args.tags}
        with SharedOutputGuard():
            for seed in args.seeds:
                for tag in args.tags:
                    print("\n" + "=" * 70 + f"\nSTEP 5(c): {tag}, model seed {seed}\n" + "=" * 70)
                    if not args.force and archived_result_ok(tag, seed, digests[tag]):
                        print("Archived result matches the current embedding; skipping.")
                        continue
                    ensure_models(tag, seed, digests[tag], args.device, args.force)
                    run_command([sys.executable, "scripts/06_generate_eval.py",
                                 "--embedding-tag", tag, "--model-seed", str(seed),
                                 "--eval-seed", str(args.eval_seed),
                                 "--judge-mnist", "checkpoints/judge_mnist.torchscript.pt",
                                 "--judge-svhn", "checkpoints/judge_svhn.torchscript.pt",
                                 "--device", args.device])
                    archive_results(tag, seed)

    summarize(args.tags, args.seeds)


if __name__ == "__main__":
    main()
