"""Step 5(a): P1-mapped spherical interpolation, fixed z=0, and Judge probabilities.

Run from the project root:
  python scripts/07_step5a_interpolation.py --embedding-tag main --model-seed 11

For each direction this uses the five fixed digit-pair rows in
 data/indices/eval_images.npz, decodes 11 SLERP points per pair, and saves
 image grids, Judge-probability heatmaps, and an NPZ with all numeric outputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import config as C
from src.data import load_raw, to_float
from src.decoders import ImageDecoder, file_sha256
from src.priors import EmbeddingPrior


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # compatibility with older torch versions
        return torch.load(path, map_location=device)


def positions_for_test_indices(all_indices: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(all_indices, wanted)
    if np.any(pos >= len(all_indices)) or not np.array_equal(all_indices[pos], wanted):
        raise ValueError("A fixed evaluation index is absent from the embedding test array.")
    return pos


def load_p1(src: str, tgt: str, seed: int, embedding_digest: str,
            device: torch.device, embedding_tag: str) -> EmbeddingPrior:
    path = C.CKPT_DIR / f"prior_{src}_to_{tgt}_p1_seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing P1 checkpoint: {path}. Run scripts/05_train_priors.py first.")
    ck = safe_torch_load(path, device)
    if ck.get("embedding_sha256") != embedding_digest:
        raise ValueError(f"Embedding fingerprint mismatch in {path}; retrain P1 using embed_{embedding_tag}.npz.")
    model = EmbeddingPrior(dim=ck["dim"], stochastic=False).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model


def load_decoder_and_judge(domain: str, seed: int, dim: int, embedding_digest: str,
                           device: torch.device):
    ck_path = C.CKPT_DIR / f"decoder_{domain}_seed{seed}.pt"
    if not ck_path.exists():
        raise FileNotFoundError(f"Missing decoder checkpoint: {ck_path}. Run scripts/04_train_decoders.py first.")
    ck = safe_torch_load(ck_path, device)
    if ck.get("embedding_sha256") != embedding_digest:
        raise ValueError(f"Embedding fingerprint mismatch in {ck_path}; retrain D2 with the selected embedding.")
    decoder = ImageDecoder(domain, ck["dim"], ck["z_dim"]).to(device)
    decoder.load_state_dict(ck["d2"])
    decoder.eval()
    judge_path = C.CKPT_DIR / f"judge_{domain}.torchscript.pt"
    if not judge_path.exists():
        raise FileNotFoundError(f"Missing Judge: {judge_path}")
    judge = torch.jit.load(str(judge_path), map_location=device).eval()
    return decoder, ck["z_dim"], judge


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical interpolation between two unit vectors, returned unit-normalized."""
    a = F.normalize(a.reshape(1, -1), dim=-1).squeeze(0)
    b = F.normalize(b.reshape(1, -1), dim=-1).squeeze(0)
    dot = torch.sum(a * b).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    if torch.abs(sin_theta) < 1e-6:
        out = (1.0 - t) * a + t * b
    else:
        out = (torch.sin((1.0 - t) * theta) / sin_theta) * a
        out = out + (torch.sin(t * theta) / sin_theta) * b
    return F.normalize(out.reshape(1, -1), dim=-1).squeeze(0)


def show_image(ax, image: np.ndarray, domain: str):
    image = np.clip(image, 0.0, 1.0)
    if domain == "mnist":
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.transpose(image, (1, 2, 0)))
    ax.set_xticks([])
    ax.set_yticks([])


def plot_grid(images: np.ndarray, digit_pairs: np.ndarray, ts: np.ndarray,
              src: str, tgt: str, seed: int):
    fig, axes = plt.subplots(5, 11, figsize=(15, 7.6))
    for j, t in enumerate(ts):
        axes[0, j].set_title(f"{t:.1f}", fontsize=8)
    for i in range(5):
        a, b = map(int, digit_pairs[i])
        axes[i, 0].set_ylabel(f"{a} → {b}", rotation=0, labelpad=22, va="center", fontsize=9)
        for j in range(11):
            show_image(axes[i, j], images[i, j], tgt)
    fig.suptitle(f"Step 5(a): {src.upper()} → {tgt.upper()} | spherical interpolation (fixed z = 0)", y=1.01)
    fig.tight_layout(pad=0.35)
    out = C.FIG_DIR / f"step5a_slerp_{src}_to_{tgt}_seed{seed}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_probabilities(probabilities: np.ndarray, digit_pairs: np.ndarray,
                       src: str, tgt: str, seed: int):
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    image = None
    for i, ax in enumerate(axes):
        a, b = map(int, digit_pairs[i])
        image = ax.imshow(probabilities[i].T, aspect="auto", origin="lower",
                           vmin=0.0, vmax=1.0, interpolation="nearest", cmap="viridis")
        ax.set_yticks(range(10))
        ax.set_ylabel(f"{a} → {b}\nclass", rotation=0, labelpad=24, va="center")
        ax.set_xticks([0, 5, 10], ["0.0", "0.5", "1.0"])
    axes[-1].set_xlabel("Interpolation parameter t")
    fig.suptitle(f"Step 5(a): Judge probabilities | {src.upper()} → {tgt.upper()}", y=0.995)
    fig.colorbar(image, ax=list(axes), label="Judge probability", shrink=0.85, pad=0.02)
    fig.tight_layout(rect=[0, 0, 0.94, 0.98])
    out = C.FIG_DIR / f"step5a_probabilities_{src}_to_{tgt}_seed{seed}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_direction(src: str, tgt: str, E: dict[str, np.ndarray], fixed: dict[str, np.ndarray],
                  raw: dict[str, np.ndarray], args, device: torch.device,
                  embedding_digest: str):
    key = f"{src}_interp_pairs"
    pairs = fixed[key].astype(np.int64)
    expected = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])
    src_labels = raw[f"{src}_test_y"][pairs]
    if not np.array_equal(src_labels, expected):
        raise ValueError(f"{key} no longer contains the documented five digit pairs: {src_labels.tolist()}")

    src_pos = positions_for_test_indices(E[f"{src}_test_idx"], pairs.reshape(-1))
    src_e = torch.as_tensor(E[f"{src}_test"][src_pos], dtype=torch.float32, device=device).reshape(5, 2, -1)
    p1 = load_p1(src, tgt, args.model_seed, embedding_digest, device, args.embedding_tag)
    decoder, z_dim, judge = load_decoder_and_judge(tgt, args.model_seed, src_e.shape[-1], embedding_digest, device)
    ts = np.linspace(0.0, 1.0, 11, dtype=np.float32)
    all_images, all_probs, all_embs = [], [], []

    with torch.no_grad():
        for i in range(5):
            target_ends = p1(src_e[i])  # P1 maps each source endpoint into target embedding space.
            path = torch.stack([slerp(target_ends[0], target_ends[1], float(t)) for t in ts])
            z_fixed = torch.zeros(len(ts), z_dim, device=device)  # same fixed z for all 11 points
            generated = decoder(path, z_fixed).clamp(0, 1)
            logits = judge(generated)
            probs = torch.softmax(logits, dim=-1)
            all_images.append(generated.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_embs.append(path.cpu().numpy())

    images = np.stack(all_images)       # (5, 11, C, H, W)
    probabilities = np.stack(all_probs) # (5, 11, 10)
    embeddings = np.stack(all_embs)     # (5, 11, dim)
    grid_path = plot_grid(images, src_labels, ts, src, tgt, args.model_seed)
    prob_path = plot_probabilities(probabilities, src_labels, src, tgt, args.model_seed)
    npz_path = C.RESULTS_DIR / f"step5a_{src}_to_{tgt}_seed{args.model_seed}.npz"
    np.savez_compressed(npz_path, source_indices=pairs, source_digits=src_labels,
                        t=ts, target_embeddings=embeddings, generated_images=images,
                        judge_probabilities=probabilities, fixed_z=np.zeros(z_dim, dtype=np.float32))
    print(f"\n{src} -> {tgt}")
    print(f"  interpolation grid: {grid_path}")
    print(f"  Judge probabilities: {prob_path}")
    print(f"  numeric results: {npz_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embedding-tag", default="main")
    p.add_argument("--model-seed", type=int, default=11)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    emb_path = C.EMB_DIR / f"embed_{args.embedding_tag}.npz"
    if not emb_path.exists():
        p.error(f"Missing {emb_path}; upload/copy the exported frozen embedding file first.")
    embedding_digest = file_sha256(emb_path)
    with np.load(emb_path) as f:
        E = {k: f[k] for k in f.files}
    with np.load(C.INDEX_DIR / "eval_images.npz") as f:
        fixed = {k: f[k] for k in f.files}
    raw = load_raw()
    for src, tgt in (("mnist", "svhn"), ("svhn", "mnist")):
        run_direction(src, tgt, E, fixed, raw, args, device, embedding_digest)
    print("\nStep 5(a) finished.")


if __name__ == "__main__":
    main()
