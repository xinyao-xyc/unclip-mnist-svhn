"""Step 5(b): cross-domain style transfer with P1 content and posterior-mean z.

Run from project root:
  python scripts/08_step5b_style_transfer.py --embedding-tag main --model-seed 11

For each direction, uses the fixed five content images and five target-domain
style references in eval_images.npz. The style reference's own target embedding
and image are fed to the target Posterior; its posterior mean is combined with
P1(content_embedding) in the target D2 decoder.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
from src.data import load_raw, to_float
from src.decoders import ImageDecoder, Posterior, file_sha256
from src.priors import EmbeddingPrior


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def positions_for_test_indices(all_indices: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(all_indices, wanted)
    if np.any(pos >= len(all_indices)) or not np.array_equal(all_indices[pos], wanted):
        raise ValueError("A fixed evaluation index is absent from the embedding test array.")
    return pos


def show_image(ax, image: np.ndarray, domain: str):
    image = np.clip(image, 0.0, 1.0)
    if domain == "mnist":
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.transpose(image, (1, 2, 0)))
    ax.set_xticks([])
    ax.set_yticks([])


def run_direction(src: str, tgt: str, E: dict[str, np.ndarray], fixed: dict[str, np.ndarray],
                  raw: dict[str, np.ndarray], args, device: torch.device,
                  embedding_digest: str):
    content_ids = fixed[f"{src}_content_5"].astype(np.int64)
    style_ids = fixed[f"{tgt}_style_ref_5"].astype(np.int64)
    content_pos = positions_for_test_indices(E[f"{src}_test_idx"], content_ids)
    style_pos = positions_for_test_indices(E[f"{tgt}_test_idx"], style_ids)
    content_e = torch.as_tensor(E[f"{src}_test"][content_pos], dtype=torch.float32, device=device)
    style_e = torch.as_tensor(E[f"{tgt}_test"][style_pos], dtype=torch.float32, device=device)
    content_y = raw[f"{src}_test_y"][content_ids]
    style_y = raw[f"{tgt}_test_y"][style_ids]
    content_images = raw[f"{src}_test_x"][content_ids]
    style_images = raw[f"{tgt}_test_x"][style_ids]

    p1_path = C.CKPT_DIR / f"prior_{src}_to_{tgt}_p1_seed{args.model_seed}.pt"
    dec_path = C.CKPT_DIR / f"decoder_{tgt}_seed{args.model_seed}.pt"
    if not p1_path.exists():
        raise FileNotFoundError(f"Missing P1 checkpoint: {p1_path}. Run scripts/05_train_priors.py first.")
    if not dec_path.exists():
        raise FileNotFoundError(f"Missing decoder checkpoint: {dec_path}. Run scripts/04_train_decoders.py first.")
    p1_ck = safe_torch_load(p1_path, device)
    dec_ck = safe_torch_load(dec_path, device)
    if p1_ck.get("embedding_sha256") != embedding_digest or dec_ck.get("embedding_sha256") != embedding_digest:
        raise ValueError("Embedding fingerprint mismatch. D2 and P1 must be trained with the selected embedding file.")

    prior = EmbeddingPrior(p1_ck["dim"], stochastic=False).to(device)
    prior.load_state_dict(p1_ck["state"])
    prior.eval()
    decoder = ImageDecoder(tgt, dec_ck["dim"], dec_ck["z_dim"]).to(device)
    decoder.load_state_dict(dec_ck["d2"])
    decoder.eval()
    posterior = Posterior(tgt, dec_ck["dim"], dec_ck["z_dim"]).to(device)
    posterior.load_state_dict(dec_ck["posterior"])
    posterior.eval()
    judge_path = C.CKPT_DIR / f"judge_{tgt}.torchscript.pt"
    judge = torch.jit.load(str(judge_path), map_location=device).eval()

    with torch.no_grad():
        mapped_content = prior(content_e)  # 5 target-domain content embeddings
        style_x = to_float(style_images, device)
        style_mu, _ = posterior(style_x, style_e)  # posterior mean for each reference style image
        # For each content digit, combine the same P1 content with all five style-reference z means.
        all_generated, all_probs = [], []
        for i in range(5):
            e_i = mapped_content[i:i+1].expand(5, -1)
            generated = decoder(e_i, style_mu).clamp(0, 1)
            probabilities = torch.softmax(judge(generated), dim=-1)
            all_generated.append(generated.cpu().numpy())
            all_probs.append(probabilities.cpu().numpy())

    images = np.stack(all_generated)       # (5 content, 5 style, C, H, W)
    probabilities = np.stack(all_probs) # (5 content, 5 style, 10 classes)
    predictions = probabilities.argmax(axis=-1)
    expected_prob = probabilities[np.arange(5)[:, None], np.arange(5)[None, :], content_y[:, None]]

    # A 6x6 labelled presentation: first row/column show the actual style/content inputs;
    # the central 5x5 cells are the requested generated grid.
    fig, axes = plt.subplots(6, 6, figsize=(10.5, 10.5))
    axes[0, 0].text(0.5, 0.5, "Content ↓\nStyle →", ha="center", va="center", fontsize=9)
    axes[0, 0].axis("off")
    for j in range(5):
        show_image(axes[0, j+1], style_images[j], tgt)
        axes[0, j+1].set_title(f"Style {j+1}\ndigit {style_y[j]}", fontsize=8)
    for i in range(5):
        show_image(axes[i+1, 0], content_images[i], src)
        axes[i+1, 0].set_ylabel(f"Content {i+1}\ndigit {content_y[i]}", rotation=0,
                               labelpad=35, va="center", fontsize=8)
        for j in range(5):
            show_image(axes[i+1, j+1], images[i, j], tgt)
    fig.suptitle(f"Step 5(b): {src.upper()} content → {tgt.upper()} style (central 5×5 = generated)", y=0.995)
    fig.tight_layout(pad=0.35)
    fig_path = C.FIG_DIR / f"step5b_style_transfer_{src}_to_{tgt}_seed{args.model_seed}.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    npz_path = C.RESULTS_DIR / f"step5b_{src}_to_{tgt}_seed{args.model_seed}.npz"
    np.savez_compressed(npz_path, content_indices=content_ids, content_digits=content_y,
                        style_indices=style_ids, style_digits=style_y,
                        posterior_means=style_mu.cpu().numpy(), mapped_content_embeddings=mapped_content.cpu().numpy(),
                        generated_images=images, judge_probabilities=probabilities,
                        judge_predictions=predictions)

    csv_path = C.RESULTS_DIR / f"step5b_{src}_to_{tgt}_seed{args.model_seed}_judge.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["content_index", "content_digit", "style_reference_index", "style_reference_digit",
                         "judge_prediction", "probability_of_content_digit"])
        for i in range(5):
            for j in range(5):
                writer.writerow([int(content_ids[i]), int(content_y[i]), int(style_ids[j]), int(style_y[j]),
                                 int(predictions[i, j]), float(expected_prob[i, j])])

    print(f"\n{src} content -> {tgt} style")
    print(f"  generated grid: {fig_path}")
    print(f"  numeric results: {npz_path}")
    print(f"  Judge diagnostic: {csv_path}")
    print(f"  Mean probability of the source content digit: {expected_prob.mean():.4f}")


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
    print("\nStep 5(b) finished.")


if __name__ == "__main__":
    main()
