"""Step 2: train the contrastive encoders f_M and f_S (fixed recipe), freeze, export embeddings.

Main run:   python scripts/03_train_embedding.py
Ablations:  python scripts/03_train_embedding.py --positives class --tag allpos
            python scripts/03_train_embedding.py --dim 8   --tag dim8
            python scripts/03_train_embedding.py --dim 256 --tag dim256
Smoke test: python scripts/03_train_embedding.py --steps 200 --tag smoke

Outputs:
  checkpoints/embed_{tag}.pt           f_M, f_S, loss state (frozen encoders for the team)
  embeddings/embed_{tag}.npz           e for every image: {d}_{split} (N,dim), {d}_{split}_y, {d}_{split}_idx
  results/embed_{tag}_trainlog.csv     step, train loss, temperature, val loss
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config as C
from src.data import DOMAINS, images_of, labels_of, load_indices, load_raw, to_float
from src.encoders import MNISTEncoder, SVHNEncoder, SymmetricInfoNCE, count_params, embed_all


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=C.EMB_DIM)
    ap.add_argument("--positives", choices=["pair", "class"], default="pair")
    ap.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    torch.manual_seed(C.SEED_EMBED)
    rng = np.random.default_rng(C.SEED_EMBED)
    print(f"device={device} dim={args.dim} positives={args.positives} steps={args.steps}")

    raw = load_raw()
    splits, pairs, _ = load_indices()

    # Whole torchvision pools on the device as uint8 (~280 MB); pair indices point into them.
    X = {(d, p): torch.as_tensor(raw[f"{d}_{p}_x"], device=device) for d in DOMAINS for p in ("train", "test")}
    Y = {(d, p): torch.as_tensor(raw[f"{d}_{p}_y"], device=device) for d in DOMAINS for p in ("train", "test")}

    f_m = MNISTEncoder(args.dim).to(device)
    f_s = SVHNEncoder(args.dim).to(device)
    loss_fn = SymmetricInfoNCE(C.TEMP_INIT, args.positives).to(device)
    params = list(f_m.parameters()) + list(f_s.parameters()) + list(loss_fn.parameters())
    opt = torch.optim.Adam(params, lr=C.LR)
    print(f"trainable parameters: f_M {count_params(f_m):,}  f_S {count_params(f_s):,}  "
          f"(+1 temperature)")

    def batch_loss(pb, pool):
        im, isv = pb[:, 0], pb[:, 1]
        e_m = f_m(to_float(X["mnist", pool][im]))
        e_s = f_s(to_float(X["svhn", pool][isv]))
        return loss_fn(e_m, e_s, Y["mnist", pool][im], Y["svhn", pool][isv])

    # fixed validation batches (same every evaluation)
    val_pairs = pairs["val"][rng.permutation(len(pairs["val"]))[: 40 * C.BATCH_SIZE]]
    val_pairs = torch.as_tensor(val_pairs.astype(np.int64), device=device)

    @torch.no_grad()
    def val_loss():
        f_m.eval(); f_s.eval()
        ls = [batch_loss(val_pairs[i:i + C.BATCH_SIZE], "train").item()
              for i in range(0, len(val_pairs), C.BATCH_SIZE)]
        f_m.train(); f_s.train()
        return float(np.mean(ls))

    train_pairs = pairs["train"]
    order, pos = rng.permutation(len(train_pairs)), 0
    log_path = C.RESULTS_DIR / f"embed_{args.tag}_trainlog.csv"
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "temperature", "val_loss"])

    f_m.train(); f_s.train()
    running, t0 = [], time.time()
    step = 0
    while step < args.steps:  # one iteration = one successful optimizer step (fp32, no skipped steps)
        if pos + C.BATCH_SIZE > len(order):          # new epoch over the pair list
            order, pos = rng.permutation(len(train_pairs)), 0
        pb = torch.as_tensor(train_pairs[order[pos:pos + C.BATCH_SIZE]].astype(np.int64), device=device)
        pos += C.BATCH_SIZE

        loss = batch_loss(pb, "train")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        running.append(loss.item())

        if step % C.LOG_EVERY == 0 or step == args.steps:
            vl = val_loss() if (step % C.VAL_EVERY == 0 or step == args.steps) else ""
            writer.writerow([step, np.mean(running), loss_fn.temperature, vl])
            log.flush()
            if vl != "":
                print(f"step {step:6d}  train {np.mean(running):.4f}  val {vl:.4f}  "
                      f"T {loss_fn.temperature:.4f}  {time.time() - t0:.0f}s")
            running = []
    log.close()

    # ---- freeze and save -----------------------------------------------------
    for p in params:
        p.requires_grad_(False)
    ckpt = C.CKPT_DIR / f"embed_{args.tag}.pt"
    torch.save({"f_m": f_m.state_dict(), "f_s": f_s.state_dict(), "loss": loss_fn.state_dict(),
                "dim": args.dim, "positives": args.positives, "steps": step,
                "params": {"f_m": sum(p.numel() for p in f_m.parameters()),
                           "f_s": sum(p.numel() for p in f_s.parameters())}}, ckpt)

    # ---- export embeddings of every image ----------------------------------------
    out = {}
    enc = {"mnist": f_m, "svhn": f_s}
    for d in DOMAINS:
        for split in ("train", "val", "test"):
            out[f"{d}_{split}"] = embed_all(enc[d], images_of(raw, d, split, splits), device)
            out[f"{d}_{split}_y"] = labels_of(raw, d, split, splits)
            out[f"{d}_{split}_idx"] = splits[f"{d}_{split}"]
    np.savez(C.EMB_DIR / f"embed_{args.tag}.npz", **out)
    print(f"saved {ckpt} and {C.EMB_DIR / f'embed_{args.tag}.npz'}  final T={loss_fn.temperature:.4f}")


if __name__ == "__main__":
    main()
