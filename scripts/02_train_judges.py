"""Step 2: train the digit judges (MNIST / SVHN) and export TorchScript classifiers.

Usage (from anywhere; the script finds the repository root itself):
    python scripts/02_train_judges.py
    python scripts/02_train_judges.py --domains mnist --epochs 5      # quick test

Outputs:
    checkpoints/judge_{domain}.pt              best (validation-selected) weights
    checkpoints/judge_{domain}.torchscript.pt  scripted model, normalization included
    results/judge_{domain}_trainlog.csv        per-epoch log
    results/judge_{domain}_metrics.json        test metrics
    results/judge_summary.json / judge_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

# Make `import config` / `import src...` work no matter where the script is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as C
from src.data import DOMAINS, images_of, labels_of, load_indices, load_raw

# Judge-specific settings. These are not the fixed Step 2 contrastive settings.
EPOCHS = 25
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 6
# The data already sit in memory as tensors, so worker processes only add overhead
# (and break on Windows/macOS spawn). Keep 0 unless you really need it.
NUM_WORKERS = 0
JUDGE_SEED = 13


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DigitJudge(nn.Module):
    """Compact CNN returning ten logits; input is float NCHW in [0, 1]."""

    def __init__(self, in_channels: int, mean: list[float], std: list[float]):
        super().__init__()
        self.register_buffer(
            "input_mean", torch.tensor(mean, dtype=torch.float32).view(1, in_channels, 1, 1)
        )
        self.register_buffer(
            "input_std", torch.tensor(std, dtype=torch.float32).view(1, in_channels, 1, 1)
        )

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(512, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.input_mean) / self.input_std
        return self.classifier(self.features(x))


def channel_stats(x_uint8: np.ndarray, chunk_size: int = 2048) -> tuple[list[float], list[float]]:
    """Compute per-channel mean/std using only training images, without a large copy."""
    channels = int(x_uint8.shape[1])
    total = torch.zeros(channels, dtype=torch.float64)
    total_sq = torch.zeros(channels, dtype=torch.float64)
    count = 0
    for start in range(0, len(x_uint8), chunk_size):
        batch = torch.from_numpy(np.ascontiguousarray(x_uint8[start:start + chunk_size]))
        batch = batch.to(torch.float32).div_(255.0)
        total += batch.sum(dim=(0, 2, 3), dtype=torch.float64)
        total_sq += (batch.double() ** 2).sum(dim=(0, 2, 3))
        count += batch.shape[0] * batch.shape[2] * batch.shape[3]
    mean = total / count
    var = (total_sq / count - mean.square()).clamp_min(1e-8)
    std = var.sqrt().clamp_min(1e-4)
    return mean.tolist(), std.tolist()


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                device: torch.device, num_workers: int, seed: int) -> DataLoader:
    x_tensor = torch.from_numpy(np.ascontiguousarray(x))  # uint8 NCHW
    y_tensor = torch.from_numpy(np.ascontiguousarray(y.astype(np.int64)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        generator=generator if shuffle else None,
        drop_last=False,
    )


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    n = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True).float().div_(255.0)
            yb = yb.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                loss.backward()
                optimizer.step()
            bs = yb.size(0)
            loss_sum += loss.item() * bs
            correct += (logits.argmax(dim=1) == yb).sum().item()
            n += bs
    return loss_sum / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def class_accuracies(model: nn.Module, loader: DataLoader, device: torch.device) -> list[float]:
    model.eval()
    correct = torch.zeros(10, dtype=torch.long)
    counts = torch.zeros(10, dtype=torch.long)
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).float().div_(255.0)
        yb = yb.to(device, non_blocking=True)
        pred = model(xb).argmax(dim=1)
        for k in range(10):
            mask = yb == k
            counts[k] += mask.sum().cpu()
            correct[k] += ((pred == yb) & mask).sum().cpu()
    return [float(correct[k] / counts[k]) if counts[k] else float("nan") for k in range(10)]


def train_one_domain(domain: str, raw: dict[str, np.ndarray], splits: dict[str, np.ndarray],
                     device: torch.device, args: argparse.Namespace) -> dict:
    seed = args.seed + (0 if domain == "mnist" else 1)
    set_seed(seed)
    print(f"\n===== Training {domain.upper()} judge on {device} =====")

    x_train = images_of(raw, domain, "train", splits)
    y_train = labels_of(raw, domain, "train", splits)
    x_val = images_of(raw, domain, "val", splits)
    y_val = labels_of(raw, domain, "val", splits)
    x_test = images_of(raw, domain, "test", splits)
    y_test = labels_of(raw, domain, "test", splits)

    mean, std = channel_stats(x_train)
    print(f"train/val/test sizes: {len(x_train):,}/{len(x_val):,}/{len(x_test):,}")
    print(f"normalization mean={np.round(mean, 5).tolist()} std={np.round(std, 5).tolist()}")

    train_loader = make_loader(x_train, y_train, args.batch_size, True, device,
                               args.num_workers, seed)
    val_loader = make_loader(x_val, y_val, args.batch_size, False, device,
                             args.num_workers, seed)
    test_loader = make_loader(x_test, y_test, args.batch_size, False, device,
                              args.num_workers, seed)

    model = DigitJudge(x_train.shape[1], mean, std).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )

    ckpt_path = C.CKPT_DIR / f"judge_{domain}.pt"
    log_path = C.RESULTS_DIR / f"judge_{domain}_trainlog.csv"
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.time()

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, device)
            scheduler.step(val_acc)
            lr_now = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr_now])
            f.flush()
            print(
                f"{domain} epoch {epoch:02d}/{args.epochs}: "
                f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val loss={val_loss:.4f} acc={val_acc:.4f} | lr={lr_now:.2g}"
            )

            improved = (val_acc > best_val_acc) or (
                np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
            )
            if improved:
                best_val_acc, best_val_loss, best_epoch = val_acc, val_loss, epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "domain": domain,
                        "in_channels": int(x_train.shape[1]),
                        "mean": mean,
                        "std": std,
                        "model_state_dict": model.state_dict(),
                        "best_epoch": best_epoch,
                        "best_val_acc": best_val_acc,
                        "best_val_loss": best_val_loss,
                        "seed": seed,
                        "training_args": {
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "lr": args.lr,
                            "weight_decay": args.weight_decay,
                        },
                    },
                    ckpt_path,
                )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= args.patience:
                print(f"Early stopping {domain} after epoch {epoch}.")
                break

    # Reload the validation-selected checkpoint before final test evaluation/export.
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    test_loss, test_acc = run_epoch(model, test_loader, device)
    per_class_acc = class_accuracies(model, test_loader, device)

    # The scripted model includes its own normalization and returns raw 10-way logits.
    scripted = torch.jit.script(model.cpu().eval())
    ts_path = C.CKPT_DIR / f"judge_{domain}.torchscript.pt"
    scripted.save(str(ts_path))

    # Verify the exact artifact that downstream scripts will load.
    reloaded = torch.jit.load(str(ts_path), map_location="cpu").eval()
    example = torch.from_numpy(np.ascontiguousarray(x_test[:2])).float().div_(255.0)
    with torch.no_grad():
        out = reloaded(example)
    if tuple(out.shape) != (min(2, len(x_test)), 10):
        raise RuntimeError(f"Unexpected TorchScript output shape for {domain}: {tuple(out.shape)}")

    metrics = {
        "domain": domain,
        "train_size": int(len(x_train)),
        "validation_size": int(len(x_val)),
        "test_size": int(len(x_test)),
        "best_epoch": int(best_epoch),
        "best_validation_accuracy": float(best_val_acc),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_accuracy_by_digit": per_class_acc,
        "normalization_mean": mean,
        "normalization_std": std,
        "checkpoint": str(ckpt_path.relative_to(C.ROOT)),
        "torchscript": str(ts_path.relative_to(C.ROOT)),
        "elapsed_seconds": float(time.time() - start_time),
    }
    metrics_path = C.RESULTS_DIR / f"judge_{domain}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(
        f"{domain} best epoch={best_epoch}, validation accuracy={best_val_acc:.4f}, "
        f"test accuracy={test_acc:.4f}"
    )
    print(f"Saved: {ckpt_path} and {ts_path}")
    return metrics


def check_indices() -> None:
    """Verify that the shared index files exist before loading the datasets."""
    required = [C.INDEX_DIR / name for name in ("splits.npz", "pairs.npz", "prompts.npz")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved index files:\n" + "\n".join(missing) +
            "\nRun scripts/01_make_indices.py first."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    ap.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--seed", type=int, default=JUDGE_SEED)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        ap.error("--epochs, --batch-size and --patience must be positive.")

    device = get_device(args.device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Training settings: {vars(args)}")

    check_indices()
    raw = load_raw()
    splits, _, _ = load_indices()

    results = {d: train_one_domain(d, raw, splits, device, args) for d in args.domains}

    # ---- summaries (no pandas needed) ---------------------------------------
    (C.RESULTS_DIR / "judge_summary.json").write_text(json.dumps(results, indent=2))
    with open(C.RESULTS_DIR / "judge_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "best_epoch", "validation_accuracy", "test_accuracy",
                    "test_loss", "elapsed_seconds"])
        for d, m in results.items():
            w.writerow([d, m["best_epoch"], m["best_validation_accuracy"],
                        m["test_accuracy"], m["test_loss"], m["elapsed_seconds"]])

    print("\nSummary")
    print(f"{'domain':8s} {'epoch':>5s} {'val_acc':>8s} {'test_acc':>9s} {'test_loss':>10s}")
    for d, m in results.items():
        print(f"{d:8s} {m['best_epoch']:5d} {m['best_validation_accuracy']:8.4f} "
              f"{m['test_accuracy']:9.4f} {m['test_loss']:10.4f}")
    print("\nPer-digit test accuracy")
    print("digit " + " ".join(f"{d:>8s}" for d in results))
    for k in range(10):
        print(f"{k:5d} " + " ".join(f"{results[d]['test_accuracy_by_digit'][k]:8.4f}" for d in results))

    # ---- interface check of the exported TorchScript files -------------------
    for d in results:
        path = C.CKPT_DIR / f"judge_{d}.torchscript.pt"
        model = torch.jit.load(str(path), map_location="cpu").eval()
        sample = torch.from_numpy(np.ascontiguousarray(raw[f"{d}_test_x"][:4])).float().div_(255.0)
        with torch.no_grad():
            logits = model(sample)
        print(f"{d}: input={tuple(sample.shape)}, output={tuple(logits.shape)}")
        assert logits.shape == (len(sample), 10)
    print("TorchScript exports passed the interface check.")
    for d in results:
        print(f"  {d}: {C.CKPT_DIR / f'judge_{d}.torchscript.pt'}")


if __name__ == "__main__":
    main()
