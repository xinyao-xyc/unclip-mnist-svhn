"""Train temporary digit judges for Step 3; replace with the team's judges if available."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import config as C
from src.data import images_of, labels_of, load_indices, load_raw, to_float


class Judge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Linear(128, 10))
    def forward(self, x): return self.net(x)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(); torch.manual_seed(19); device = torch.device(args.device)
    raw = load_raw(); splits, _, _ = load_indices()
    for domain in ('mnist', 'svhn'):
        x = {s: torch.from_numpy(images_of(raw, domain, s, splits)) for s in ('train', 'val', 'test')}
        y = {s: torch.from_numpy(labels_of(raw, domain, s, splits)).long() for s in x}
        model = Judge(1 if domain == 'mnist' else 3).to(device); opt = torch.optim.Adam(model.parameters(), lr=0.001)
        best = 0.; path = C.CKPT_DIR / f'local_judge_{domain}.torchscript.pt'
        for epoch in range(args.epochs):
            model.train()
            for ids in torch.randperm(len(x['train'])).split(256):
                logits = model(to_float(x['train'][ids], device)); loss = nn.functional.cross_entropy(logits, y['train'][ids].to(device))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            model.eval(); correct = 0
            with torch.no_grad():
                for ids in torch.arange(len(x['val'])).split(512):
                    correct += (model(to_float(x['val'][ids], device)).argmax(1) == y['val'][ids].to(device)).sum().item()
            acc = correct / len(x['val']); print(domain, epoch + 1, 'val accuracy', acc, flush=True)
            if acc > best:
                best = acc; torch.jit.script(model).save(str(path))
        model = torch.jit.load(str(path), map_location=device); correct = 0
        with torch.no_grad():
            for ids in torch.arange(len(x['test'])).split(512):
                correct += (model(to_float(x['test'][ids], device)).argmax(1) == y['test'][ids].to(device)).sum().item()
        with open(C.RESULTS_DIR / f'local_judge_{domain}_metrics.json', 'w') as f:
            json.dump({'val_accuracy': best, 'test_accuracy': correct / len(x['test']), 'epochs': args.epochs}, f, indent=2)


if __name__ == '__main__': main()
