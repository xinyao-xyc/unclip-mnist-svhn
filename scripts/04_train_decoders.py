"""Project 5, Step 3: train both decoders with the prescribed recipe."""
import argparse
import copy
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import config as C
from src.data import images_of, load_indices, load_raw, to_float
from src.decoders import ImageDecoder, Posterior, file_sha256, kl_per_dimension, reconstruction_loss


def train(domain, seed, args, raw, splits, embeddings, digest, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    for split in ('train', 'val'):
        if not np.array_equal(embeddings[f'{domain}_{split}_idx'], splits[f'{domain}_{split}']):
            raise ValueError(f'{domain} {split}: embedding indices differ from splits')
    dim = embeddings[f'{domain}_train'].shape[1]
    x = {s: torch.from_numpy(images_of(raw, domain, s, splits)) for s in ('train', 'val')}
    e = {s: torch.from_numpy(embeddings[f'{domain}_{s}']) for s in x}
    d1, d2 = ImageDecoder(domain, dim).to(device), ImageDecoder(domain, dim, 16).to(device)
    posterior = Posterior(domain, dim, 16).to(device)
    opt1 = torch.optim.Adam(d1.parameters(), lr=1e-3)
    opt2 = torch.optim.Adam(list(d2.parameters()) + list(posterior.parameters()), lr=1e-3)
    models = (d1, d2); best = [float('inf'), float('inf')]; stale = [0, 0]; states = [None, None]; best_epoch = [0, 0]
    log_path = C.RESULTS_DIR / f'decoder_{domain}_seed{seed}_trainlog.csv'
    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['epoch', 'train_d1_recon', 'train_d2_recon', 'train_kl', 'val_d1_recon', 'val_d2_mean_recon'])
        for epoch in range(1, args.epochs + 1):
            d1.train(stale[0] < 4); d2.train(stale[1] < 4); posterior.train(stale[1] < 4); totals = np.zeros(3); count = 0
            for ids in torch.randperm(len(x['train'])).split(128):
                # BatchNorm requires at least two examples during training.
                if len(ids) < 2: continue
                image = to_float(x['train'][ids], device); emb = e['train'][ids].to(device)
                l1 = reconstruction_loss(domain, d1(emb), image)
                mu, lv = posterior(image, emb)
                z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                l2 = reconstruction_loss(domain, d2(emb, z), image)
                kl = kl_per_dimension(mu, lv).sum(1).mean()
                if stale[0] < 4:
                    opt1.zero_grad(set_to_none=True); l1.backward(); opt1.step()
                if stale[1] < 4:
                    opt2.zero_grad(set_to_none=True); (l2 + kl).backward(); opt2.step()
                totals += np.array([l1.item(), l2.item(), kl.item()]) * len(ids); count += len(ids)
            d1.eval(); d2.eval(); posterior.eval(); vals = np.zeros(2); nv = 0
            with torch.no_grad():
                for start in range(0, len(x['val']), 128):
                    image = to_float(x['val'][start:start+128], device); emb = e['val'][start:start+128].to(device)
                    mu, _ = posterior(image, emb)
                    vals += np.array([reconstruction_loss(domain, d1(emb), image).item(), reconstruction_loss(domain, d2(emb, mu), image).item()]) * len(image); nv += len(image)
            vals /= nv; writer.writerow([epoch, *(totals / count), *vals]); f.flush()
            print(domain, 'seed', seed, 'epoch', epoch, 'val reconstruction', vals, flush=True)
            for i in range(2):
                if stale[i] >= 4: continue
                if vals[i] < best[i]:
                    best[i] = vals[i]; best_epoch[i] = epoch; stale[i] = 0
                    states[i] = (copy.deepcopy(models[i].state_dict()), copy.deepcopy(posterior.state_dict()) if i == 1 else None)
                else:
                    stale[i] += 1
            # Stop only when both independently selected decoders meet patience.
            if min(stale) >= 4: break
    out = C.CKPT_DIR / f'decoder_{domain}_seed{seed}.pt'
    torch.save({'recipe_version': 2, 'domain': domain, 'embedding_tag': args.embedding_tag, 'embedding_sha256': digest,
                'dim': dim, 'z_dim': 16, 'seed': seed, 'd1_epoch': best_epoch[0], 'd2_epoch': best_epoch[1],
                'd1_val_recon': float(best[0]), 'd2_val_recon': float(best[1]), 'd1': states[0][0], 'd2': states[1][0],
                'posterior': states[1][1], 'params_d1': sum(p.numel() for p in d1.parameters()),
                'params_d2': sum(p.numel() for p in d2.parameters()) + sum(p.numel() for p in posterior.parameters())}, out)
    print('saved', out, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--embedding-tag', default='main')
    p.add_argument('--domains', nargs='+', choices=['mnist', 'svhn'], default=['mnist', 'svhn'])
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 12])
    p.add_argument('--epochs', type=int, default=30, choices=range(1, 31))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(); path = C.EMB_DIR / f'embed_{args.embedding_tag}.npz'
    if not path.exists(): p.error(f'missing {path}; export the frozen embeddings first')
    raw = load_raw(); splits, _, _ = load_indices()
    with np.load(path) as f: embeddings = {k: f[k] for k in f.files}
    digest = file_sha256(path); device = torch.device(args.device)
    for domain in args.domains:
        for seed in args.seeds: train(domain, seed, args, raw, splits, embeddings, digest, device)


if __name__ == '__main__': main()
