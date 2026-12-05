"""Train P1/P2 in both directions using frozen, paired embeddings."""
import argparse
import copy
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import config as C
from src.data import load_indices
from src.decoders import file_sha256
from src.priors import EmbeddingPrior, gaussian_nll


def positions(indices, lookup):
    result = np.searchsorted(lookup, indices)
    if np.any(result >= len(lookup)) or not np.array_equal(lookup[result], indices):
        raise ValueError('pair index is not present in embedding split')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--embedding-tag', default='step3_source')
    p.add_argument('--seeds', type=int, nargs='+', default=[11, 12])
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--val-every', type=int, default=250)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if not 1 <= args.steps <= 5000 or args.val_every < 1 or args.patience < 1: p.error('invalid training options')
    device = torch.device(args.device); path = C.EMB_DIR / f'embed_{args.embedding_tag}.npz'
    with np.load(path) as f: E = {k: f[k] for k in f.files}
    splits, pairs, _ = load_indices()
    for d in ('mnist', 'svhn'):
        for s in ('train', 'val'):
            if not np.array_equal(E[f'{d}_{s}_idx'], splits[f'{d}_{s}']): raise ValueError(f'{d} {s} split mismatch')
    digest = file_sha256(path); pair_hash = file_sha256(C.INDEX_DIR / 'pairs.npz')
    for src, tgt, cols in [('mnist', 'svhn', (0, 1)), ('svhn', 'mnist', (1, 0))]:
        x = {s: torch.as_tensor(E[f'{src}_{s}'], device=device) for s in ('train', 'val')}
        y = {s: torch.as_tensor(E[f'{tgt}_{s}'], device=device) for s in ('train', 'val')}
        pair_pos = {s: torch.as_tensor(np.stack([positions(pairs[s][:, cols[0]], splits[f'{src}_{s}']),
                            positions(pairs[s][:, cols[1]], splits[f'{tgt}_{s}'])], 1), device=device)
                    for s in ('train', 'val')}
        for seed in args.seeds:
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            dim = x['train'].shape[1]; models = [EmbeddingPrior(dim).to(device), EmbeddingPrior(dim, True).to(device)]
            optim = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in models]
            best = [float('inf'), float('inf')]; stale = [0, 0]; states = [None, None]; best_step = [0, 0]
            order = rng.permutation(len(pair_pos['train'])); pos = 0
            log = C.RESULTS_DIR / f'prior_{src}_to_{tgt}_seed{seed}_trainlog.csv'
            with log.open('w', newline='') as f:
                w = csv.writer(f); w.writerow(['step', 'p1_val_cos_loss', 'p2_val_nll'])
                for step in range(1, args.steps + 1):
                    if pos + 256 > len(order): order = rng.permutation(len(order)); pos = 0
                    ix = pair_pos['train'][torch.as_tensor(order[pos:pos+256], device=device)]; pos += 256
                    a, b = x['train'][ix[:, 0]], y['train'][ix[:, 1]]
                    for j, model in enumerate(models):
                        if stale[j] >= args.patience: continue
                        model.train(); prediction = model(a)
                        loss = (1 - (prediction * b).sum(-1)).mean() if j == 0 else gaussian_nll(*prediction, b)
                        optim[j].zero_grad(set_to_none=True); loss.backward(); optim[j].step()
                    if step % args.val_every and step != args.steps: continue
                    vals = [0., 0.]; n = 0
                    with torch.no_grad():
                        for ix in pair_pos['val'].split(4096):
                            a, b = x['val'][ix[:, 0]], y['val'][ix[:, 1]]
                            for j, model in enumerate(models):
                                model.eval(); pred = model(a)
                                v = (1 - (pred * b).sum(-1)).mean() if j == 0 else gaussian_nll(*pred, b)
                                vals[j] += v.item() * len(ix)
                            n += len(ix)
                    vals = [v / n for v in vals]; w.writerow([step, *vals]); f.flush()
                    print(src, '->', tgt, 'seed', seed, 'step', step, 'validation', vals, flush=True)
                    for j in range(2):
                        if stale[j] >= args.patience: continue
                        if vals[j] < best[j]:
                            best[j] = float(vals[j]); best_step[j] = step; states[j] = copy.deepcopy(models[j].state_dict()); stale[j] = 0
                        else: stale[j] += 1
                    if min(stale) >= args.patience: break
            for j, name in enumerate(('p1', 'p2')):
                out = C.CKPT_DIR / f'prior_{src}_to_{tgt}_{name}_seed{seed}.pt'
                torch.save({'state': states[j], 'kind': name, 'source': src, 'target': tgt, 'seed': seed,
                            'embedding_tag': args.embedding_tag, 'embedding_sha256': digest, 'pairs_sha256': pair_hash,
                            'dim': dim, 'step': best_step[j], 'val_loss': best[j],
                            'params': sum(p.numel() for p in models[j].parameters())}, out)
                print('saved', out, flush=True)


if __name__ == '__main__': main()
