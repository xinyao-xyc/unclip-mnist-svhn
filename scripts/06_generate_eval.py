"""Evaluate both directions, all priors and z=0 controls on fixed test samples."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import config as C
from src.data import images_of, load_indices, load_raw, to_float
from src.decoders import ImageDecoder, file_sha256
from src.priors import EmbeddingPrior
from src.style_stats import raw_style, StyleScaler, STYLE_NAMES


def correlation_matrix(a, b, labels, residual=False):
    if residual:
        a, b = a.copy(), b.copy()
        for digit in range(10):
            mask = labels == digit
            if mask.any():
                a[mask] -= a[mask].mean(axis=0)
                b[mask] -= b[mask].mean(axis=0)
    result = []
    for i in range(a.shape[1]):
        row = []
        for j in range(b.shape[1]):
            if np.std(a[:, i]) < 1e-12 or np.std(b[:, j]) < 1e-12: row.append(None)
            else: row.append(float(abs(np.corrcoef(a[:, i], b[:, j])[0, 1])))
        result.append(row)
    return result


def plot_images(images, domain, path):
    fig, axes = plt.subplots(4, 8, figsize=(9, 4.5))
    for ax, im in zip(axes.flat, images.transpose(1, 0, 2, 3, 4).reshape(-1, *images.shape[2:])):
        im = im.transpose(1, 2, 0)
        if domain == 'mnist': ax.imshow(im[..., 0], cmap='gray', vmin=0, vmax=1)
        else: ax.imshow(np.clip(im, 0, 1))
        ax.axis('off')
    fig.tight_layout(pad=0.1); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--embedding-tag', default='step3_source')
    p.add_argument('--model-seed', type=int, default=11)
    p.add_argument('--eval-seed', type=int, default=23)
    p.add_argument('--judge-mnist', required=True); p.add_argument('--judge-svhn', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(); device = torch.device(args.device)
    path = C.EMB_DIR / f'embed_{args.embedding_tag}.npz'; digest = file_sha256(path)
    with np.load(path) as f: E = {k: f[k] for k in f.files}
    splits, pairs, _ = load_indices(); raw = load_raw()
    with np.load(C.INDEX_DIR / 'eval_images.npz') as f: fixed = {k: f[k] for k in f.files}
    for d in ('mnist', 'svhn'):
        for s in ('train', 'test'):
            if not np.array_equal(E[f'{d}_{s}_idx'], splits[f'{d}_{s}']): raise ValueError(f'{d} {s} split mismatch')
    pair_hash = file_sha256(C.INDEX_DIR / 'pairs.npz')
    scalers = {d: StyleScaler.fit(raw_style(d, to_float(images_of(raw, d, 'train', splits)))) for d in ('mnist', 'svhn')}
    results = []
    for direction, (src, tgt) in enumerate((('mnist', 'svhn'), ('svhn', 'mnist'))):
        rng = np.random.default_rng(args.eval_seed + direction)
        torch.manual_seed(args.eval_seed + direction)
        ids = fixed[f'{src}_gen_1000']; y = raw[f'{src}_test_y'][ids]
        if len(ids) != 1000: raise ValueError('expected 1000 fixed generation images')
        src_pos = np.searchsorted(splits[f'{src}_test'], ids)
        source = torch.as_tensor(E[f'{src}_test'][src_pos], device=device)
        src_style = raw_style(src, to_float(raw[f'{src}_test_x'][ids]))
        target_y = raw[f'{tgt}_test_y']; by_class = [np.flatnonzero(target_y == k) for k in range(10)]
        # Oracle and diversity references are independent draws from the held-out target set.
        oracle = np.stack([rng.choice(by_class[int(k)], 4, replace=False) for k in y])
        reference = np.stack([rng.choice(by_class[int(k)], 4, replace=False) for k in y])
        index_path = C.INDEX_DIR / f'generation_{src}_to_{tgt}_seed{args.eval_seed}.npz'
        np.savez(index_path, source=ids, oracle=oracle, reference=reference)
        target_pos = np.searchsorted(splits[f'{tgt}_test'], oracle)
        oracle_e = torch.as_tensor(E[f'{tgt}_test'][target_pos], device=device)
        reference_pos = np.searchsorted(splits[f'{tgt}_test'], reference)
        reference_e = torch.as_tensor(E[f'{tgt}_test'][reference_pos], device=device)
        refs = raw[f'{tgt}_test_x'][reference.reshape(-1)]
        real_style = scalers[tgt](raw_style(tgt, to_float(refs))).reshape(1000, 4, -1)
        real_spread = real_style.std(axis=1).mean(axis=0)
        ckpath = C.CKPT_DIR / f'decoder_{tgt}_seed{args.model_seed}.pt'
        ck = torch.load(ckpath, map_location=device, weights_only=True)
        if ck['embedding_sha256'] != digest or ck['recipe_version'] != 2: raise ValueError('decoder embedding mismatch')
        decoder = ImageDecoder(tgt, ck['dim'], ck['z_dim']).to(device); decoder.load_state_dict(ck['d2']); decoder.eval()
        judge_path = getattr(args, f'judge_{tgt}')
        judge = torch.jit.load(judge_path, map_location=device).eval()
        judge_correct = 0
        with torch.no_grad():
            for start in range(0, len(target_y), 512):
                pred = judge(to_float(raw[f'{tgt}_test_x'][start:start+512], device)).argmax(1)
                judge_correct += (pred == torch.as_tensor(target_y[start:start+512], device=device)).sum().item()
        judge_acc = judge_correct / len(target_y)
        priors = {}
        for name in ('p1', 'p2'):
            pp = C.CKPT_DIR / f'prior_{src}_to_{tgt}_{name}_seed{args.model_seed}.pt'
            pc = torch.load(pp, map_location=device, weights_only=True)
            if pc['embedding_sha256'] != digest or pc['pairs_sha256'] != pair_hash: raise ValueError('prior provenance mismatch')
            prior = EmbeddingPrior(pc['dim'], name == 'p2').to(device); prior.load_state_dict(pc['state']); prior.eval()
            priors[name] = (prior, pc)
        # Compare against independently drawn same-digit target embeddings.
        for method in ('p0', 'p1', 'p2', 'oracle', 'p1_z0', 'p2_z0'):
            st, correct, cosine, figures = [], 0, [], []
            with torch.no_grad():
                for start in range(0, len(ids), 64):
                    e = source[start:start+64]; b = len(e); repeated = e.repeat_interleave(4, 0)
                    if method == 'p0': mapped = repeated
                    elif method == 'oracle': mapped = oracle_e[start:start+b].reshape(-1, e.shape[1])
                    else: mapped = priors[method[:2]][0].sample(repeated)
                    target = reference_e[start:start+b].reshape(-1, e.shape[1])
                    cosine.append((mapped * target).sum(-1).cpu().numpy())
                    z = torch.zeros(len(mapped), ck['z_dim'], device=device) if method.endswith('_z0') else torch.randn(len(mapped), ck['z_dim'], device=device)
                    out = decoder(mapped, z)
                    correct += (judge(out).argmax(1) == torch.as_tensor(y[start:start+b], device=device).repeat_interleave(4)).sum().item()
                    st.append(raw_style(tgt, out).reshape(b, 4, -1))
                    if start == 0: figures = out.reshape(b, 4, *out.shape[1:])[:8].cpu().numpy()
            styles = np.concatenate(st); standardized = scalers[tgt](styles.reshape(-1, styles.shape[-1])).reshape(styles.shape)
            src_repeat = np.repeat(src_style, 4, axis=0); yy = np.repeat(y, 4)
            result = {'source': src, 'target': tgt, 'method': method, 'model_seed': args.model_seed, 'eval_seed': args.eval_seed,
                      'embedding_sha256': digest, 'decoder_sha256': file_sha256(ckpath), 'judge_sha256': file_sha256(judge_path),
                      'judge_real_test_accuracy': judge_acc, 'coherence': correct / (len(ids) * 4),
                      'style_spread_standardized': dict(zip(STYLE_NAMES[tgt], standardized.std(axis=1).mean(axis=0).tolist())),
                      'real_same_digit_style_spread_standardized': dict(zip(STYLE_NAMES[tgt], real_spread.tolist())),
                      'source_style_names': STYLE_NAMES[src], 'target_style_names': STYLE_NAMES[tgt],
                      'style_leakage_abs_corr': correlation_matrix(src_repeat, styles.reshape(-1, styles.shape[-1]), yy),
                      'style_leakage_within_digit_abs_corr': correlation_matrix(src_repeat, styles.reshape(-1, styles.shape[-1]), yy, True),
                      'prior_output_to_same_digit_target_cosine': float(np.concatenate(cosine).mean()),
                      'prior_params': priors[method[:2]][1]['params'] if method[:2] in priors else 0}
            results.append(result)
            plot_images(figures, tgt, C.FIG_DIR / f'gen_{src}_to_{tgt}_{method}_seed{args.model_seed}.png')
            print(src, tgt, method, 'coherence', result['coherence'], flush=True)
    # Geometry over all stored test pairs and equally many random cross-domain pairs.
    em, es = E['mnist_test'], E['svhn_test']; tp = pairs['test']; sums = 0.
    for start in range(0, len(tp), 16384):
        batch = tp[start:start+16384]
        m = em[np.searchsorted(splits['mnist_test'], batch[:, 0])]
        s = es[np.searchsorted(splits['svhn_test'], batch[:, 1])]
        sums += float((m * s).sum())
    rng = np.random.default_rng(args.eval_seed); random_sum = 0.
    for start in range(0, len(tp), 16384):
        n = min(16384, len(tp)-start)
        random_sum += float((em[rng.integers(len(em), size=n)] * es[rng.integers(len(es), size=n)]).sum())
    geometry = {'test_pair_cosine': sums / len(tp), 'random_pair_cosine': random_sum / len(tp),
                'mean_embedding_distance': float(np.linalg.norm(em.mean(0) - es.mean(0)))}
    out = C.RESULTS_DIR / f'generation_seed{args.model_seed}.json'
    with out.open('w') as f: json.dump({'geometry': geometry, 'runs': results}, f, indent=2)
    print('saved', out, flush=True)


if __name__ == '__main__': main()
