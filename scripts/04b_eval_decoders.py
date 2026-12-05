"""Produce Step 3 reconstructions, swaps, latent probes and style metrics.

Digit retention requires an external judge; pass --judge-mnist/--judge-svhn as
TorchScript classifiers returning ten logits. Their real-image accuracy is also reported.
"""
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
import config as C
from src.data import images_of, labels_of, load_indices, load_raw, to_float
from src.decoders import ImageDecoder, Posterior, file_sha256, kl_per_dimension, reconstruction_loss
from src.style_stats import raw_style, STYLE_NAMES, StyleScaler


def grid(images, path, rows, cols, domain):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.1), squeeze=False)
    for ax, image in zip(axes.flat, images):
        image = image.detach().cpu().numpy().transpose(1, 2, 0)
        ax.imshow(image[..., 0], cmap='gray', vmin=0, vmax=1) if domain == 'mnist' else ax.imshow(np.clip(image, 0, 1))
        ax.axis('off')
    fig.tight_layout(pad=0.1); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--domains', nargs='+', choices=['mnist', 'svhn'], default=['mnist', 'svhn'])
    p.add_argument('--judge-mnist'); p.add_argument('--judge-svhn')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--model-seed', type=int, default=11)
    args = p.parse_args(); device = torch.device(args.device); torch.manual_seed(args.seed)
    raw = load_raw(); splits, _, _ = load_indices()
    with np.load(C.INDEX_DIR / 'eval_images.npz') as f:
        fixed = {k: f[k] for k in f.files}
    for domain in args.domains:
        ck = torch.load(C.CKPT_DIR / f'decoder_{domain}_seed{args.model_seed}.pt', map_location=device, weights_only=True)
        if ck.get('recipe_version') != 2: raise ValueError('checkpoint is not the prescribed decoder recipe')
        embedding_path = C.EMB_DIR / f"embed_{ck['embedding_tag']}.npz"
        if 'embedding_sha256' not in ck:
            raise ValueError('This checkpoint predates embedding fingerprinting; retrain the decoder to verify provenance.')
        if file_sha256(embedding_path) != ck['embedding_sha256']:
            raise ValueError(f'Embedding file differs from the one used for training: {embedding_path}')
        with np.load(embedding_path) as f:
            E = {k: f[k] for k in f.files}
        for split in ('train', 'val', 'test'):
            if not np.array_equal(E[f'{domain}_{split}_idx'], splits[f'{domain}_{split}']):
                raise ValueError(f'{domain} {split}: embedding indices do not match current splits')
        d1 = ImageDecoder(domain, ck['dim']).to(device); d1.load_state_dict(ck['d1']); d1.eval()
        d2 = ImageDecoder(domain, ck['dim'], ck['z_dim']).to(device); d2.load_state_dict(ck['d2']); d2.eval()
        post = Posterior(domain, ck['dim'], ck['z_dim']).to(device); post.load_state_dict(ck['posterior']); post.eval()
        judge_path = getattr(args, 'judge_' + domain)
        judge = torch.jit.load(judge_path, map_location=device).eval() if judge_path else None
        latents, styles, labels = {}, {}, {}
        with torch.no_grad():
            for split in ('train', 'val', 'test'):
                x = images_of(raw, domain, split, splits); e = E[f'{domain}_{split}']; mu_list = []
                for i in range(0, len(x), 512):
                    xx = to_float(x[i:i+512], device); ee = torch.as_tensor(e[i:i+512], device=device)
                    mu, _ = post(xx, ee); mu_list.append(mu.cpu().numpy())
                latents[split] = np.concatenate(mu_list)
                styles[split] = raw_style(domain, to_float(x))
                labels[split] = labels_of(raw, domain, split, splits)
            ids = fixed[f'{domain}_decoder_1000']; pos = np.searchsorted(splits[f'{domain}_test'], ids)
            x = to_float(raw[f'{domain}_test_x'][ids], device); e = torch.as_tensor(E[f'{domain}_test'][pos], device=device)
            mu, lv = post(x, e); zero = torch.zeros_like(mu)
            outputs = {'d1': d1(e), 'd2_mean': d2(e, mu), 'd2_zero': d2(e, zero)}
            scaler = StyleScaler.fit(styles['train'])
            kl_values = kl_per_dimension(mu, lv).mean(0)
            report = {'domain': domain, 'd1_epoch': ck['d1_epoch'], 'd2_epoch': ck['d2_epoch'], 'model_seed': args.model_seed, 'embedding_tag': ck['embedding_tag'],
                      'params_d1': ck['params_d1'], 'params_d2_including_posterior': ck['params_d2'],
                      'embedding_sha256': ck['embedding_sha256'], 'seed': args.seed,
                      'judge_path': str(judge_path) if judge_path else None,
                      'judge_sha256': file_sha256(judge_path) if judge_path else None,
                      'mse': {k: (v-x).square().mean().item() for k, v in outputs.items()},
                      'reconstruction_loss_per_image': {k: reconstruction_loss(domain, v, x).item() for k, v in outputs.items()},
                      'kl_per_dimension': kl_values.cpu().tolist(), 'active_dimensions': int((kl_values > 0.01).sum().item())}
            if judge is not None:
                y = torch.as_tensor(raw[f'{domain}_test_y'][ids], device=device)
                report['digit_accuracy'] = {'real': (judge(x).argmax(1) == y).float().mean().item(),
                    **{k: (judge(v).argmax(1) == y).float().mean().item() for k, v in outputs.items()}}
                correct_real = 0
                test_x, test_y = raw[f'{domain}_test_x'], raw[f'{domain}_test_y']
                for start in range(0, len(test_x), 512):
                    pred = judge(to_float(test_x[start:start+512], device)).argmax(1)
                    correct_real += (pred == torch.as_tensor(test_y[start:start+512], device=device)).sum().item()
                report['judge_real_full_test_accuracy'] = correct_real / len(test_x)
            else:
                report['digit_accuracy'] = None
            figids = fixed[f'{domain}_figure_8'][:, 0]; figpos = np.searchsorted(splits[f'{domain}_test'], figids)
            fx = to_float(raw[f'{domain}_test_x'][figids], device); fe = torch.as_tensor(E[f'{domain}_test'][figpos], device=device)
            fm, _ = post(fx, fe)
            grid(torch.cat([fx, d1(fe), d2(fe, fm), d2(fe, torch.zeros_like(fm))]), C.FIG_DIR / f'decoder_{domain}_seed{args.model_seed}_recon.png', 4, 10, domain)
            z = torch.randn(8, ck['z_dim'], device=device)
            grid(d2(fe[:1].expand(8, -1), z), C.FIG_DIR / f'decoder_{domain}_seed{args.model_seed}_variations.png', 1, 8, domain)
            swap = d2(fe[:, None, :].expand(-1, 10, -1).reshape(100, -1), fm[None, :, :].expand(10, -1, -1).reshape(100, -1))
            grid(swap, C.FIG_DIR / f'decoder_{domain}_seed{args.model_seed}_swap.png', 10, 10, domain)
            swap_stats = raw_style(domain, swap); ref_stats = raw_style(domain, fx)
            report['swap_style_correlation'] = {}
            for j, name in enumerate(STYLE_NAMES[domain]):
                a, b = swap_stats[:, j], np.tile(ref_stats[:, j], 10)
                report['swap_style_correlation'][name] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None
            # All 1,000 fixed images, eight independent z samples each; batch to bound GPU memory.
            sample_styles, pixel_changes, correct = [], [], 0
            all_y = torch.as_tensor(raw[f'{domain}_test_y'][ids], device=device)
            for start in range(0, len(e), 64):
                eb = e[start:start+64]; b = len(eb)
                samples = d2(eb.repeat_interleave(8, dim=0), torch.randn(b * 8, ck['z_dim'], device=device))
                sample_styles.append(scaler(raw_style(domain, samples)).reshape(b, 8, -1))
                images = samples.reshape(b, 8, *samples.shape[1:])
                pixel_changes.append((images[:, 0] - images[:, 1]).abs().flatten(1).mean(1).cpu().numpy())
                if judge is not None:
                    correct += (judge(samples).argmax(1) == all_y[start:start+b].repeat_interleave(8)).sum().item()
            sample_style = np.concatenate(sample_styles)
            report['style_spread_standardized'] = dict(zip(STYLE_NAMES[domain], sample_style.std(axis=1).mean(axis=0).tolist()))
            report['mean_absolute_pixel_change_between_z_samples'] = float(np.concatenate(pixel_changes).mean())
            if judge is not None:
                yy = torch.as_tensor(raw[f'{domain}_test_y'][figids], device=device).repeat_interleave(10)
                report['swap_digit_retention'] = (judge(swap).argmax(1) == yy).float().mean().item()
                report['prior_sample_digit_retention'] = correct / (len(e) * 8)
        best = None
        for c in (0.01, 0.1, 1., 10., 100.):
            model = LogisticRegression(C=c, max_iter=1000).fit(latents['train'], labels['train'])
            score = accuracy_score(labels['val'], model.predict(latents['val']))
            if best is None or score > best[0]: best = (score, c, model)
        report['z_digit_probe'] = {'C': best[1], 'val_accuracy': best[0], 'test_accuracy': accuracy_score(labels['test'], best[2].predict(latents['test']))}
        report['z_style_probes'] = {}
        for j, name in enumerate(STYLE_NAMES[domain]):
            best = None
            for alpha in (0.001, 0.01, 0.1, 1., 10., 100.):
                model = Ridge(alpha=alpha).fit(latents['train'], styles['train'][:, j])
                score = r2_score(styles['val'][:, j], model.predict(latents['val']))
                if best is None or score > best[0]: best = (score, alpha, model)
            report['z_style_probes'][name] = {'alpha': best[1], 'val_r2': best[0], 'test_r2': r2_score(styles['test'][:, j], best[2].predict(latents['test']))}
        with open(C.RESULTS_DIR / f'decoder_{domain}_seed{args.model_seed}_metrics.json', 'w') as f: json.dump(report, f, indent=2)
        print(domain, json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()
