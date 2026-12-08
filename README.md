# unCLIP-like cross-domain generation (MNIST–SVHN)

ECE 685D (Fall 2026) final project, Project 5. A small unCLIP-style pipeline:
a contrastive embedding shared by MNIST (MLP encoder) and SVHN (CNN encoder),
decoders that turn an embedding back into an image, and priors that map an embedding
of one domain to an embedding of the other.

## Setup

```bash
pip install -r requirements.txt
```

The datasets are downloaded by torchvision on the first run into `data/`
(MNIST ~50 MB; SVHN `train_32x32.mat` + `test_32x32.mat` ~240 MB; the "extra" set is not used).
A GPU is recommended (Colab or DCC). The full Step 2 run takes minutes on a GPU, about an hour on a CPU.

**Colab**
```python
!git clone https://github.com/<owner>/unclip-mnist-svhn.git
%cd unclip-mnist-svhn
!pip install -q -r requirements.txt
!python scripts/01_make_indices.py
```

## Reproducing every table and figure

Run the scripts in order from the repository root.

| Step | Command | Produces |
|---|---|---|
| 1. Data | `python scripts/01_make_indices.py` | `data/indices/*.npz` (splits, pairs, prompts, fixed evaluation images) |
| 2. Judges | `python scripts/02_train_judges.py` | `results/judge_mnist_metrics.json`, `results/judge_svhn_metrics.json`, `results/judge_mnist_trainlog.csv`, `results/judge_svhn_trainlog.csv`, checkpoints |
| 2. Embedding | `python scripts/03_train_embedding.py` | `checkpoints/embed_main.pt`, `embeddings/embed_main.npz`, `results/embed_main_trainlog.csv` |
| 2. Embedding eval | `python scripts/03b_eval_embedding.py` | `results/embedding_summary.csv`, `results/embedding_style_probes.csv`, `figures/embed_main_loss.png` |
| 5c. Embedding ablations | `bash scripts/run_step2_all.sh` | same tables with rows `main`, `allpos`, `dim8`, `dim256` |
| 3. Decoders | see "Step 3: decoders" below | `results/decoder_{mnist,svhn}_summary.json`, `figures/decoder_*` |
| 4. Priors + generation | `python scripts/05_train_priors.py`, `scripts/06_generate_eval.py` | two-seed prior checkpoints, generation figures and metrics |
| 5. Exploration | `python scripts/07_step5a_interpolation.py`, `python scripts/08_step5b_style_transfer.py`, `python scripts/09_step5c_ablation_summary.py`, `python scripts/07_exploration.py` | `results/step5*`, `figures/step5*` (`07_exploration.py` is exported from a Colab notebook; run it in Colab) |

### Which results are used in the report

* Table 1 (embedding), Table 5 (embedding geometry and style probes) and Table 8
  (embedding ablation) come from `scripts/03b_eval_embedding.py`
  (`results/embedding_summary.csv`, `results/embed_*_metrics.json`).
* Tables 6 and 7 (generation and style leakage) are the `main` (64-d) rows of
  `results/step5c_dimension_generation_ablation.csv`, i.e. Tables 9 and 10, from
  `scripts/07_exploration.py` + `scripts/09_step5c_ablation_summary.py`. They use the
  main embedding and the official judges (99.51% MNIST, 95.74% SVHN).
  Figures 7-8 (Step 5(a)/(b)) use the same setup.
* Tables 2-4 and Figures 2-4 (decoders) come from the `step3_source` run
  (`results/decoder_{mnist,svhn}_summary.json`), a re-run of the same embedding
  recipe and seed, scored with the local judges (98.05% MNIST, 80.02% SVHN on the
  full test set). Digit retention should be read relative to the judge's accuracy
  on real images.
* Figures 5-6 (generated images) come from `scripts/06_generate_eval.py`.
* `07_exploration.py` retrains decoders for main, dim8 and dim256; the last one
  (dim256) overwrites `checkpoints/decoder_*.pt`. The main decoders are kept in
  `checkpoints/step5c_dimension_ablation/main/`.
  
## Seeds and saved index files

All seeds are in `config.py`:

| Seed | Value | Used for |
|---|---|---|
| `SEED_SPLIT` | 0 | 10% validation split of each training set |
| `SEED_PAIRS` | 1 | MNIST–SVHN pairs |
| `SEED_PROMPTS` | 2 | prompt images |
| `SEED_EMBED` | 3 | encoder initialization and batch order |
| `SEED_PROBE` | 4 | linear probes, random pairs |
| `SEED_FIGS` | 5 | fixed evaluation / figure images |

Every index points into the original torchvision array (`pool` = torchvision train set for
our train/val splits, torchvision test set for our test split).

| File | Contents |
|---|---|
| `data/indices/splits.npz` | `{mnist,svhn}_{train,val,test}` |
| `data/indices/pairs.npz` | `{train,val,test}`: int32 `(P, 2)` = (MNIST index, SVHN index). Every image is paired with 20 distinct random same-digit images of the other domain within its split; union of both directions, duplicates kept (MMVAE protocol). |
| `data/indices/prompts.npz` | `{mnist,svhn}`: `(10 digits, 10)` training images |
| `data/indices/eval_images.npz` | fixed test images: `{d}_decoder_1000`, `{d}_gen_1000`, `{d}_per_digit` (swap-grid order), `{d}_figure_8`, `{d}_interp_pairs` (digits (0,1),(2,3),(4,5),(6,7),(8,9)), `{d}_style_ref_5`, `{d}_content_5` |
| `data/indices/style_scaler_{d}.npz` | training mean/std of the style statistics; reuse for generated images |

No figure uses hand-picked images: every figure takes its images from `eval_images.npz`.

## Using the frozen embedding (for decoders and priors)

`checkpoints/` and `embeddings/` are too large for git and are shared through Google Drive.

```python
import numpy as np, torch
from src.encoders import MNISTEncoder, SVHNEncoder

E = np.load("embeddings/embed_main.npz")
E["mnist_train"], E["mnist_train_y"], E["mnist_train_idx"]   # (N, 64) embeddings, labels, pool indices
E["svhn_test"]                                               # same for every domain / split

ck = torch.load("checkpoints/embed_main.pt")
f_m = MNISTEncoder(ck["dim"]); f_m.load_state_dict(ck["f_m"]); f_m.eval()
f_s = SVHNEncoder(ck["dim"]);  f_s.load_state_dict(ck["f_s"]); f_s.eval()
for p in [*f_m.parameters(), *f_s.parameters()]:
    p.requires_grad_(False)          # the contrastive encoders stay frozen
```

Images: `src.data.load_raw()` returns uint8 arrays; `src.data.to_float` converts them to [0, 1]
(no mean/std normalization). Style statistics: `src.style_stats.raw_style` and `StyleScaler`.

## Code layout

```
config.py                  seeds, paths, fixed recipe
src/data.py                loading, splits, pairs, prompts, index files
src/encoders.py            f_M (MLP), f_S (CNN), symmetric InfoNCE (learnable temperature)
src/style_stats.py         ink / slant / width; brightness / contrast / mean color
src/metrics_embedding.py   precision@10, prompt accuracy, digit and style probes
scripts/                   numbered in run order
data/indices/              saved index files (committed)
results/                   tables (csv / json)
figures/                   figures
```

## Step 3: decoders

`scripts/04_train_decoders.py` trains a deterministic D1 and a conditional VAE D2
for each domain, using precomputed embeddings from a frozen encoder. D1 decodes
only the embedding; D2 decodes the embedding concatenated with a 16-dimensional
latent z, whose Gaussian posterior is inferred from the image and embedding.
Both decode from 128x4x4 through three transposed convolutions to 32x32;
MNIST outputs are center-cropped. The posterior uses a separate trainable copy
of the domain encoder architecture. Reconstruction is pixel-summed BCE for MNIST
and squared error for SVHN; D2 adds the KL sum with weight 1. Both models use
Adam 1e-3, batch 128, at most 30 epochs and independently select validation
reconstruction with posterior mean and patience 4. The default seeds are 11, 12.

```bash
python scripts/03_train_embedding.py --tag step3_source
python scripts/04_train_decoders.py --embedding-tag step3_source
python scripts/04c_train_local_judges.py
python scripts/04b_eval_decoders.py --judge-mnist checkpoints/local_judge_mnist.torchscript.pt --judge-svhn checkpoints/local_judge_svhn.torchscript.pt
python scripts/04b_eval_decoders.py --model-seed 12 --judge-mnist checkpoints/local_judge_mnist.torchscript.pt --judge-svhn checkpoints/local_judge_svhn.torchscript.pt
python scripts/04d_summarize_decoders.py
```

The local judges are a fallback, not the team's official judges. Evaluation
reports their accuracy on real images so generated-image accuracy can be
interpreted in context; pass TorchScript classifiers returning ten logits to use
other judges. Without judges the remaining metrics and figures still run, and
digit accuracy is reported as unavailable. Reconstructions have four rows:
original, D1, D2 posterior mean, D2 zero latent. Swap grids put embedding source
digits in rows and posterior-mean latent source digits in columns. Style spread
is the mean within-image standard deviation of each standardized style statistic over
eight normal-prior samples for each of 1,000 fixed test images. Swap style
correlation is measured over the 100 grid cells against the latent-source
statistic. Checkpoints include a SHA-256 fingerprint of the embedding file, checked
before evaluation; moving files is fine, changing their contents requires retraining.
Prior-sample digit retention uses those same 1,000 images and eight z samples each;
swap retention uses the 100 cells in the fixed grid.
Latent probes use posterior means, select regularization on validation,
and report test scores. The summary reports sample standard deviations across seeds.
Checkpoints named `decoder_{domain}_seed{seed}.pt` contain `d1`, `d2`, and
`posterior` state dictionaries, plus the embedding tag and fingerprint; load D2
with `ImageDecoder(domain, ck['dim'], ck['z_dim'])` for Step 4. Earlier files
without a seed suffix are legacy experiments and do not follow the course recipe.
The provided results use a separately retrained `step3_source` embedding and local
judges. To use the team's main embedding instead, replace `step3_source` with
`main` and retrain both decoders, then rerun evaluation with the team's judges.
GPU kernels may not be bitwise deterministic even with fixed seeds.

## Step 4: cross-domain priors and generation

First complete Step 3 for both domains and both seeds, then run:

```bash
python scripts/05_train_priors.py --embedding-tag step3_source
python scripts/06_generate_eval.py --model-seed 11 --judge-mnist checkpoints/local_judge_mnist.torchscript.pt --judge-svhn checkpoints/local_judge_svhn.torchscript.pt
python scripts/06_generate_eval.py --model-seed 12 --judge-mnist checkpoints/local_judge_mnist.torchscript.pt --judge-svhn checkpoints/local_judge_svhn.torchscript.pt
python scripts/06b_summarize_generation.py
```

The P1/P2 networks have two 256-unit hidden layers. P1 uses normalized
output and cosine loss; P2 uses diagonal Gaussian NLL before sample
normalization. Both use Adam 1e-3, batch 256, up to 5,000 steps. Validation
is checked every 250 steps and patience is five checks. P0 is the identity;
the oracle uses independently sampled same-digit target-test embeddings.
Training uses saved pair indices and no judge or label-based loss.

Each direction uses its fixed 1,000 source images and four draws. Oracle and
real-target comparison indices are saved in `data/indices/generation_*.npz`.
Style spread is the mean within-source standard deviation of standardized
statistics; leakage reports absolute correlations for every source/target style
pair before and after subtracting its per-digit mean. Each output embedding is
compared to an independently sampled same-digit target embedding. Results are in
`results/generation_seed*.json`, `generation_summary.json`, and
`generation_coherence.csv`; figures have four samples per source in rows.
The two-seed summary combines corresponding prior and D2 seeds, so variation
reflects both. P2 validation NLL in the present runs is volatile. The local SVHN
judge is a provisional evaluator, and its real-test accuracy accompanies results.
The generation numbers reported in the paper (Table 6 and 7) are instead the `main` rows of
the Step 5(c) run, which uses the main embedding and the official judges.
The checkpoint, embedding, and judge weights are git-ignored and must be shared
separately for direct reproduction.

For rough context only, Shi et al., Table 2, report MMVAE cross-generation
coherence of 86.4% MNIST to SVHN and 69.1% SVHN to MNIST. Their models,
classifiers and protocol differ from ours, so these are not controlled comparisons:
https://proceedings.neurips.cc/paper_files/paper/2019/file/0ae775a8cb3b499ad1fca944e6f5c836-Paper.pdf

## Contrastive embedding: implementation notes

* Fixed recipe, not tuned: dim 64, symmetric InfoNCE, learnable temperature initialized at 0.07
  (stored as log inverse temperature, capped at 100 as in CLIP), Adam 1e-3, batch 256,
  30,000 optimizer steps in fp32 (every iteration is a successful optimizer step), then frozen.
* Batches are drawn from the training pair list, reshuffled each pass.
* Labels are used only to form pairs, for the probes and (ablation `allpos` only, as Step 5c asks)
  to mark all same-digit pairs in a batch as positives.
* InfoNCE does not approach zero: with only a class shared, about one in ten images in a batch
  has the query's digit, which sets a floor near log(25) ≈ 3.2.
