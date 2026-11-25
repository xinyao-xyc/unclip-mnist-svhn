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
| 2. Judges | `python scripts/02_train_judges.py` | *(Junming)* |
| 2. Embedding | `python scripts/03_train_embedding.py` | `checkpoints/embed_main.pt`, `embeddings/embed_main.npz`, `results/embed_main_trainlog.csv` |
| 2. Embedding eval | `python scripts/03b_eval_embedding.py` | `results/embedding_summary.csv`, `results/embedding_style_probes.csv`, `figures/embed_main_loss.png` |
| 5c. Embedding ablations | `bash scripts/run_step2_all.sh` | same tables with rows `main`, `allpos`, `dim8`, `dim256` |
| 3. Decoders | `python scripts/04_train_decoders.py` | *(Yiming)* |
| 4. Priors + generation | `python scripts/05_train_priors.py`, `06_generate_eval.py` | *(Junming)* |
| 5. Exploration | `python scripts/07_*.py` | *(team)* |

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

## Contrastive embedding: implementation notes

* Fixed recipe, not tuned: dim 64, symmetric InfoNCE, learnable temperature initialized at 0.07
  (stored as log inverse temperature, capped at 100 as in CLIP), Adam 1e-3, batch 256,
  30,000 optimizer steps in fp32 (every iteration is a successful optimizer step), then frozen.
* Batches are drawn from the training pair list, reshuffled each pass.
* Labels are used only to form pairs, for the probes and (ablation `allpos` only, as Step 5c asks)
  to mark all same-digit pairs in a batch as positives.
* InfoNCE does not approach zero: with only a class shared, about one in ten images in a batch
  has the query's digit, which sets a floor near log(25) ≈ 3.2.
