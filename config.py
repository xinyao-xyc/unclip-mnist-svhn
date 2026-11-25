"""Global configuration: seeds, paths and the fixed contrastive recipe (Section 5.3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"                 # torchvision downloads go here (git-ignored)
INDEX_DIR = DATA_DIR / "indices"         # saved index files (committed)
CKPT_DIR = ROOT / "checkpoints"          # model weights (git-ignored, share via Drive)
EMB_DIR = ROOT / "embeddings"            # exported embeddings (git-ignored, share via Drive)
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# ---- seeds ---------------------------------------------------------------
SEED_SPLIT = 0        # train/val split
SEED_PAIRS = 1        # MNIST-SVHN pair sampling
SEED_PROMPTS = 2      # prompt images
SEED_EMBED = 3        # contrastive encoder init + batch order
SEED_PROBE = 4        # linear probes
SEED_FIGS = 5         # fixed, pre-selected evaluation / figure images

# ---- data ----------------------------------------------------------------
VAL_FRACTION = 0.10
PAIRS_PER_IMAGE = 20
PROMPTS_PER_DIGIT = 10

# ---- contrastive embedding (fixed recipe, not tuned) ----------------------
EMB_DIM = 64
TEMP_INIT = 0.07
LR = 1e-3
BATCH_SIZE = 256
TRAIN_STEPS = 30_000
LOG_EVERY = 100
VAL_EVERY = 1_000

# ---- evaluation ------------------------------------------------------------
PRECISION_K = 10
PROBE_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]          # logistic regression
PROBE_ALPHA_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]  # ridge regression

for d in (INDEX_DIR, CKPT_DIR, EMB_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
