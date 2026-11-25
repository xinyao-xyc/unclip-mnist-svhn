#!/usr/bin/env bash
# Steps 1-2 end to end: indices, main embedding, embedding ablations (5c), evaluation tables.
set -e
cd "$(dirname "$0")/.."

python scripts/01_make_indices.py
python scripts/03_train_embedding.py --tag main                        # fixed recipe, used by everyone
python scripts/03_train_embedding.py --tag allpos --positives class    # 5c: all same-digit pairs are positives
python scripts/03_train_embedding.py --tag dim8   --dim 8              # 5c: embedding dimension
python scripts/03_train_embedding.py --tag dim256 --dim 256
python scripts/03b_eval_embedding.py --tags main allpos dim8 dim256
