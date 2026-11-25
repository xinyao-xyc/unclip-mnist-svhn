"""Embedding metrics (Section 5.5): cross-domain precision@k, prompt-based accuracy,
linear probes of digit (logistic regression, accuracy) and of each style statistic
(ridge regression, R^2). Probes are fitted on training embeddings with the
regularization chosen on validation data, and reported on test data."""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score

import config as C


@torch.no_grad()
def precision_at_k(q_emb, q_y, g_emb, g_y, k=C.PRECISION_K, device="cpu", chunk=1024) -> float:
    """Fraction of the k nearest gallery images (cosine) that share the query's digit.
    Query and gallery are the FULL test sets of the two domains."""
    g = torch.as_tensor(g_emb, device=device)
    gy = torch.as_tensor(g_y, device=device)
    hits = 0.0
    for i in range(0, len(q_emb), chunk):
        q = torch.as_tensor(q_emb[i:i + chunk], device=device)
        top = (q @ g.t()).topk(k, dim=1).indices                 # (b,k)
        qy = torch.as_tensor(q_y[i:i + chunk], device=device)
        hits += (gy[top] == qy[:, None]).float().sum().item()
    return hits / (len(q_emb) * k)


def prototypes(prompt_emb: np.ndarray) -> np.ndarray:
    """prompt_emb: (10 digits, n_prompts, dim) of L2-normalized embeddings.
    Prototype = mean of one digit's prompt embeddings, normalized again."""
    p = torch.as_tensor(prompt_emb).mean(1)
    return F.normalize(p, dim=-1).numpy()


def prompt_accuracy(prompt_emb, tgt_emb, tgt_y) -> float:
    """Classify each image of the OTHER domain by its most similar prototype."""
    pred = (np.asarray(tgt_emb) @ prototypes(prompt_emb).T).argmax(1)
    return float((pred == np.asarray(tgt_y)).mean())


def digit_probe(tr_e, tr_y, va_e, va_y, te_e, te_y, seed=C.SEED_PROBE):
    """Logistic regression; C chosen on validation accuracy. Returns dict."""
    best = None
    for c in C.PROBE_C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(tr_e, tr_y)
        acc = clf.score(va_e, va_y)
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    val_acc, c, clf = best
    return {"C": c, "val_acc": val_acc, "test_acc": clf.score(te_e, te_y)}


def style_probes(tr_e, tr_s, va_e, va_s, te_e, te_s, names):
    """Ridge regression per (standardized) style statistic; alpha chosen on validation R^2."""
    rows = []
    for j, name in enumerate(names):
        best = None
        for a in C.PROBE_ALPHA_GRID:
            reg = Ridge(alpha=a).fit(tr_e, tr_s[:, j])
            r2 = r2_score(va_s[:, j], reg.predict(va_e))
            if best is None or r2 > best[0]:
                best = (r2, a, reg)
        val_r2, a, reg = best
        rows.append({"stat": name, "alpha": a, "val_r2": val_r2,
                     "test_r2": r2_score(te_s[:, j], reg.predict(te_e))})
    return rows
