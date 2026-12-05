"""Summarize numeric Step 3 metrics across trained seeds (sample standard deviation)."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import config as C


def summarize(values):
    first = values[0]
    if isinstance(first, dict):
        return {k: summarize([v[k] for v in values]) for k in first}
    if isinstance(first, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in first):
        a = np.asarray(values, dtype=float)
        return {'mean': a.mean(axis=0).tolist(), 'std': a.std(axis=0, ddof=1).tolist()}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        a = np.asarray(values, dtype=float)
        return {'mean': float(a.mean()), 'std': float(a.std(ddof=1))}
    return first if all(v == first for v in values) else values


def main():
    p = argparse.ArgumentParser(); p.add_argument('--seeds', nargs='+', type=int, default=[11, 12])
    args = p.parse_args()
    if len(set(args.seeds)) < 2: p.error('provide at least two distinct seeds')
    for domain in ('mnist', 'svhn'):
        reports = [json.loads((C.RESULTS_DIR / f'decoder_{domain}_seed{s}_metrics.json').read_text()) for s in args.seeds]
        out = C.RESULTS_DIR / f'decoder_{domain}_summary.json'
        out.write_text(json.dumps({'seeds': args.seeds, 'std_ddof': 1, 'metrics': summarize(reports)}, indent=2))
        print('saved', out)


if __name__ == '__main__': main()
