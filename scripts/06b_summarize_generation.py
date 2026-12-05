"""Aggregate generation runs across model seeds."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import config as C


def aggregate(values):
    first = values[0]
    if any(v is None for v in values): return None
    if isinstance(first, dict): return {k: aggregate([v[k] for v in values]) for k in first}
    if isinstance(first, list):
        if all(isinstance(v, list) and len(v) == len(first) for v in values):
            return [aggregate([v[i] for v in values]) for i in range(len(first))]
        return values
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        a = np.asarray(values, dtype=float)
        return {'mean': float(a.mean()), 'std': float(a.std(ddof=1))}
    return first if all(v == first for v in values) else values


def main():
    p = argparse.ArgumentParser(); p.add_argument('--seeds', type=int, nargs='+', default=[11, 12])
    args = p.parse_args()
    if len(set(args.seeds)) < 2: p.error('at least two distinct seeds are required')
    data = [json.loads((C.RESULTS_DIR / f'generation_seed{s}.json').read_text()) for s in args.seeds]
    indexed = [{(r['source'], r['target'], r['method']): r for r in d['runs']} for d in data]
    if any(set(x) != set(indexed[0]) for x in indexed): raise ValueError('inconsistent runs')
    result = []
    for key in indexed[0]:
        runs = [r[key] for r in indexed]
        for field in ('model_seed', 'decoder_sha256'):
            for r in runs: r.pop(field)
        result.append(aggregate(runs))
    (C.RESULTS_DIR / 'generation_summary.json').write_text(json.dumps({'seeds': args.seeds, 'std_ddof': 1,
            'geometry': data[0]['geometry'], 'runs': result}, indent=2))
    with (C.RESULTS_DIR / 'generation_coherence.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['source', 'target', 'method', 'mean', 'sample_std', 'judge_real_test_accuracy'])
        for r in result:
            w.writerow([r['source'], r['target'], r['method'], r['coherence']['mean'],
                        r['coherence']['std'], r['judge_real_test_accuracy']['mean']])
    print('saved generation_summary.json and generation_coherence.csv')


if __name__ == '__main__': main()
