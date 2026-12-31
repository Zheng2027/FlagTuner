#!/usr/bin/env python3
"""Generate deterministic train/test split groups for the algorithms."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import common  # noqa: E402
import config  # noqa: E402


def load_models(args):
    if args.models:
        return list(args.models)
    if args.models_file:
        return common.read_model_names_file(args.models_file)
    if args.manifest:
        data = json.loads(Path(args.manifest).read_text())
        return [row['model'] for row in data.get('models', [])]
    raise SystemExit('provide --models, --models-file, or --manifest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--output', default=None,
                        help='output file (default: <data-root>/train_test_splits.json)')
    parser.add_argument('--models', nargs='*', default=None)
    parser.add_argument('--models-file', default=None)
    parser.add_argument('--manifest', default=None,
                        help='derive model names from an existing manifest.json')
    parser.add_argument('--groups', type=int, default=3)
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--test-count', type=int, default=None)
    parser.add_argument('--seed-base', type=int, default=20261028)
    parser.add_argument('--seed-step', type=int, default=1)
    args = parser.parse_args()

    if args.groups < 1:
        raise SystemExit('--groups must be >= 1')
    if not (0.0 < args.train_ratio < 1.0):
        raise SystemExit('--train-ratio must be between 0 and 1')

    data_root = config.resolve_data_root(args.data_root)
    output = Path(args.output) if args.output else data_root / 'train_test_splits.json'
    models = load_models(args)
    if len(models) != len(set(models)):
        raise SystemExit('duplicate model names')
    if len(models) < 2:
        raise SystemExit('need at least two models')
    ordered = sorted(models)
    test_count = args.test_count
    if test_count is None:
        test_count = max(1, int(round(len(ordered) * (1.0 - args.train_ratio))))
    if test_count <= 0 or test_count >= len(ordered):
        raise SystemExit(f'invalid test count {test_count} for {len(ordered)} models')

    splits = []
    for index in range(args.groups):
        seed = args.seed_base + index * args.seed_step
        rng = random.Random(seed)
        shuffled = list(ordered)
        rng.shuffle(shuffled)
        test = sorted(shuffled[:test_count])
        train = sorted(shuffled[test_count:])
        splits.append({
            'name': f'split_{index + 1}',
            'seed': seed,
            'train': train,
            'test': test,
        })

    payload = {
        'source': 'Algorithm/tools/generate_splits.py',
        'ratio': args.train_ratio,
        'train_total': len(ordered) - test_count,
        'test_total': test_count,
        'model_count': len(ordered),
        'splits': splits,
    }
    common.atomic_write_json(output, payload)
    print(json.dumps({
        'output': str(output),
        'splits': len(splits),
        'train': len(splits[0]['train']),
        'test': len(splits[0]['test']),
    }, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
