#!/usr/bin/env python3
"""Generate random candidate flag vectors for baseline training campaigns."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import common  # noqa: E402
import config  # noqa: E402
import flags as flag_utils  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--group', type=int, default=None)
    parser.add_argument('--models', nargs='*', default=None)
    parser.add_argument('--role', choices=('all', 'train', 'test'), default='all')
    parser.add_argument('--count', type=int, default=common.CANDIDATE_COUNT)
    parser.add_argument('--seed-base', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    root = config.resolve_data_root(args.data_root)
    flags_path = config.require_file(
        root / 'inputs' / 'tuning_flags.txt', 'Algorithm/tools/generate_flags.py', root
    )
    flags_values = config.load_flags(flags_path, flag_utils.FLAG_COUNT)
    models = config.select_models(root, args.group, args.models, args.role)
    candidates_dir = root / 'candidates'
    candidates_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        path = common.candidate_path(candidates_dir, model)
        if not args.force and path.is_file():
            try:
                if len(common.read_candidate_jsonl(path)) == args.count:
                    print(json.dumps({'model': model, 'status': 'exists', 'path': str(path)}), flush=True)
                    continue
            except Exception:
                pass
        rows, seed, attempts, _ = flag_utils.generate_vectors(
            model, flags_values, args.count, args.seed_base
        )
        if args.dry_run:
            print(json.dumps({
                'model': model, 'status': 'dry_run', 'count': len(rows),
                'attempts': attempts, 'seed': seed,
            }), flush=True)
            continue
        common.write_candidate_jsonl(path, rows)
        print(json.dumps({
            'model': model, 'status': 'written', 'count': len(rows),
            'attempts': attempts, 'seed': seed, 'path': str(path),
        }), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
