#!/usr/bin/env python3
"""Summarize historical candidate results into priors/<model>.json files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import common  # noqa: E402
import config  # noqa: E402


def build_prior(model, root, cv_threshold, flags_count):
    results_dir = root / 'results'
    candidates_dir = root / 'candidates'
    baselines_dir = root / 'baselines'
    baseline_path = baselines_dir / f'{model}.json'
    baseline = json.loads(baseline_path.read_text()) if baseline_path.is_file() else None
    baseline_median = baseline.get('aoet_median_ns') if baseline and baseline.get('status') == 'ok' else None
    records = common.read_jsonl_last(results_dir / model / 'candidates.jsonl')
    candidate_file = candidates_dir / f'{model}.jsonl'
    vectors = common.read_candidate_jsonl(candidate_file) if candidate_file.is_file() else []
    counts = [0] * flags_count
    kept = 0
    valid = 0
    best_speedup = None
    for index in sorted(records):
        row = records[index]
        if row.get('status') != 'ok':
            continue
        valid += 1
        speedup = row.get('speedup_vs_o2')
        if speedup is not None:
            best_speedup = speedup if best_speedup is None else max(best_speedup, float(speedup))
        if baseline_median is None or row.get('aoet_cv') is None:
            continue
        if float(row['aoet_cv']) > cv_threshold or row.get('aoet_median_ns') is None:
            continue
        if float(row['aoet_median_ns']) >= float(baseline_median):
            continue
        if not (0 <= index < len(vectors)):
            raise SystemExit(f'{model}: candidate index {index} missing from {candidate_file}')
        for flag_index, bit in enumerate(vectors[index]):
            counts[flag_index] += int(bit)
        kept += 1
    return {
        'model': model,
        'kept_count': kept,
        'valid_count': valid,
        'total_count': len(records),
        'best_speedup_vs_o2': best_speedup,
        'counts': counts,
        'probabilities': [
            (1.0 + counts[i]) / (2.0 + kept) if kept else 0.5
            for i in range(flags_count)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--group', type=int, default=None)
    parser.add_argument('--models', nargs='*', default=None)
    parser.add_argument('--role', choices=('all', 'train', 'test'), default='train')
    parser.add_argument('--cv-threshold', type=float, default=common.CV_THRESHOLD)
    args = parser.parse_args()

    root = config.resolve_data_root(args.data_root)
    flags_path = config.require_file(
        root / 'inputs' / 'tuning_flags.txt', 'Algorithm/tools/generate_flags.py', root
    )
    flags_count = len(config.load_flags(flags_path, 178))
    models = config.select_models(root, args.group, args.models, args.role)
    priors_dir = root / 'priors'
    priors_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        payload = build_prior(model, root, args.cv_threshold, flags_count)
        common.atomic_write_json(priors_dir / f'{model}.json', payload)
        print(json.dumps({'model': model, 'kept_count': payload['kept_count']}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
