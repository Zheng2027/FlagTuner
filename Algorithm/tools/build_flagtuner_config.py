#!/usr/bin/env python3
"""Build <data-root>/flagtuner/priors_by_split.json for FlagTuner.

The tool supports two ways to obtain the per-split initial flag probabilities:

1. Convert an existing prior workbook and clustering HTML:
   --priors-xlsx PATH --clustering-html PATH
2. Compute them directly from historical training results:
   --candidates-dir DIR --results-dir DIR --baselines-dir DIR --clusters-json PATH

Historical speedup statistics (permin/permax) are always computed from the
training candidates if available; they can also be supplied with
--permin/--permax.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import common  # noqa: E402
import config  # noqa: E402

FLAG_COUNT = 178
FIXED_FLAG_COUNT = 78
EXPLORED_FLAG_COUNT = FLAG_COUNT - FIXED_FLAG_COUNT
CV_THRESHOLD = 0.10
KEPT_CV_THRESHOLD = 0.10


def parse_clustering_html(path):
    text = Path(path).read_text(encoding='utf-8')
    match = re.search(r'const DATA = (\{.*?\});\nconst W=', text, re.S)
    if not match:
        raise SystemExit(f'cannot parse embedded DATA in {path}')
    data = json.loads(match.group(1))
    result = {}
    for split in data.get('splits', []):
        result[split['name']] = {
            'train': {
                point['name']: int(point['cluster'])
                for point in split.get('points', [])
                if point.get('role') == 'train'
            },
            'test': {
                point['name']: int(point['cluster'])
                for point in split.get('points', [])
                if point.get('role') == 'test'
            },
        }
    return result


def parse_clusters_json(path):
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict) and isinstance(payload.get('splits'), dict):
        payload = payload['splits']
    if isinstance(payload, dict) and isinstance(payload.get('splits'), list):
        result = {}
        for split in payload['splits']:
            result[split['name']] = {
                'train': {
                    point['name']: int(point['cluster'])
                    for point in split.get('points', [])
                    if point.get('role') == 'train'
                },
                'test': {
                    point['name']: int(point['cluster'])
                    for point in split.get('points', [])
                    if point.get('role', 'test') == 'test'
                },
            }
        return result
    if not isinstance(payload, dict):
        raise SystemExit(f'{path}: expected a JSON object mapping split names to model clusters')
    result = {}
    for split_name, models in payload.items():
        if not isinstance(models, dict):
            raise SystemExit(f'{path}: split {split_name} must map model names to cluster ids')
        if 'train' in models or 'test' in models:
            result[split_name] = {
                'train': {str(k): int(v) for k, v in (models.get('train') or {}).items()},
                'test': {str(k): int(v) for k, v in (models.get('test') or {}).items()},
            }
        else:
            result[split_name] = {
                'train': {},
                'test': {str(model): int(cluster) for model, cluster in models.items()},
            }
    return result


def load_prior_xlsx(path, flags):
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise SystemExit('openpyxl is required for --priors-xlsx') from exc
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'missing prior xlsx: {path}')
    wb = load_workbook(path, data_only=True)
    if 'flag_priors' not in wb.sheetnames:
        raise SystemExit(f'{path}: missing sheet flag_priors')
    rows = list(wb['flag_priors'].iter_rows(values_only=True))
    if not rows:
        raise SystemExit(f'{path}: empty flag_priors sheet')
    header = [str(value) if value is not None else '' for value in rows[0]]
    if header[0] != '编译选项':
        raise SystemExit(f'{path}: unexpected first column {header[0]!r}')
    flag_column = [row[0] for row in rows[1:]]
    if flag_column != flags:
        raise SystemExit(f'{path}: flag order does not match tuning_flags.txt')
    data = {}
    for column, name in enumerate(header[1:], start=1):
        values = []
        for row in rows[1:]:
            value = row[column]
            if value is None:
                raise SystemExit(f'{path}: empty value in column {name}')
            values.append(float(value))
        if len(values) != FLAG_COUNT:
            raise SystemExit(f'{path}: column {name} has {len(values)} values')
        data[name] = values
    return data


def compute_priors_from_results(split_name, train_models, test_models, train_clusters, test_clusters,
                                flags, candidates_dir, results_dir, baselines_dir, eps):
    by_cluster = {0: [0] * FLAG_COUNT, 1: [0] * FLAG_COUNT, 2: [0] * FLAG_COUNT}
    cluster_kept = {0: 0, 1: 0, 2: 0}
    global_counts = [0] * FLAG_COUNT
    global_kept = 0
    for model in train_models:
        cluster = int(train_clusters.get(model, 0))
        if cluster not in by_cluster:
            by_cluster[cluster] = [0] * FLAG_COUNT
            cluster_kept[cluster] = 0
        baseline_path = baselines_dir / f'{model}.json'
        baseline = json.loads(baseline_path.read_text()) if baseline_path.is_file() else None
        baseline_median = None
        if baseline and baseline.get('status') == 'ok':
            baseline_median = baseline.get('aoet_median_ns')
        records = common.read_jsonl_last(results_dir / model / 'candidates.jsonl')
        candidate_file = candidates_dir / f'{model}.jsonl'
        vectors = common.read_candidate_jsonl(candidate_file) if candidate_file.is_file() else []
        for index in sorted(records):
            row = records[index]
            if row.get('status') != 'ok' or row.get('aoet_median_ns') is None:
                continue
            if baseline_median is None:
                continue
            if row.get('aoet_cv') is None or float(row['aoet_cv']) > CV_THRESHOLD:
                continue
            if float(row['aoet_median_ns']) >= float(baseline_median):
                continue
            if not (0 <= index < len(vectors)):
                raise SystemExit(f'{model}: candidate index {index} not found in {candidate_file}')
            vector = vectors[index]
            for flag_index, bit in enumerate(vector):
                global_counts[flag_index] += int(bit)
                by_cluster[cluster][flag_index] += int(bit)
            global_kept += 1
            cluster_kept[cluster] += 1

    def probability(count, kept):
        return (1.0 + count) / (2.0 + kept) if kept else 0.5

    columns = {
        f'{split_name}_全局': [probability(global_counts[i], global_kept) for i in range(FLAG_COUNT)],
    }
    for cluster in sorted(by_cluster):
        columns[f'{split_name}_Cluster {cluster}'] = [
            probability(by_cluster[cluster][i], cluster_kept[cluster])
            for i in range(FLAG_COUNT)
        ]
    result = {}
    for model in test_models:
        cluster = int(test_clusters[model])
        column = f'{split_name}_Cluster {cluster}'
        if column not in columns:
            column = f'{split_name}_全局'
        full = columns[column]
        p0 = []
        for value in full[FIXED_FLAG_COUNT:]:
            p0.append(min(max(float(value), eps), 1.0 - eps))
        result[model] = {
            'cluster': cluster,
            'prior_column': column,
            'p0': p0,
        }
    return result


def build_priors_from_columns(split_name, test_models, test_clusters, prior_data, eps):
    result = {}
    for model in test_models:
        cluster = int(test_clusters.get(model, 0))
        column = f'{split_name}_Cluster {cluster}'
        if column not in prior_data:
            column = f'{split_name}_全局'
        if column not in prior_data:
            raise SystemExit(f'prior workbook missing {column} and global fallback')
        full = prior_data[column]
        p0 = []
        for value in full[FIXED_FLAG_COUNT:]:
            p0.append(min(max(float(value), eps), 1.0 - eps))
        if len(p0) != EXPLORED_FLAG_COUNT:
            raise SystemExit(f'prior column {column} has bad length {len(full)}')
        result[model] = {
            'cluster': cluster,
            'prior_column': column,
            'p0': p0,
        }
    return result


def load_speedup_range(train_models, results_dir, baselines_dir, override_min=None, override_max=None):
    if override_min is not None and override_max is not None:
        if override_max <= override_min:
            raise SystemExit('--permax must be greater than --permin')
        return float(override_min), float(override_max), 'cli', 0, 0
    kept_values = []
    valid_values = []
    for model in train_models:
        baseline_path = baselines_dir / f'{model}.json'
        baseline = json.loads(baseline_path.read_text()) if baseline_path.is_file() else None
        baseline_median = baseline.get('aoet_median_ns') if baseline and baseline.get('status') == 'ok' else None
        records = common.read_jsonl_last(results_dir / model / 'candidates.jsonl')
        for index in sorted(records):
            record = records[index]
            if record.get('status') != 'ok':
                continue
            value = record.get('speedup_vs_o2')
            if value is None:
                continue
            value = float(value)
            valid_values.append(value)
            aoet_cv = record.get('aoet_cv')
            aoet_median = record.get('aoet_median_ns')
            if (
                baseline_median is not None
                and aoet_cv is not None
                and aoet_median is not None
                and float(aoet_cv) <= KEPT_CV_THRESHOLD
                and float(aoet_median) < float(baseline_median)
            ):
                kept_values.append(value)
    if kept_values:
        source = 'kept'
        values = kept_values
    elif valid_values:
        source = 'valid'
        values = valid_values
    else:
        raise SystemExit(
            'no historical valid speedups found in results; run the training candidate '
            'pipeline first or pass --permin and --permax'
        )
    return min(values), max(values), source, len(kept_values), len(valid_values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--output', default=None,
                        help='output file (default: <data-root>/flagtuner/priors_by_split.json)')
    parser.add_argument('--splits-file', default=None)
    parser.add_argument('--flags-file', default=None)
    parser.add_argument('--priors-xlsx', default=None)
    parser.add_argument('--clustering-html', default=None)
    parser.add_argument('--clusters-json', default=None)
    parser.add_argument('--candidates-dir', default=None)
    parser.add_argument('--results-dir', default=None)
    parser.add_argument('--baselines-dir', default=None)
    parser.add_argument('--eps', type=float, default=0.05)
    parser.add_argument('--permin', type=float, default=None)
    parser.add_argument('--permax', type=float, default=None)
    args = parser.parse_args()

    if not (0.0 < args.eps < 0.5):
        raise SystemExit('--eps must satisfy 0 < eps < 0.5')
    root = config.resolve_data_root(args.data_root)
    output = Path(args.output) if args.output else root / 'flagtuner' / 'priors_by_split.json'
    splits_file = Path(args.splits_file) if args.splits_file else root / 'train_test_splits.json'
    flags_file = Path(args.flags_file) if args.flags_file else root / 'inputs' / 'tuning_flags.txt'
    flags = config.load_flags(flags_file, FLAG_COUNT)
    splits_path = config.require_file(splits_file, 'Algorithm/tools/generate_splits.py', root)
    splits = json.loads(splits_path.read_text()).get('splits', [])
    if not splits:
        raise SystemExit(f'{splits_path}: no splits found')

    if args.clustering_html:
        test_clusters_by_split = parse_clustering_html(args.clustering_html)
    elif args.clusters_json:
        test_clusters_by_split = parse_clusters_json(args.clusters_json)
    else:
        raise SystemExit('provide --clustering-html or --clusters-json')

    prior_data = None
    if args.priors_xlsx:
        prior_data = load_prior_xlsx(args.priors_xlsx, flags)
    candidates_dir = Path(args.candidates_dir) if args.candidates_dir else root / 'candidates'
    results_dir = Path(args.results_dir) if args.results_dir else root / 'results'
    baselines_dir = Path(args.baselines_dir) if args.baselines_dir else root / 'baselines'
    if prior_data is None and not results_dir.is_dir():
        raise SystemExit(
            'provide --priors-xlsx or ensure results/baselines/candidates exist to compute priors'
        )

    groups = {}
    for group, split in enumerate(splits, 1):
        split_name = split['name']
        split_train = list(split['train'])
        all_test_models = list(split['test'])
        cluster_info = test_clusters_by_split.get(split_name)
        if cluster_info is None:
            raise SystemExit(f'missing clustering labels for {split_name}')
        test_clusters = cluster_info.get('test', {})
        train_clusters = cluster_info.get('train', {})
        missing = [model for model in all_test_models if model not in test_clusters]
        if missing:
            raise SystemExit(f'{split_name}: missing test cluster labels for {missing}')
        if prior_data is not None:
            priors = build_priors_from_columns(
                split_name, all_test_models, test_clusters, prior_data, args.eps
            )
        else:
            missing_train = [model for model in split_train if model not in train_clusters]
            if missing_train:
                raise SystemExit(f'{split_name}: missing train cluster labels for {missing_train}')
            priors = compute_priors_from_results(
                split_name, split_train, all_test_models, train_clusters, test_clusters,
                flags, candidates_dir, results_dir, baselines_dir, args.eps,
            )
        permin, permax, speedup_source, kept_count, valid_count = load_speedup_range(
            split_train, results_dir, baselines_dir, args.permin, args.permax
        )
        groups[str(group)] = {
            'split': split_name,
            'seed': split.get('seed'),
            'train_models': split_train,
            'test_models': all_test_models,
            'test_clusters': {model: int(test_clusters[model]) for model in all_test_models},
            'initial_priors': priors,
            'permin': permin,
            'permax': permax,
            'speedup_source': speedup_source,
            'kept_speedup_count': kept_count,
            'valid_speedup_count': valid_count,
        }

    payload = {
        'version': 1,
        'method': 'FlagTuner',
        'eps': args.eps,
        'generated_at': common.now_iso(),
        'splits_file': str(splits_path),
        'flags_file': str(flags_file),
        'groups': groups,
    }
    common.atomic_write_json(output, payload)
    print(json.dumps({
        'output': str(output),
        'groups': len(groups),
        'test_models': sum(len(g['test_models']) for g in groups.values()),
    }, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
