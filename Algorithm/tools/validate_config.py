#!/usr/bin/env python3
"""Validate the generated configuration directory before running an algorithm."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import config  # noqa: E402

ALGORITHMS = ('RIO', 'CFSCA', 'CompuTuner', 'FlagTuner')


def fail(message):
    raise SystemExit(f'config validation failed: {message}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--algorithm', choices=ALGORITHMS + ('all',), default='all')
    args = parser.parse_args()

    root = config.resolve_data_root(args.data_root)
    if not root.is_dir():
        fail(f'data root not found: {root}')

    splits_path = root / 'train_test_splits.json'
    manifest_path = root / 'manifest.json'
    flags_path = root / 'inputs' / 'tuning_flags.txt'
    baselines_dir = root / 'baselines'
    for path in (splits_path, manifest_path, flags_path):
        if not path.is_file():
            fail(f'missing {path}')
    if not baselines_dir.is_dir():
        fail(f'missing {baselines_dir}')

    flags = config.load_flags(flags_path, 178)
    splits = json.loads(splits_path.read_text()).get('splits', [])
    if not splits:
        fail('train_test_splits.json has no splits')
    manifest = json.loads(manifest_path.read_text()).get('models', [])
    by_model = {row.get('model'): row for row in manifest}
    if not by_model:
        fail('manifest.json has no models')

    used_models = set()
    for index, split in enumerate(splits, 1):
        for key in ('name', 'seed', 'train', 'test'):
            if key not in split:
                fail(f'split {index} missing {key}')
        used_models.update(split['train'])
        used_models.update(split['test'])
    missing_entries = sorted(model for model in used_models if model not in by_model)
    if missing_entries:
        fail(f'manifest missing models: {missing_entries}')

    for model in sorted(used_models):
        entry = by_model[model]
        rtw = Path(entry.get('rtw_dir', ''))
        if not rtw.is_dir():
            fail(f'{model}: rtw_dir not found: {rtw}')
        for name in ('make.sh', 'run.sh'):
            if not (rtw / name).is_file():
                fail(f'{model}: missing {rtw / name}')
        mks = sorted(rtw.glob('*.mk'))
        if len(mks) != 1:
            fail(f'{model}: expected one .mk in {rtw}, found {len(mks)}')

    for split in splits:
        for model in split['test']:
            path = baselines_dir / f'{model}.json'
            if not path.is_file():
                fail(f'missing baseline: {path}')
            data = json.loads(path.read_text())
            if data.get('status') != 'ok' or data.get('aoet_median_ns') is None or data.get('moet_median_ns') is None:
                fail(f'bad baseline: {path}')

    flagtuner_checked = False
    flagtuner_path = root / 'flagtuner' / 'priors_by_split.json'
    if args.algorithm in ('FlagTuner', 'all') or flagtuner_path.is_file():
        if not flagtuner_path.is_file():
            fail(f'missing {flagtuner_path}')
        payload = json.loads(flagtuner_path.read_text())
        groups = payload.get('groups') or {}
        for index, split in enumerate(splits, 1):
            group = groups.get(str(index))
            if not isinstance(group, dict):
                fail(f'FlagTuner config missing group {index}')
            if group.get('split') != split['name']:
                fail(f'FlagTuner group {index}: split mismatch')
            if sorted(group.get('train_models', [])) != sorted(split['train']):
                fail(f'FlagTuner group {index}: train_models mismatch')
            if sorted(group.get('test_models', [])) != sorted(split['test']):
                fail(f'FlagTuner group {index}: test_models mismatch')
            prior_map = group.get('initial_priors') or {}
            for model in split['test']:
                prior = prior_map.get(model)
                if not isinstance(prior, dict) or len(prior.get('p0', [])) != 100:
                    fail(f'FlagTuner group {index}: invalid prior for {model}')
            if group.get('permin') is None or group.get('permax') is None:
                fail(f'FlagTuner group {index}: missing permin/permax')
            if float(group['permax']) <= float(group['permin']):
                fail(f'FlagTuner group {index}: permax must be > permin')
        flagtuner_checked = True

    print(json.dumps({
        'data_root': str(root),
        'splits': len(splits),
        'models': len(used_models),
        'flags': len(flags),
        'baselines_checked': sum(len(split['test']) for split in splits),
        'flagtuner_config_checked': flagtuner_checked,
        'ok': True,
    }, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
