#!/usr/bin/env python3
"""Measure O2 baselines and write <data-root>/baselines/<model>.json."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import common  # noqa: E402
import config  # noqa: E402

BASELINE_CV_THRESHOLD = 0.05
BASELINE_MAX_ATTEMPTS = 5


def measure_once(entry, runs, timeout_build, timeout_run, attempt, log_root, keep_logs):
    model = entry['model']
    rtw = Path(entry['rtw_dir'])
    logdir = log_root / model / 'baseline' / f'attempt_{attempt}'
    build = common.run_command(['bash', 'make.sh'], rtw, timeout_build)
    if keep_logs or build['returncode'] != 0:
        common.write_log(logdir / 'build.log', build['stdout'])
    record = {'attempt': attempt, 'status': 'build_failed', 'runs': []}
    if build['returncode'] != 0 or build['timed_out']:
        return record
    for index in range(1, runs + 1):
        result = common.run_command(['bash', 'run.sh'], rtw, timeout_run)
        timing = common.parse_timing(result['stdout'])
        if keep_logs or result['returncode'] != 0 or timing['AOET'] is None:
            common.write_log(logdir / f'run_{index:02d}.log', result['stdout'])
        record['runs'].append({
            'index': index,
            'returncode': result['returncode'],
            'timed_out': result['timed_out'],
            'aoet_ns': timing['AOET'],
            'moet_ns': timing['MOET'],
        })
    valid = all(
        run['returncode'] == 0 and not run['timed_out']
        and run['aoet_ns'] is not None and run['moet_ns'] is not None
        for run in record['runs']
    )
    aoets = [run['aoet_ns'] for run in record['runs']]
    moets = [run['moet_ns'] for run in record['runs']]
    record.update({
        'status': 'ok' if valid else 'invalid',
        'samples_aoet_ns': aoets,
        'samples_moet_ns': moets,
        'aoet_median_ns': common.timing_stats(aoets)['median'],
        'aoet_cv': common.timing_stats(aoets)['cv'],
        'moet_median_ns': common.timing_stats(moets)['median'],
        'moet_cv': common.timing_stats(moets)['cv'],
    })
    return record


def measure_program(entry, runs, timeout_build, timeout_run, log_root, keep_logs):
    rtw = Path(entry['rtw_dir'])
    mk, backup = common.ensure_mk_backup(rtw)
    attempts = []
    final = None
    try:
        common.restore_mk(mk, backup)
        for attempt in range(1, BASELINE_MAX_ATTEMPTS + 1):
            final = measure_once(entry, runs, timeout_build, timeout_run, attempt, log_root, keep_logs)
            attempts.append(final)
            if final['status'] != 'ok':
                break
            if (final['aoet_cv'] is not None and final['aoet_cv'] < BASELINE_CV_THRESHOLD
                    and final['moet_cv'] is not None and final['moet_cv'] < BASELINE_CV_THRESHOLD):
                break
    finally:
        common.restore_mk(mk, backup)
    logdir = log_root / entry['model'] / 'baseline'
    if final['status'] == 'ok' and not keep_logs:
        shutil.rmtree(logdir, ignore_errors=True)
    return {
        'model': entry['model'],
        'group': entry.get('group', 1),
        'rtw_dir': entry['rtw_dir'],
        'status': final['status'],
        'noisy': bool(final['status'] == 'ok' and (
            (final.get('aoet_cv') or 0) >= BASELINE_CV_THRESHOLD
            or (final.get('moet_cv') or 0) >= BASELINE_CV_THRESHOLD
        )),
        'core': common.CORE,
        'iterations': common.ITERATIONS,
        'runs_requested': runs,
        'attempts_total': len(attempts),
        'mk_sha256': common.file_sha256(mk),
        'run_sh_sha256': entry.get('run_sh_sha256'),
        'gcc_version': common.gcc_version(),
        'governor': common.governor_state(common.CORE),
        'timestamp': common.now_iso(),
        'aoet_median_ns': final.get('aoet_median_ns'),
        'aoet_cv': final.get('aoet_cv'),
        'samples_aoet_ns': final.get('samples_aoet_ns'),
        'samples_moet_ns': final.get('samples_moet_ns'),
        'moet_median_ns': final.get('moet_median_ns'),
        'moet_cv': final.get('moet_cv'),
    }


def select_entries(manifest, splits, group, models):
    by_model = {row['model']: row for row in manifest['models']}
    if models:
        names = list(models)
    else:
        names = []
        selected = [splits[group - 1]] if group else splits
        for split in selected:
            for name in split.get('test', []):
                if name not in names:
                    names.append(name)
    missing = [name for name in names if name not in by_model]
    if missing:
        raise SystemExit(f'unknown models: {missing}')
    return [by_model[name] for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--group', type=int, default=None)
    parser.add_argument('--models', nargs='*', default=None)
    parser.add_argument('--runs', type=int, default=common.BASELINE_RUNS)
    parser.add_argument('--timeout-build', type=int, default=600)
    parser.add_argument('--timeout-run', type=int, default=120)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--keep-logs', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    root = config.resolve_data_root(args.data_root)
    manifest_path = config.require_file(root / 'manifest.json', 'Algorithm/tools/build_manifest.py', root)
    splits_path = config.require_file(root / 'train_test_splits.json', 'Algorithm/tools/generate_splits.py', root)
    manifest = json.loads(manifest_path.read_text())
    splits = json.loads(splits_path.read_text()).get('splits', [])
    entries = select_entries(manifest, splits, args.group, args.models)
    baselines_dir = root / 'baselines'
    log_root = root / 'results'
    baselines_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        model = entry['model']
        path = baselines_dir / f'{model}.json'
        if not args.force and path.is_file():
            existing = json.loads(path.read_text())
            if existing.get('status') == 'ok':
                print(json.dumps({'model': model, 'status': 'exists'}), flush=True)
                continue
        if args.dry_run:
            print(json.dumps({'model': model, 'status': 'dry_run', 'rtw_dir': entry['rtw_dir']}), flush=True)
            continue
        try:
            result = measure_program(
                entry, args.runs, args.timeout_build, args.timeout_run,
                log_root, args.keep_logs,
            )
        except Exception as exc:
            result = {
                'model': model, 'group': entry.get('group', 1),
                'rtw_dir': entry['rtw_dir'], 'status': 'harness_error',
                'error': repr(exc), 'timestamp': common.now_iso(),
            }
        common.atomic_write_json(path, result)
        print(json.dumps({'model': model, 'status': result['status'], 'path': str(path)}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
