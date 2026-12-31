#!/usr/bin/env python3
"""Run generated candidates to build historical results/priors for FlagTuner."""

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


def candidate_log_dir(results_dir, model, index):
    return results_dir / model / 'candidates' / f'candidate_{index:04d}'


def execute_once(entry, flags_string, timeout_build, timeout_run, runs, logdir, keep_logs):
    model = entry['model']
    rtw = Path(entry['rtw_dir'])
    mk, backup = common.ensure_mk_backup(rtw)
    record = {'attempt': 1, 'status': 'invalid', 'runs': []}
    try:
        common.restore_mk(mk, backup)
        common.patch_mk(mk, flags_string)
        build = common.run_command(['bash', 'make.sh'], rtw, timeout_build)
        if keep_logs or build['returncode'] != 0 or build['timed_out']:
            common.write_log(logdir / 'build_attempt_1.log', build['stdout'])
        if build['returncode'] != 0 or build['timed_out']:
            record['status'] = 'build_failed'
            return record
        for index in range(1, runs + 1):
            result = common.run_command(['bash', 'run.sh'], rtw, timeout_run)
            timing = common.parse_timing(result['stdout'])
            if keep_logs or result['returncode'] != 0 or timing['AOET'] is None:
                common.write_log(logdir / f'run_{index:02d}_attempt_1.log', result['stdout'])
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
    finally:
        common.restore_mk(mk, backup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--group', type=int, default=None)
    parser.add_argument('--models', nargs='*', default=None)
    parser.add_argument('--role', choices=('all', 'train', 'test'), default='all')
    parser.add_argument('--runs', type=int, default=common.CANDIDATE_RUNS)
    parser.add_argument('--cv-threshold', type=float, default=common.CV_THRESHOLD)
    parser.add_argument('--timeout-build', type=int, default=600)
    parser.add_argument('--timeout-run', type=int, default=120)
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--keep-logs', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    root = config.resolve_data_root(args.data_root)
    manifest_path = config.require_file(root / 'manifest.json', 'Algorithm/tools/build_manifest.py', root)
    flags_path = config.require_file(root / 'inputs' / 'tuning_flags.txt', 'Algorithm/tools/generate_flags.py', root)
    manifest = json.loads(manifest_path.read_text())
    by_model = {row['model']: row for row in manifest['models']}
    flags = config.load_flags(flags_path, 178)
    models = config.select_models(root, args.group, args.models, args.role)
    candidates_dir = root / 'candidates'
    results_dir = root / 'results'
    baselines_dir = root / 'baselines'

    for model in models:
        if model not in by_model:
            raise SystemExit(f'missing manifest entry for {model}')
        baseline_path = baselines_dir / f'{model}.json'
        if not baseline_path.is_file():
            raise SystemExit(f'missing baseline: {baseline_path}; run measure_baselines.py first')
        baseline = json.loads(baseline_path.read_text())
        if baseline.get('status') != 'ok':
            raise SystemExit(f'unusable baseline: {baseline_path}')
        candidate_file = candidates_dir / f'{model}.jsonl'
        if not candidate_file.is_file():
            raise SystemExit(f'missing candidates: {candidate_file}; run gen_candidates.py first')
        vectors = common.read_candidate_jsonl(candidate_file)
        out_path = results_dir / model / 'candidates.jsonl'
        done = {} if args.force else common.read_jsonl_last(out_path)
        if args.dry_run:
            print(json.dumps({'model': model, 'status': 'dry_run', 'candidates': len(vectors)}), flush=True)
            continue
        entry = by_model[model]
        processed = 0
        try:
            for index in range(args.start_index, len(vectors)):
                if args.limit is not None and processed >= args.limit:
                    break
                if not args.force and index in done:
                    continue
                vector = vectors[index]
                flags_string = common.flags_to_string(vector, flags)
                logdir = candidate_log_dir(results_dir, model, index)
                try:
                    final = execute_once(entry, flags_string, args.timeout_build,
                                         args.timeout_run, args.runs, logdir, args.keep_logs)
                except Exception as exc:
                    final = {'status': 'harness_error', 'error': repr(exc), 'runs': []}
                if final['status'] == 'ok' and not args.keep_logs:
                    shutil.rmtree(logdir, ignore_errors=True)
                median = final.get('aoet_median_ns')
                cv = final.get('aoet_cv')
                baseline_median = baseline.get('aoet_median_ns')
                speedup = (baseline_median / median) if baseline_median and median else None
                noisy = bool(final['status'] == 'ok' and cv is not None and cv > args.cv_threshold)
                kept = bool(
                    final['status'] == 'ok' and not noisy and median is not None
                    and baseline_median is not None and median < baseline_median
                )
                record = {
                    'candidate_index': index,
                    'vector_sha256': common.vector_sha256(vector),
                    'runs_requested': args.runs,
                    'status': final['status'],
                    'attempts_total': 1,
                    'aoet_median_ns': median,
                    'aoet_cv': cv,
                    'samples_aoet_ns': final.get('samples_aoet_ns'),
                    'moet_median_ns': final.get('moet_median_ns'),
                    'speedup_vs_o2': speedup,
                    'kept': kept,
                    'noisy': noisy,
                }
                if final.get('error'):
                    record['error'] = final['error']
                common.append_jsonl(out_path, record)
                processed += 1
                print(json.dumps({
                    'model': model, 'candidate_index': index, 'status': final['status'],
                }), flush=True)
        finally:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
