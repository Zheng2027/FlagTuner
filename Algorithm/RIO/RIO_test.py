#!/usr/bin/env python3
"""RIO-style random compiler-flag tuning test for one test split group.

The algorithm is the original Random Iterative Optimization loop: sample a
uniform random 178-bit flag vector, build once, run five times, update the best
AOET speedup, and repeat until the per-model budget is exhausted.  The harness
(per-model logs, checkpoints, resume, fixed summary file) follows the CFSCA test
implementation.
"""
import argparse
import json
import random
import shutil
import signal
import statistics
import sys
import time
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
ALGORITHM_ROOT = TEST_DIR.parent
sys.path.insert(0, str(ALGORITHM_ROOT))

import common
import config


import harness

FLAG_COUNT = 178
RESULT_VERSION = 1
RUNS = 5
DEFAULT_BUDGET = 5000.0
DEFAULT_CHECKPOINTS = [1250.0, 2500.0, 5000.0]
DEFAULT_BUILD_TIMEOUT = 300
DEFAULT_RUN_TIMEOUT = 5


def round_half_up(value, ndigits):
    factor = 10 ** ndigits
    scaled = float(value) * factor
    if scaled >= 0:
        return int(scaled + 0.5) / factor
    return int(scaled - 0.5) / factor


def round3(value):
    return None if value is None else round_half_up(value, 3)


def round_int(value):
    return None if value is None else int(round_half_up(value, 0))


def cv(values):
    if len(values) < 2:
        return float('inf')
    mean = statistics.fmean(values)
    if mean <= 0:
        return float('inf')
    return statistics.stdev(values) / mean


def now_iso():
    return common.now_iso()


def load_json(path):
    return harness.load_json(path)


def bit_string(vector):
    return ''.join('1' if int(bit) else '0' for bit in vector)


def hash_vector(vector):
    return common.vector_sha256(vector)


def load_flags(path):
    return config.load_flags(path, FLAG_COUNT)


def dumps_selective(obj, level=0, key=None):
    if isinstance(obj, dict):
        if not obj:
            return '{}'
        lines = []
        for child_key, child_value in obj.items():
            lines.append(
                '  ' * (level + 1)
                + json.dumps(child_key, ensure_ascii=False)
                + ': '
                + dumps_selective(child_value, level + 1, child_key)
            )
        return '{\n' + ',\n'.join(lines) + '\n' + '  ' * level + '}'
    if isinstance(obj, list):
        if key == 'all_candidates':
            if not obj:
                return '[]'
            lines = [
                '  ' * (level + 1)
                + json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                for item in obj
            ]
            return '[\n' + ',\n'.join(lines) + '\n' + '  ' * level + ']'
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def snapshot(state, elapsed):
    candidates = state.get('all_candidates', [])
    return {
        'elapsed_seconds': round_int(elapsed),
        'phase': state.get('phase'),
        'candidate_count': len(candidates),
        'valid_count': sum(1 for item in candidates if item.get('valid')),
        'failures': int(state.get('failures', 0)),
        'duplicate_skips': int(state.get('duplicate_skips', 0)),
        'best': dict(state['best']) if state.get('best') is not None else None,
    }


def model_payload(result, model):
    return {
        'version': result['version'],
        'group': result['group'],
        'split': result['split'],
        'split_seed': result['split_seed'],
        'model': model,
        'budget_per_model_seconds': result['budget_per_model_seconds'],
        'checkpoints_seconds': result['checkpoints_seconds'],
        'params': result['params'],
        'state': result['models'][model],
    }


def save_model_file(path, result, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_write_text(path, dumps_selective(model_payload(result, model)))


def summary_payload(result):
    models = {}
    for model in result.get('test_models', []):
        state = result['models'].get(model, {})
        checkpoints = state.get('checkpoints', {})
        models[model] = {
            key: checkpoints[key]
            for key in ('1250', '2500', '5000')
            if key in checkpoints
        }
    return {
        'version': result['version'],
        'group': result['group'],
        'split': result['split'],
        'checkpoints_seconds': result['checkpoints_seconds'],
        'models': models,
    }


def save_summary(path, result):
    common.atomic_write_text(path, dumps_selective(summary_payload(result)))


def save_outputs(log_dir, summary_path, result, current_model=None, current_elapsed=None, interrupted=False):
    if interrupted and current_model is not None and current_elapsed is not None:
        state = result['models'][current_model]
        state['status'] = 'running'
        state['elapsed_seconds'] = round_int(current_elapsed)
        state['checkpoints']['interrupted'] = snapshot(state, current_elapsed)
    if current_model is not None:
        save_model_file(log_dir / f'{current_model}.json', result, current_model)
    save_summary(summary_path, result)


def evaluate_vector(model, flags, vector, baseline_aoet, baseline_moet, rtw, mk, base_mk, build_timeout, run_timeout):
    mk.write_bytes(base_mk)
    try:
        common.patch_mk(mk, common.flags_to_string(vector, flags))
        build = harness.run_child(['bash', 'make.sh'], rtw, build_timeout)
        if build['returncode'] != 0 or build['timed_out']:
            return {'valid': False, 'reason': 'build_failed'}
        moets = []
        aoets = []
        for _ in range(RUNS):
            run = harness.run_child(['bash', 'run.sh'], rtw, run_timeout, model=model, cleanup=True)
            if run['returncode'] != 0 or run['timed_out']:
                return {'valid': False, 'reason': 'run_failed'}
            timing = common.parse_timing(run['stdout'])
            if timing.get('MOET') is None or timing.get('AOET') is None:
                return {'valid': False, 'reason': 'missing_timing'}
            moets.append(float(timing['MOET']))
            aoets.append(float(timing['AOET']))
    finally:
        mk.write_bytes(base_mk)

    min_moet = min(moets)
    min_aoet = min(aoets)
    if min_moet <= 0 or min_aoet <= 0:
        return {
            'valid': False,
            'reason': 'bad_timing',
            'min_moet': min_moet,
            'min_aoet': min_aoet,
            'cv_moet': cv(moets),
            'cv_aoet': cv(aoets),
        }
    return {
        'valid': True,
        'reason': 'ok',
        'min_moet': min_moet,
        'min_aoet': min_aoet,
        'cv_moet': cv(moets),
        'cv_aoet': cv(aoets),
        'moet_speedup': baseline_moet / min_moet,
        'aoet_speedup': baseline_aoet / min_aoet,
    }


class Runner:
    def __init__(self, result, log_dir, summary_path, state, model, entry, flags, baseline_aoet, baseline_moet_raw, baseline_moet, args, seed):
        self.result = result
        self.log_dir = log_dir
        self.summary_path = summary_path
        self.state = state
        self.model = model
        self.entry = entry
        self.flags = flags
        self.baseline_aoet = baseline_aoet
        self.baseline_moet_raw = baseline_moet_raw
        self.baseline_moet = baseline_moet
        self.args = args
        self.seed = seed
        self.base_elapsed = float(state.get('elapsed_seconds', 0.0))
        self.start = time.monotonic()
        self.rtw = Path(entry['rtw_dir'])
        self.mk = common.find_mk(self.rtw)
        orig = self.mk.with_name(self.mk.name + '.orig')
        self.base_mk = orig.read_bytes() if orig.exists() else self.mk.read_bytes()
        self.seen = set()
        for item in state.get('all_candidates', []):
            vector = [int(bit) for bit in item.get('vector', '')]
            if len(vector) == FLAG_COUNT:
                self.seen.add(hash_vector(vector))

    def elapsed(self):
        return self.base_elapsed + (time.monotonic() - self.start)

    def refresh(self):
        self.state['elapsed_seconds'] = round_int(self.elapsed())

    def save_model(self):
        save_model_file(self.log_dir / f'{self.model}.json', self.result, self.model)

    def save_all(self):
        save_outputs(self.log_dir, self.summary_path, self.result, current_model=self.model)

    def mark_complete(self):
        if self.state.get('status') == 'completed':
            return
        self.state['status'] = 'completed'
        self.state['elapsed_seconds'] = round_int(self.args.budget)
        if '5000' not in self.state['checkpoints']:
            self.state['checkpoints']['5000'] = snapshot(self.state, self.args.budget)
        self.save_all()

    def budget_hit(self):
        self.refresh()
        if self.elapsed() >= self.args.budget:
            self.mark_complete()
            return True
        return False

    def checkpoints(self):
        self.refresh()
        elapsed = self.elapsed()
        saved = False
        for checkpoint in DEFAULT_CHECKPOINTS:
            key = str(int(checkpoint))
            if elapsed >= checkpoint and key not in self.state['checkpoints']:
                self.state['checkpoints'][key] = snapshot(self.state, elapsed)
                saved = True
        if saved:
            self.save_all()
        if elapsed >= self.args.budget:
            self.mark_complete()

    def finite(self, value):
        if value is None:
            return None
        value = float(value)
        if value != value or value in (float('inf'), float('-inf')):
            return None
        return value

    def record_candidate(self, vector, result):
        self.state.setdefault('all_candidates', []).append({
            'vector': bit_string(vector),
            'phase': 's',
            'valid': bool(result.get('valid')),
            'reason': result.get('reason'),
            'moet_speedup': round3(self.finite(result.get('moet_speedup'))),
            'aoet_speedup': round3(self.finite(result.get('aoet_speedup'))),
            'moet': round_int(self.finite(result.get('min_moet'))),
            'aoet': round_int(self.finite(result.get('min_aoet'))),
            'moet_cv': round3(self.finite(result.get('cv_moet'))),
            'aoet_cv': round3(self.finite(result.get('cv_aoet'))),
        })

    def update_best(self, vector, result):
        if not result.get('valid'):
            return
        speedup = result.get('aoet_speedup')
        moet_speedup = result.get('moet_speedup')
        if speedup is None or moet_speedup is None:
            return
        best = self.state.get('best')
        if best is None or float(speedup) > best['speedup']:
            self.state['best'] = {
                'speedup': round3(speedup),
                'moet_speedup': round3(moet_speedup),
                'vector': bit_string(vector),
                'candidate_aoet_ns': round_int(result['min_aoet']),
                'candidate_moet_ns': round_int(result['min_moet']),
                'baseline_aoet_ns': round_int(self.baseline_aoet),
                'baseline_moet_ns_raw': round_int(self.baseline_moet_raw),
                'baseline_moet_ns': round_int(self.baseline_moet),
                'evaluated_at_elapsed': round_int(self.elapsed()),
            }

    def evaluate(self, vector):
        if self.budget_hit():
            return None
        result = evaluate_vector(
            self.model, self.flags, vector, self.baseline_aoet, self.baseline_moet,
            self.rtw, self.mk, self.base_mk, self.args.build_timeout, self.args.run_timeout
        )
        self.record_candidate(vector, result)
        self.refresh()
        if result.get('valid'):
            self.update_best(vector, result)
        else:
            self.state['failures'] += 1
        self.save_model()
        self.checkpoints()
        return result

    def random_vector(self):
        rng = random.Random(f'{self.seed}:{self.model}:RIO:{self.state["search_iteration"]}')
        value = rng.getrandbits(FLAG_COUNT)
        # Match the reference RIO generate_random_conf() ordering: most
        # significant bit maps to the first compiler flag.
        bits = format(value, f'0{FLAG_COUNT}b')
        return [int(bit) for bit in bits]

    def run(self):
        while self.state.get('status') != 'completed':
            if self.budget_hit():
                return
            vector = self.random_vector()
            self.state['search_iteration'] += 1
            digest = hash_vector(vector)
            if digest in self.seen:
                self.state['duplicate_skips'] += 1
                self.save_model()
                self.checkpoints()
                continue
            self.seen.add(digest)
            self.evaluate(vector)
            if self.budget_hit():
                return


def new_model_state(model, baseline_aoet, baseline_moet_raw, baseline_moet):
    return {
        'status': 'pending',
        'phase': 'search',
        'elapsed_seconds': 0.0,
        'baseline_aoet_ns': round_int(baseline_aoet),
        'baseline_moet_ns_raw': round_int(baseline_moet_raw),
        'baseline_moet_ns': round_int(baseline_moet),
        'search_iteration': 0,
        'all_candidates': [],
        'failures': 0,
        'duplicate_skips': 0,
        'best': None,
        'checkpoints': {},
    }


def validate_model_file(data, group, split_name, budget, checkpoints, model):
    if data.get('version') != RESULT_VERSION:
        raise SystemExit(f'{model}: result version mismatch; use --restart')
    if data.get('group') != group:
        raise SystemExit(f'{model}: result group mismatch; use --restart')
    if data.get('split') != split_name:
        raise SystemExit(f'{model}: result split mismatch; use --restart')
    if data.get('model') != model:
        raise SystemExit(f'{model}: result model mismatch; use --restart')
    if float(data.get('budget_per_model_seconds', -1)) != float(budget):
        raise SystemExit(f'{model}: budget mismatch; use --restart')
    if [float(x) for x in data.get('checkpoints_seconds', [])] != [float(x) for x in checkpoints]:
        raise SystemExit(f'{model}: checkpoints mismatch; use --restart')
    if not isinstance(data.get('state'), dict):
        raise SystemExit(f'{model}: missing model state; use --restart')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--data-root', default=None,
                        help='generated configuration root (default: HDRT_DATA_ROOT or ./config)')
    parser.add_argument('--budget', type=float, default=DEFAULT_BUDGET)
    parser.add_argument('--build-timeout', type=int, default=DEFAULT_BUILD_TIMEOUT)
    parser.add_argument('--run-timeout', type=int, default=DEFAULT_RUN_TIMEOUT)
    parser.add_argument('--model', type=str, default=None, help='run only this test model')
    parser.add_argument('--restart', action='store_true')
    args = parser.parse_args()

    data_root = config.resolve_data_root(args.data_root)
    splits_file = config.require_file(
        data_root / 'train_test_splits.json', 'Algorithm/tools/generate_splits.py', data_root
    )
    manifest_file = config.require_file(
        data_root / 'manifest.json', 'Algorithm/tools/build_manifest.py', data_root
    )
    flags_file = config.require_file(
        data_root / 'inputs' / 'tuning_flags.txt', 'Algorithm/tools/generate_flags.py', data_root
    )
    baselines_dir = config.require_dir(
        data_root / 'baselines', 'Algorithm/tools/measure_baselines.py', data_root
    )
    splits = load_json(splits_file)['splits']
    split = splits[args.group - 1]
    all_test_models = list(split['test'])
    test_models = [args.model] if args.model else list(all_test_models)
    if args.model and args.model not in all_test_models:
        raise SystemExit(f'model {args.model!r} is not a test model of group {args.group}')
    flags = load_flags(flags_file)
    manifest = load_json(manifest_file)
    manifest_by_model = {row['model']: row for row in manifest['models']}
    baselines = {}
    for model in test_models:
        path = baselines_dir / f'{model}.json'
        if not path.exists():
            raise SystemExit(f'missing baseline: {path}; run Algorithm/tools/measure_baselines.py first')
        data = load_json(path)
        if data.get('status') != 'ok' or data.get('aoet_median_ns') is None or data.get('moet_median_ns') is None:
            raise SystemExit(f'bad baseline: {path}')
        baseline_moet_raw = float(data['moet_median_ns'])
        baseline_moet = baseline_moet_raw
        baselines[model] = (float(data['aoet_median_ns']), baseline_moet_raw, baseline_moet)
        if model not in manifest_by_model:
            raise SystemExit(f'missing manifest entry: {model}')

    log_dir = TEST_DIR / 'logs' / str(args.group)
    if args.model:
        summary_path = TEST_DIR / f'RIO_result_group_{args.group}_{args.model}.json'
    else:
        summary_path = TEST_DIR / f'RIO_result_group_{args.group}.json'

    if args.restart:
        shutil.rmtree(log_dir, ignore_errors=True)
        summary_path.unlink(missing_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    result = {
        'version': RESULT_VERSION,
        'group': args.group,
        'split': split['name'],
        'split_seed': split['seed'],
        'test_models': test_models,
        'budget_per_model_seconds': args.budget,
        'checkpoints_seconds': DEFAULT_CHECKPOINTS,
        'params': {
            'runs_per_candidate': RUNS,
            'algorithm': 'RIO',
        },
        'models': {},
        'status': 'running',
        'created_at': now_iso(),
    }

    resumed = 0
    for model in test_models:
        path = log_dir / f'{model}.json'
        if path.exists():
            data = load_json(path)
            validate_model_file(data, args.group, split['name'], args.budget, DEFAULT_CHECKPOINTS, model)
            state = data['state']
            state.setdefault('all_candidates', [])
            result['models'][model] = state
            resumed += 1
        else:
            result['models'][model] = new_model_state(
                model, baselines[model][0], baselines[model][1], baselines[model][2]
            )

    result['status'] = 'running'
    save_summary(summary_path, result)
    print(f'[init] logs={log_dir} summary={summary_path} resumed={resumed}/{len(test_models)}', flush=True)
    current_runner = None

    def interrupt_handler(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt_handler)

    try:
        for model in test_models:
            state = result['models'][model]
            if state.get('status') == 'completed':
                continue
            entry = manifest_by_model[model]
            state['status'] = 'running'
            state.setdefault('all_candidates', [])
            state['phase'] = 'search'
            current_runner = Runner(
                result, log_dir, summary_path, state, model, entry, flags, baselines[model][0],
                baselines[model][1], baselines[model][2], args, split['seed'] + all_test_models.index(model)
            )
            print(f'[model] {model} start elapsed={state["elapsed_seconds"]:.3f}', flush=True)
            current_runner.run()
            current_runner.save_all()
            print(
                f'[model] {model} done status={state["status"]} '
                f'candidates={len(state["all_candidates"])}',
                flush=True,
            )
            current_runner = None
    except KeyboardInterrupt:
        result['status'] = 'interrupted'
        if current_runner is not None:
            current_runner.refresh()
            save_outputs(log_dir, summary_path, result, current_runner.model, current_runner.elapsed(), interrupted=True)
        else:
            save_summary(summary_path, result)
        print('[interrupted] checkpoint saved', flush=True)
        return 130
    except BaseException:
        result['status'] = 'interrupted'
        if current_runner is not None:
            current_runner.refresh()
            save_outputs(log_dir, summary_path, result, current_runner.model, current_runner.elapsed(), interrupted=True)
        else:
            save_summary(summary_path, result)
        raise

    result['status'] = 'completed'
    save_summary(summary_path, result)
    print(f'[completed] {summary_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
