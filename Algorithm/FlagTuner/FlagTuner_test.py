#!/usr/bin/env python3
"""FlagTuner tuning with generated initial priors.

The initial Bernoulli probabilities and historical speedup range are read from
the JSON file produced by ``Algorithm/tools/build_flagtuner_config.py``:

    <data-root>/flagtuner/priors_by_split.json

The first 78 flags remain fixed to 1 and only the last 100 flags are
sampled/updated.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parent
ALGORITHM_ROOT = TEST_DIR.parent
sys.path.insert(0, str(ALGORITHM_ROOT))

import common
import config
import flags as flag_utils

# The first 78 flags are fixed to 1 before normal_seq normalization.
# Probabilities are computed and updated only for the remaining 100 flags.
FIXED_FLAG_COUNT = 78
FLAG_COUNT = 178
EXPLORED_FLAG_COUNT = FLAG_COUNT - FIXED_FLAG_COUNT
RESULT_VERSION = 0
METHOD = 'FlagTuner'

# Candidate validity: five runs, AOET speedup >= 1 and AOET CV below 9%.
# MOET is still required to be measurable but no longer gates acceptance.
RUNS = 5
CV_THRESHOLD = 0.09

KEPT_CV_THRESHOLD = 0.10

DEFAULT_BUDGET = 5000.0
DEFAULT_CHECKPOINTS = [1250.0, 2500.0, 5000.0]
DEFAULT_BUILD_TIMEOUT = 300
DEFAULT_RUN_TIMEOUT = 5
MAX_DUPLICATE_STREAK = 10000

# Default probability-update parameters: alpha=beta=1, rho=0.10, eps=0.05, lambda=0.5.
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0
DEFAULT_AGGREGATION = 'hard'
DEFAULT_RHO = 0.10
DEFAULT_EPS = 0.05
DEFAULT_LAMBDA = 0.5
# If permax - permin is at most this value, A_t is forced to zero (no update).
DEFAULT_MIN_SPREAD = 1e-9

# Objects under these keys are written one element per line for readability.
VECTOR_LIST_KEYS = {'all_candidates'}


def now_iso():
    return common.now_iso()


def load_json(path):
    return json.loads(Path(path).read_text())


def file_sha256(path):
    """Hash the clustering artifact so resume can reject mixed runs."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bit_string(vector):
    """Store a flag vector as a compact string of '0'/'1' characters."""
    return ''.join('1' if int(bit) else '0' for bit in vector)


def cv(values):
    """Sample standard deviation divided by mean."""
    if len(values) < 2:
        return float('inf')
    mean = statistics.fmean(values)
    if mean <= 0:
        return float('inf')
    return statistics.stdev(values) / mean


def _round_half_up(value, scale):
    # Round half away from zero, matching the requested 四舍五入 semantics.
    scaled = float(value) * scale
    if scaled >= 0:
        return int(scaled + 0.5) / scale
    return -int(-scaled + 0.5) / scale


def round3(value):
    # CVs and speedups are stored with three decimal places.
    return None if value is None else _round_half_up(value, 1000)


def round_int(value):
    # All MOET/AOET/elapsed time values are stored as whole units.
    return None if value is None else int(_round_half_up(value, 1))


def snapshot(state, elapsed):
    # Checkpoints keep only resume-critical state and the current best result.
    best = state.get('best')
    candidates = state.get('all_candidates', [])
    return {
        'elapsed_seconds': round_int(elapsed),
        'evaluations': int(state.get('evaluations', 0)),
        'sample_attempts': int(state.get('sample_attempts', 0)),
        'candidate_count': len(candidates),
        'valid_count': sum(1 for item in candidates if item.get('valid')),
        'failures': int(state.get('failures', 0)),
        'duplicate_skips': int(state.get('duplicate_skips', 0)),
        'best': dict(best) if best is not None else None,
    }


def dumps_selective(obj, level=0, key=None):
    # Pretty-print resumable JSON while keeping candidate vectors one-per-line.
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
        if key in VECTOR_LIST_KEYS:
            if not obj:
                return '[]'
            lines = [
                '  ' * (level + 1)
                + json.dumps(
                    item, ensure_ascii=False, allow_nan=False,
                    separators=(',', ':')
                )
                for item in obj
            ]
            return '[\n' + ',\n'.join(lines) + '\n' + '  ' * level + ']'
        return json.dumps(
            obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')
        )
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')
    )


PROBABILITY_STATE_KEYS = (
    'initial_probability',
    'current_pro',
    'best_probability',
    'final_probability',
    'cluster_softmax',
    'cluster_weights',
)


def round_probability_list(values):
    if values is None:
        return None
    return [round(float(value), 3) for value in values]


def rounded_probability_state(state):
    # Keep full precision in memory; only the serialized model log is rounded.
    serialized = dict(state)
    for key in PROBABILITY_STATE_KEYS:
        if key in serialized:
            serialized[key] = round_probability_list(serialized.get(key))
    return serialized


def model_payload(result, model):
    # Per-model checkpoint file: enough metadata to validate a later resume.
    return {
        'version': result['version'],
        'method': result['method'],
        'group': result['group'],
        'split': result['split'],
        'split_seed': result['split_seed'],
        'model': model,
        'budget_per_model_seconds': result['budget_per_model_seconds'],
        'checkpoints_seconds': result['checkpoints_seconds'],
        'params': result['params'],
        'state': rounded_probability_state(result['models'][model]),
    }


def save_model_file(path, result, model):
    # Atomic write avoids a truncated JSON file if the process is interrupted.
    path.parent.mkdir(parents=True, exist_ok=True)
    common.atomic_write_text(path, dumps_selective(model_payload(result, model)))


def summary_payload(result):
    # Group summary keeps only the three fixed checkpoints per test model.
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
        'method': result['method'],
        'group': result['group'],
        'split': result['split'],
        'checkpoints_seconds': result['checkpoints_seconds'],
        'models': models,
    }


def save_summary(path, result):
    common.atomic_write_text(path, dumps_selective(summary_payload(result)))


def save_outputs(log_dir, summary_path, result, current_model=None,
                 current_elapsed=None, interrupted=False):
    # Refresh the current model file and the group summary after each candidate.
    if interrupted and current_model is not None and current_elapsed is not None:
        state = result['models'][current_model]
        state['status'] = 'running'
        state['elapsed_seconds'] = round_int(current_elapsed)
        state['checkpoints']['interrupted'] = snapshot(state, current_elapsed)
    if current_model is not None:
        save_model_file(log_dir / f'{current_model}.json', result, current_model)
    save_summary(summary_path, result)


def model_process_pattern(model):
    # run.sh launches the model as "../<model>", so match that exact executable.
    return r'(^|[\s/])\.\./' + re.escape(model) + r'(\s|$)'


def kill_model_processes(model, reason):
    # Clean up orphaned model processes after timeout/interruption.
    pattern = model_process_pattern(model)
    try:
        found = subprocess.run(
            ['sudo', '-n', 'pgrep', '-f', pattern],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=10,
        )
    except Exception:
        return True
    pids = [line.strip() for line in found.stdout.splitlines() if line.strip().isdigit()]
    if not pids:
        return True
    print(f'[kill] {reason}: {model} pids={pids}', flush=True)
    try:
        subprocess.run(
            ['sudo', '-n', 'pkill', '-9', '-f', pattern],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=10,
        )
    except Exception as exc:
        print(f'[kill] failed: {exc}', flush=True)
        return False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            left = subprocess.run(
                ['sudo', '-n', 'pgrep', '-f', pattern],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=10,
            )
        except Exception:
            return True
        if not left.stdout.strip():
            return True
        time.sleep(0.05)
    print(f'[kill] still running: {model}', flush=True)
    return False


def run_child(cmd, cwd, timeout, model=None, cleanup=False):
    # Each command runs in its own session so a timeout can kill the process group.
    started = time.monotonic()
    process = subprocess.Popen(
        list(cmd), cwd=str(cwd), env=common.run_env(),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding='utf-8',
        errors='replace', start_new_session=True,
    )
    timed_out = False
    output = ''
    returncode = None
    try:
        output, _ = process.communicate(timeout=timeout)
        returncode = process.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            pass
        if cleanup and model is not None:
            kill_model_processes(model, f'timeout after {timeout}s')
        try:
            output, _ = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except Exception:
                pass
            try:
                output, _ = process.communicate(timeout=1)
            except Exception:
                output = ''
        returncode = -9
    except BaseException:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            pass
        if cleanup and model is not None:
            kill_model_processes(model, 'interrupted')
        raise
    finally:
        if cleanup and model is not None:
            kill_model_processes(model, 'post-run cleanup')
    return {
        'returncode': returncode,
        'timed_out': timed_out,
        'seconds': time.monotonic() - started,
        'stdout': output,
    }


def load_flags(path):
    # The flag order defines the 178-bit vector layout used everywhere.
    return config.load_flags(path, FLAG_COUNT)


def load_group_config(path, group, split):
    payload = load_json(path)
    groups = payload.get('groups') or {}
    data = groups.get(str(group))
    if not isinstance(data, dict):
        raise SystemExit(f'{path}: missing group {group}')
    if data.get('split') != split['name']:
        raise SystemExit(
            f'{path}: group {group} split mismatch: '
            f'{data.get("split")} != {split["name"]}'
        )
    if sorted(data.get('train_models', [])) != sorted(split.get('train', [])):
        raise SystemExit(f'{path}: group {group} train_models do not match split')
    if sorted(data.get('test_models', [])) != sorted(split.get('test', [])):
        raise SystemExit(f'{path}: group {group} test_models do not match split')
    initial_priors = data.get('initial_priors')
    if not isinstance(initial_priors, dict):
        raise SystemExit(f'{path}: group {group} missing initial_priors')
    priors = {}
    for model in split.get('test', []):
        raw = initial_priors.get(model)
        if not isinstance(raw, dict):
            raise SystemExit(f'{path}: group {group} missing prior for {model}')
        p0 = raw.get('p0')
        if not isinstance(p0, list) or len(p0) != EXPLORED_FLAG_COUNT:
            raise SystemExit(f'{path}: bad p0 for {model}')
        priors[model] = {
            'p0': [float(value) for value in p0],
            'cluster': raw.get('cluster'),
            'prior_column': raw.get('prior_column'),
        }
    permin = data.get('permin')
    permax = data.get('permax')
    if permin is None or permax is None:
        raise SystemExit(f'{path}: group {group} missing permin/permax')
    permin = float(permin)
    permax = float(permax)
    if permax <= permin:
        raise SystemExit(f'{path}: group {group} invalid permin/permax')
    return (
        priors,
        permin,
        permax,
        data.get('speedup_source', 'config'),
        int(data.get('kept_speedup_count', 0) or 0),
        int(data.get('valid_speedup_count', 0) or 0),
    )


def new_model_state(p0, baseline_aoet, baseline_moet_raw, baseline_moet,
                    permin, permax, prior):
    # Mutable per-model state persisted after every evaluated candidate.
    return {
        'status': 'pending',
        'elapsed_seconds': 0,
        'evaluations': 0,
        'sample_attempts': 0,
        'failures': 0,
        'duplicate_skips': 0,
        'sum_E': 0.0,
        'permin': float(permin),
        'permax': float(permax),
        'current_pro': [float(value) for value in p0],
        'initial_probability': [float(value) for value in p0],
        'initial_cluster': prior.get('cluster'),
        'initial_prior_column': prior.get('prior_column'),
        'best': None,
        'best_probability': None,
        'final_probability': None,
        'baseline_aoet_ns': round_int(baseline_aoet),
        'baseline_moet_ns_raw': round_int(baseline_moet_raw),
        'baseline_moet_ns': round_int(baseline_moet),
        'all_candidates': [],
        'checkpoints': {},
    }


def ensure_state_fields(state):
    # Forward-compatible defaults for a model file written by an older run.
    state.setdefault('sample_attempts', 0)
    state.setdefault('evaluations', 0)
    state.setdefault('failures', 0)
    state.setdefault('duplicate_skips', 0)
    state.setdefault('sum_E', 0.0)
    state.setdefault('all_candidates', [])
    state.setdefault('checkpoints', {})
    state.setdefault('best', None)
    state.setdefault('best_probability', None)
    state.setdefault('final_probability', None)
    state.setdefault('initial_probability', list(state.get('current_pro', [])))
    state.setdefault('initial_cluster', None)
    state.setdefault('initial_prior_column', None)


def full_probability(values):
    # Expand the explored 100-flag probability vector to all 178 flags.
    if values is None or len(values) != EXPLORED_FLAG_COUNT:
        raise ValueError('expected a 100-value explored probability vector')
    return [1.0] * FIXED_FLAG_COUNT + [round(float(value), 3) for value in values]


def finalize_probability(state):
    values = state.get('current_pro') or state.get('initial_probability') or []
    state['final_probability'] = full_probability(values)


def validate_model_file(data, group, split_name, budget, checkpoints, model,
                        expected_params):
    # Refuse to resume a file produced with different settings or clustering.
    if data.get('version') != RESULT_VERSION:
        raise SystemExit(f'{model}: result version mismatch; use --restart')
    if data.get('method') != METHOD:
        raise SystemExit(f'{model}: result method mismatch; use --restart')
    if data.get('group') != group:
        raise SystemExit(f'{model}: result group mismatch; use --restart')
    if data.get('split') != split_name:
        raise SystemExit(f'{model}: result split mismatch; use --restart')
    if data.get('model') != model:
        raise SystemExit(f'{model}: result model mismatch; use --restart')
    if float(data.get('budget_per_model_seconds', -1)) != float(budget):
        raise SystemExit(f'{model}: budget mismatch; use --restart')
    if [float(x) for x in data.get('checkpoints_seconds', [])] != [
        float(x) for x in checkpoints
    ]:
        raise SystemExit(f'{model}: checkpoints mismatch; use --restart')
    if not isinstance(data.get('state'), dict):
        raise SystemExit(f'{model}: missing model state; use --restart')
    stored = data.get('params') or {}
    for key in (
        'method', 'initial_prior_source', 'initial_prior_sha256',
        'fixed_flag_count', 'explored_flag_count', 'runs_per_candidate',
    ):
        if stored.get(key) != expected_params.get(key):
            raise SystemExit(f'{model}: params.{key} mismatch; use --restart')
    for key in (
        'eps', 'lambda', 'min_spread', 'permin', 'permax',
    ):
        left = stored.get(key)
        right = expected_params.get(key)
        if left is None or right is None or abs(float(left) - float(right)) > 1e-12:
            raise SystemExit(f'{model}: params.{key} mismatch; use --restart')


def sample_vector(current_pro, flags, state, seed_text, seen):
    # Equation (7): sample the explored flags from Bernoulli(p).
    # The deterministic seed makes resume reproduce the original candidate
    # stream; duplicate final vectors are skipped without evaluation.
    tries = 0
    while True:
        seed_value = (
            f'{seed_text}:{state["sample_attempts"]}:'
            f'{state["duplicate_skips"]}:{tries}'
        )
        rng = random.Random(seed_value)
        vector = [1] * FIXED_FLAG_COUNT
        vector.extend(1 if rng.random() < p else 0 for p in current_pro)
        # normal_seq may flip dependent flags; normalize before deduplication.
        vector = flag_utils.normalize_vector(vector, flags)
        digest = common.vector_sha256(vector)
        if digest not in seen:
            return vector, digest
        state['duplicate_skips'] += 1
        tries += 1
        if tries >= MAX_DUPLICATE_STREAK:
            raise RuntimeError('too many duplicate candidates')


def update_probability(state, vector, speedup, lam, eps, min_spread):
    # Equations (8)-(14).
    #
    # equations (8)-(10):
    #   v_t = T_ref / T_t (the caller passes the AOET speedup)
    #   E_t = (v_t - permin) / (permax - permin)
    #   A_t = E_t - running_mean(E)
    #
    # Only valid candidates reach this function, so evaluations is the count
    # used by the running mean.  The first call naturally gives A_t = 0.
    permin = float(state['permin'])
    permax = float(state['permax'])
    spread = permax - permin
    if spread <= min_spread:
        # Guard against a degenerate historical performance range.
        return
    e_value = (speedup - permin) / spread
    state['sum_E'] += e_value
    state['evaluations'] += 1
    average = state['sum_E'] / state['evaluations']
    delta = e_value - average
    diff = abs(delta)
    if diff == 0.0:
        return

    # equation (11): a_t = lambda * |A_t|.  Clamp to 1 so the update is the
    # convex combination required by the probability update.
    amplitude = lam * diff
    if amplitude > 1.0:
        amplitude = 1.0

    old_pro = list(state['current_pro'])
    new_pro = list(old_pro)
    for index in range(EXPLORED_FLAG_COUNT):
        bit = int(vector[FIXED_FLAG_COUNT + index])
        p = old_pro[index]
        if delta > 0:
            # equation (12): this round beat the average, reinforce its bit.
            value = p + amplitude * (bit - p)
        elif delta < 0:
            # equation (13): this round was worse, reinforce the opposite bit.
            value = p + amplitude * (1 - bit - p)
        else:
            value = p
        # equation (14): keep an exploration floor and ceiling.
        if value <= eps:
            value = eps
        elif value >= 1.0 - eps:
            value = 1.0 - eps
        new_pro[index] = value
    state['current_pro'] = new_pro


def evaluate_candidate(model, flags, vector, baseline_aoet, baseline_moet,
                       rtw, mk, base_mk, build_timeout, run_timeout):
    # Build once and run five times.
    # Validity uses AOET only; MOET is measured and recorded but not gating.
    # base_mk (from .mk.orig) is written before patching and in the finally
    # block.  A hard kill can skip finally, but resume restores base_mk first.
    mk.write_bytes(base_mk)
    try:
        common.patch_mk(mk, common.flags_to_string(vector, flags))
        build = run_child(['bash', 'make.sh'], rtw, build_timeout)
        if build['returncode'] != 0 or build['timed_out']:
            return {'valid': False, 'reason': 'build_failed'}
        # The algorithm uses the benchmark time T_t; the harness uses the
        # minimum AOET/MOET over five runs.
        moets = []
        aoets = []
        for _ in range(RUNS):
            run = run_child(
                ['bash', 'run.sh'], rtw, run_timeout, model=model, cleanup=True
            )
            if run['returncode'] != 0 or run['timed_out']:
                return {'valid': False, 'reason': 'run_failed'}
            timing = common.parse_timing(run['stdout'])
            if timing.get('MOET') is None or timing.get('AOET') is None:
                return {'valid': False, 'reason': 'missing_timing'}
            moets.append(float(timing['MOET']))
            aoets.append(float(timing['AOET']))
    finally:
        mk.write_bytes(base_mk)

    # Validity uses AOET only: the five-run minimum must not exceed the
    # baseline and the AOET CV must stay below CV_THRESHOLD.
    min_moet = min(moets)
    min_aoet = min(aoets)
    cv_moet = cv(moets)
    cv_aoet = cv(aoets)
    if min_moet <= 0 or min_aoet <= 0:
        return {
            'valid': False,
            'reason': 'bad_timing',
            'min_moet': min_moet,
            'min_aoet': min_aoet,
            'cv_moet': cv_moet,
            'cv_aoet': cv_aoet,
            'moet_speedup': None if min_moet <= 0 else baseline_moet / min_moet,
            'aoet_speedup': None if min_aoet <= 0 else baseline_aoet / min_aoet,
        }
    moet_speedup = baseline_moet / min_moet
    aoet_speedup = baseline_aoet / min_aoet
    if min_aoet > baseline_aoet or cv_aoet >= CV_THRESHOLD:
        return {
            'valid': False,
            'reason': 'aoet_invalid',
            'min_moet': min_moet,
            'min_aoet': min_aoet,
            'cv_moet': cv_moet,
            'cv_aoet': cv_aoet,
            'moet_speedup': moet_speedup,
            'aoet_speedup': aoet_speedup,
        }
    return {
        'valid': True,
        'reason': 'ok',
        'min_moet': min_moet,
        'min_aoet': min_aoet,
        'cv_moet': cv_moet,
        'cv_aoet': cv_aoet,
        'moet_speedup': moet_speedup,
        'aoet_speedup': aoet_speedup,
    }


def candidate_record(vector, result):
    # Persist every evaluation, including invalid ones, for later analysis.
    def finite(value):
        if value is None:
            return None
        value = float(value)
        if value != value or value == float('inf') or value == float('-inf'):
            return None
        return value

    return {
        'vector': bit_string(vector),
        'phase': 's',
        'valid': bool(result.get('valid')),
        'reason': result.get('reason'),
        'moet_speedup': round3(finite(result.get('moet_speedup'))),
        'aoet_speedup': round3(finite(result.get('aoet_speedup'))),
        'moet': round_int(finite(result.get('min_moet'))),
        'aoet': round_int(finite(result.get('min_aoet'))),
        'moet_cv': round3(finite(result.get('cv_moet'))),
        'aoet_cv': round3(finite(result.get('cv_aoet'))),
    }


def main():
    # Command-line options for group selection and probability-update parameters.
    parser = argparse.ArgumentParser(
        description='FlagTuner search with generated initial priors'
    )
    parser.add_argument('--group', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--data-root', default=None,
                        help='generated configuration root (default: HDRT_DATA_ROOT or ./config)')
    parser.add_argument('--budget', type=float, default=DEFAULT_BUDGET)
    parser.add_argument('--build-timeout', type=int, default=DEFAULT_BUILD_TIMEOUT)
    parser.add_argument('--run-timeout', type=int, default=DEFAULT_RUN_TIMEOUT)
    parser.add_argument('--model', type=str, default=None,
                        help='run only this test model')
    parser.add_argument('--restart', action='store_true')
    parser.add_argument('--eps', type=float, default=DEFAULT_EPS)
    parser.add_argument('--lambda-param', dest='lambda_param',
                        type=float, default=DEFAULT_LAMBDA)
    parser.add_argument('--min-spread', type=float, default=DEFAULT_MIN_SPREAD)
    parser.add_argument('--init-only', action='store_true')
    args = parser.parse_args()

    if not (0.0 < args.eps < 0.5):
        raise SystemExit('eps must satisfy 0 < eps < 0.5')
    if not (0.0 < args.lambda_param <= 1.0):
        raise SystemExit('lambda must satisfy 0 < lambda <= 1')

    # The selected group defines the train/test split.  Train history builds
    # q_k; only test models are tuned.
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
    flagtuner_config = config.require_file(
        data_root / 'flagtuner' / 'priors_by_split.json',
        'Algorithm/tools/build_flagtuner_config.py', data_root,
    )

    splits = load_json(splits_file)['splits']
    split = splits[args.group - 1]
    split_train = list(split['train'])
    all_test_models = list(split['test'])
    test_models = [args.model] if args.model else list(all_test_models)
    if args.model and args.model not in all_test_models:
        raise SystemExit(
            f'model {args.model!r} is not a test model of group {args.group}'
        )

    flags = load_flags(flags_file)
    train_models = list(split_train)
    priors, permin, permax, speedup_source, kept_count, valid_count = load_group_config(
        flagtuner_config, args.group, split
    )
    for prior in priors.values():
        prior['p0'] = [
            min(max(float(value), args.eps), 1.0 - args.eps)
            for value in prior['p0']
        ]
    prior_hash = file_sha256(flagtuner_config)

    params = {
        'method': METHOD,
        'initial_prior_source': str(flagtuner_config),
        'initial_prior_sha256': prior_hash,
        'eps': float(args.eps),
        'lambda': float(args.lambda_param),
        'min_spread': float(args.min_spread),
        'permin': float(permin),
        'permax': float(permax),
        'speedup_source': speedup_source,
        'kept_cv_threshold': KEPT_CV_THRESHOLD,
        'fixed_flag_count': FIXED_FLAG_COUNT,
        'explored_flag_count': EXPLORED_FLAG_COUNT,
        'runs_per_candidate': RUNS,
        'cv_threshold': CV_THRESHOLD,
        'kept_speedup_count': int(kept_count),
        'valid_speedup_count': int(valid_count),
    }

    # --init-only writes the prior snapshot and exits without building models.
    if args.init_only:
        payload = {
            'version': RESULT_VERSION,
            'method': METHOD,
            'group': args.group,
            'split': split['name'],
            'split_seed': split['seed'],
            'initial_prior_source': str(flagtuner_config),
            'initial_prior_sha256': prior_hash,
            'params': params,
            'train_models': train_models,
            'test_models': all_test_models,
            'priors': {
                model: {
                    'cluster': int(prior['cluster']),
                    'prior_column': prior['prior_column'],
                    'p0': round_probability_list(prior['p0']),
                }
                for model, prior in priors.items()
            },
        }
        path = TEST_DIR / f'FlagTuner_prior_group_{args.group}.json'
        common.atomic_write_text(
            path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        )
        print(json.dumps({
            'group': args.group,
            'method': METHOD,
            'initial_prior_source': str(flagtuner_config),
            'permin': permin,
            'permax': permax,
            'speedup_source': speedup_source,
            'prior_file': str(path),
            'test_models': {
                model: {
                    'cluster': priors[model]['cluster'],
                    'prior_column': priors[model]['prior_column'],
                    'p0_min': min(priors[model]['p0']),
                    'p0_max': max(priors[model]['p0']),
                    'p0_mean': statistics.fmean(priors[model]['p0']),
                }
                for model in all_test_models
            },
        }, indent=2), flush=True)
        return 0

    # Tuning needs each test model's RTW directory and O2 baseline.
    manifest = load_json(manifest_file)
    manifest_by_model = {row['model']: row for row in manifest['models']}
    baselines = {}
    for model in test_models:
        path = baselines_dir / f'{model}.json'
        if not path.exists():
            raise SystemExit(f'missing baseline: {path}; run Algorithm/tools/measure_baselines.py first')
        data = load_json(path)
        if (
            data.get('status') != 'ok'
            or data.get('aoet_median_ns') is None
            or data.get('moet_median_ns') is None
        ):
            raise SystemExit(f'bad baseline: {path}')
        baseline_aoet = float(data['aoet_median_ns'])
        baseline_moet_raw = float(data['moet_median_ns'])
        # MOET uses the scaled baseline; AOET uses the raw O2 median.
        baseline_moet = baseline_moet_raw
        baselines[model] = (baseline_aoet, baseline_moet_raw, baseline_moet)
        if model not in manifest_by_model:
            raise SystemExit(f'missing manifest entry: {model}')

    # Per-group state directory and result file.  --restart discards both.
    log_dir = TEST_DIR / 'logs' / str(args.group)
    if args.model:
        summary_path = TEST_DIR / f'FlagTuner_result_group_{args.group}_{args.model}.json'
    else:
        summary_path = TEST_DIR / f'FlagTuner_result_group_{args.group}.json'

    if args.restart:
        shutil.rmtree(log_dir, ignore_errors=True)
        summary_path.unlink(missing_ok=True)

    # A mismatched old log is skipped entirely: it is neither refreshed nor
    # re-executed.  Only compatible or brand-new models participate in this run.
    runnable_models = []
    for model in test_models:
        path = log_dir / f'{model}.json'
        if path.exists():
            try:
                data = load_json(path)
            except Exception as exc:
                print(f'[skip] {model}: unreadable log: {exc}', flush=True)
                continue
            if not isinstance(data, dict):
                print(f'[skip] {model}: log is not a JSON object', flush=True)
                continue
            old_version = data.get('version')
            if old_version != RESULT_VERSION:
                print(
                    f'[skip] {model}: result version {old_version} != '
                    f'{RESULT_VERSION}',
                    flush=True,
                )
                continue
        runnable_models.append(model)
    if not runnable_models:
        print('[skip] no runnable models; nothing to run', flush=True)
        return 0
    test_models = runnable_models

    log_dir.mkdir(parents=True, exist_ok=True)

    result = {
        'version': RESULT_VERSION,
        'method': METHOD,
        'group': args.group,
        'split': split['name'],
        'split_seed': split['seed'],
        'initial_prior_source': str(flagtuner_config),
        'initial_prior_sha256': prior_hash,
        'train_models': train_models,
        'test_models': test_models,
        'budget_per_model_seconds': args.budget,
        'checkpoints_seconds': DEFAULT_CHECKPOINTS,
        'params': params,
        'models': {},
        'status': 'running',
        'created_at': now_iso(),
    }

    # Resume completed/running model files; create fresh state for new models.
    resumed = 0
    for model in test_models:
        path = log_dir / f'{model}.json'
        if path.exists():
            data = load_json(path)
            validate_model_file(
                data, args.group, split['name'], args.budget,
                DEFAULT_CHECKPOINTS, model, params,
            )
            state = data['state']
            ensure_state_fields(state)
            result['models'][model] = state
            resumed += 1
        else:
            prior = priors[model]
            result['models'][model] = new_model_state(
                prior['p0'], baselines[model][0], baselines[model][1],
                baselines[model][2], permin, permax, prior,
            )

    result['status'] = 'running'
    save_summary(summary_path, result)
    print(
        f'[init] logs={log_dir} summary={summary_path} '
        f'resumed={resumed}/{len(test_models)}',
        flush=True,
    )
    print(
        f'[initial] method={METHOD} prior={flagtuner_config} '
        f'permin={permin:.6f} permax={permax:.6f} speedups={speedup_source}',
        flush=True,
    )
    current_model = None
    current_start = None
    current_base_elapsed = 0.0

    # Convert normal termination signals into KeyboardInterrupt so the outer
    # handler can stop the current child and persist an interrupted checkpoint.
    def interrupt_handler(signum, frame):
        raise KeyboardInterrupt

    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, interrupt_handler)

    try:
        # Each test model has its own budget and probability state.
        for model in test_models:
            state = result['models'][model]
            if state.get('status') == 'completed':
                if state.get('final_probability') is None:
                    finalize_probability(state)
                    save_outputs(log_dir, summary_path, result, model)
                continue
            if state.get('status') not in ('pending', 'running', 'interrupted'):
                state['status'] = 'pending'
            # A model resumed after the budget was reached is already complete.
            if state.get('elapsed_seconds', 0.0) >= args.budget:
                state['status'] = 'completed'
                state['elapsed_seconds'] = round_int(args.budget)
                if '5000' not in state['checkpoints']:
                    state['checkpoints']['5000'] = snapshot(state, args.budget)
                finalize_probability(state)
                save_outputs(log_dir, summary_path, result, model)
                continue
            if not state.get('current_pro'):
                state['current_pro'] = list(priors[model]['p0'])
            state['status'] = 'running'
            current_model = model
            current_base_elapsed = float(state.get('elapsed_seconds', 0.0))
            current_start = time.monotonic()
            # Keep an untouched copy of the Makefile.  Every candidate restores
            # base_mk before patching CFLAGS, so builds are independent.
            rtw = Path(manifest_by_model[model]['rtw_dir'])
            mk = common.find_mk(rtw)
            orig = mk.with_name(mk.name + '.orig')
            base_mk = orig.read_bytes() if orig.exists() else mk.read_bytes()

            # Seen hashes are not persisted; rebuild them from prior candidates.
            seen = set()
            for record in state.get('all_candidates', []):
                vector = [int(bit) for bit in record.get('vector', '')]
                if len(vector) == FLAG_COUNT:
                    seen.add(common.vector_sha256(vector))
            if state.get('best') is not None:
                seen.add(common.vector_sha256(
                    [int(bit) for bit in state['best']['vector']]
                ))
            print(
                f'[model] {model} start elapsed={current_base_elapsed:.3f}',
                flush=True,
            )
            while True:
                # Wall-clock budget includes time spent before an interruption.
                elapsed = current_base_elapsed + (time.monotonic() - current_start)
                if elapsed >= args.budget:
                    state['elapsed_seconds'] = round_int(args.budget)
                    state['status'] = 'completed'
                    if '5000' not in state['checkpoints']:
                        state['checkpoints']['5000'] = snapshot(state, args.budget)
                    finalize_probability(state)
                    current_model = None
                    save_outputs(log_dir, summary_path, result, model)
                    print(
                        f'[model] {model} completed elapsed={args.budget:.3f}',
                        flush=True,
                    )
                    break

                try:
                    # Sample from the current probabilities, then normalize.
                    vector, digest = sample_vector(
                        state['current_pro'], flags, state,
                        f'{split["seed"]}:{model}:FlagTuner', seen,
                    )
                except Exception as exc:
                    state['failures'] += 1
                    state['elapsed_seconds'] = round_int(
                        current_base_elapsed + (time.monotonic() - current_start)
                    )
                    save_outputs(log_dir, summary_path, result, model)
                    print(f'[error] {model} sample: {exc}', flush=True)
                    break
                state['sample_attempts'] += 1
                seen.add(digest)
                # Build once, run five times, and apply the two-stage check.
                evaluation = evaluate_candidate(
                    model, flags, vector, baselines[model][0],
                    baselines[model][2], rtw, mk, base_mk,
                    args.build_timeout, args.run_timeout,
                )
                state['all_candidates'].append(
                    candidate_record(vector, evaluation)
                )
                elapsed = current_base_elapsed + (time.monotonic() - current_start)
                if evaluation['valid']:
                    # Snapshot the probability that generated this candidate
                    # before updating it from the measured speedup.
                    probability_before = list(state['current_pro'])
                    # Only valid candidates update probabilities and the best.
                    update_probability(
                        state, vector, float(evaluation['aoet_speedup']),
                        args.lambda_param, args.eps, args.min_spread,
                    )
                    best = state.get('best')
                    if best is None or evaluation['aoet_speedup'] > best['speedup']:
                        state['best_probability'] = full_probability(probability_before)
                        state['best'] = {
                            'speedup': round3(evaluation['aoet_speedup']),
                            'moet_speedup': round3(evaluation['moet_speedup']),
                            'vector': bit_string(vector),
                            'candidate_aoet_ns': round_int(evaluation['min_aoet']),
                            'candidate_moet_ns': round_int(evaluation['min_moet']),
                            'baseline_aoet_ns': round_int(baselines[model][0]),
                            'baseline_moet_ns_raw': round_int(baselines[model][1]),
                            'baseline_moet_ns': round_int(baselines[model][2]),
                            'evaluated_at_elapsed': round_int(elapsed),
                        }
                else:
                    state['failures'] += 1
                state['elapsed_seconds'] = round_int(elapsed)
                # Persist after every candidate so interruption loses at most
                # the in-flight evaluation, not the whole model run.
                save_outputs(log_dir, summary_path, result, model)
                for checkpoint in DEFAULT_CHECKPOINTS:
                    key = str(int(checkpoint))
                    if elapsed >= checkpoint and key not in state['checkpoints']:
                        state['checkpoints'][key] = snapshot(state, elapsed)
                        save_outputs(log_dir, summary_path, result, model)
                        best_value = state['checkpoints'][key]['best']
                        print(
                            f'[checkpoint] {model} {key}s '
                            f'best={best_value["speedup"] if best_value else None}',
                            flush=True,
                        )
                if elapsed >= args.budget:
                    state['elapsed_seconds'] = round_int(args.budget)
                    state['status'] = 'completed'
                    if '5000' not in state['checkpoints']:
                        state['checkpoints']['5000'] = snapshot(state, args.budget)
                    finalize_probability(state)
                    current_model = None
                    save_outputs(log_dir, summary_path, result, model)
                    print(
                        f'[model] {model} completed elapsed={args.budget:.3f}',
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        # Persist the current in-flight model as an "interrupted" checkpoint.
        result['status'] = 'interrupted'
        if current_model is not None and current_start is not None:
            current_elapsed = (
                current_base_elapsed + (time.monotonic() - current_start)
            )
            save_outputs(
                log_dir, summary_path, result, current_model,
                current_elapsed, interrupted=True,
            )
        else:
            save_summary(summary_path, result)
        print('[interrupted] checkpoint saved', flush=True)
        return 130
    except BaseException:
        result['status'] = 'interrupted'
        if current_model is not None and current_start is not None:
            current_elapsed = (
                current_base_elapsed + (time.monotonic() - current_start)
            )
            save_outputs(
                log_dir, summary_path, result, current_model,
                current_elapsed, interrupted=True,
            )
        else:
            save_summary(summary_path, result)
        raise

    result['status'] = 'completed'
    save_summary(summary_path, result)
    print(f'[completed] {summary_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
