#!/usr/bin/env python3
"""CompTuner compiler-flag tuning test for one train/test split group.

The implementation keeps the original CompTuner flow:
EI-driven RandomForest dataset construction -> binary PSO with distance-aware
asymmetric velocity updates.

The test harness provides per-model time budget, checkpoints, resumable JSON
results, duplicate skipping, and fixed output files.  Every evaluated candidate is
recorded in ``all_candidates``; MOET/AOET/CV no longer decide whether a
candidate is kept.  Training runs TRAIN_RUNS times per candidate and every
successfully measured candidate enters the RF training set.
"""
import argparse
import json
import math
import random
import shutil
import signal
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor

TEST_DIR = Path(__file__).resolve().parent
ALGORITHM_ROOT = TEST_DIR.parent
sys.path.insert(0, str(ALGORITHM_ROOT))

import common
import config


import harness

# CompTuner consumes all 178 flags directly; unlike CFSCA there is no static
# related-flag extraction and no forced-on prefix.
FLAG_COUNT = 178
METHOD = 'CompuTuner'
RESULT_VERSION = 0

# CV values are still measured and recorded, but they no longer filter out a
# candidate.
CV_THRESHOLD = 0.09
RUNS = 5

# Training-stage dataset construction (CompTuner build_RF_by_CompTuner).
# rec_size in the original code is always equal to the number of collected
# samples, so the loop target is the number of useful samples.  Training runs
# five times per candidate; build/run failures are recorded but never retried.
# Every successfully measured candidate enters the RF training set.
TRAIN_TARGET = 50
TRAIN_RUNS = 5
TRAIN_POOL = 30000
ACC_THRESHOLD = 0.05

# Binary PSO parameters of the original CompTuner implementation.
PSO_W = 0.6
PSO_C1 = 2.0
PSO_C2 = 2.0
PSO_VMIN = -10.0
PSO_VMAX = 10.0

DEFAULT_BUDGET = 5000.0
DEFAULT_CHECKPOINTS = [1250.0, 2500.0, 5000.0]
DEFAULT_SEED = 456
DEFAULT_BUILD_TIMEOUT = 300
DEFAULT_RUN_TIMEOUT = 5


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


def cv(values):
    # Sample standard deviation divided by mean, matching the existing
    # baseline timing statistics.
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


def cosine_similarity(first, second):
    # The original getDistance actually returns the cosine similarity; the
    # best/worse split below keeps that orientation.  A zero vector would
    # divide by zero in the original code, so it is reported as 0 here.
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm == 0.0 or second_norm == 0.0:
        return 0.0
    return float(np.dot(first, second) / (first_norm * second_norm))


def snapshot(state, elapsed):
    # Checkpoint snapshot contains only the state needed to inspect progress or
    # resume the current model.
    candidates = state.get('all_candidates', [])
    return {
        'elapsed_seconds': round_int(elapsed),
        'phase': state.get('phase'),
        'train_count': len(state.get('train_vectors', [])),
        'candidate_count': len(candidates),
        'valid_count': sum(1 for item in candidates if item.get('valid')),
        'failures': int(state.get('failures', 0)),
        'duplicate_skips': int(state.get('duplicate_skips', 0)),
        'reused_evaluations': int(state.get('reused_evaluations', 0)),
        'pso_step': int(state.get('pso_step', 0)),
        'best': dict(state['best']) if state.get('best') is not None else None,
    }


# State fields whose elements are candidate or particle vectors.  They are
# serialised one element per line so each line holds exactly one vector.
VECTOR_LIST_KEYS = {
    'train_vectors',
    'all_candidates',
    'particles',
    'pbest',
    'velocities',
}


def dumps_selective(obj, level=0, key=None):
    # Objects are indented one field per line.  Vector collections are written
    # one element per line (one candidate vector per line); every other list
    # stays inline.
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
                + json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                for item in obj
            ]
            return '[\n' + ',\n'.join(lines) + '\n' + '  ' * level + ']'
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def model_payload(result, model):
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
        'method': result['method'],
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
    """Build once, run five times, and report all measurements.

    MOET/AOET/CV no longer decide whether a candidate is accepted.  A candidate
    is valid when the build succeeds, all five runs produce timings, and the
    minima are positive.  Speedups always use the minimum observed MOET/AOET.
    """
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
    return {
        'valid': True,
        'reason': 'ok',
        'min_moet': min_moet,
        'min_aoet': min_aoet,
        'cv_moet': cv_moet,
        'cv_aoet': cv_aoet,
        'moet_speedup': baseline_moet / min_moet,
        'aoet_speedup': baseline_aoet / min_aoet,
    }


def evaluate_training_vector(model, flags, vector, baseline_aoet, baseline_moet, rtw, mk, base_mk, build_timeout, run_timeout):
    """Build once, run TRAIN_RUNS times, and keep only the AOET speedup.

    Training samples only need a measurable AOET, matching the original
    CompTuner stage where every evaluated configuration becomes a label; there
    is no speedup floor.  MOET is still parsed when available and stored for
    inspection, but it never rejects a training candidate.
    """
    mk.write_bytes(base_mk)
    try:
        common.patch_mk(mk, common.flags_to_string(vector, flags))
        build = harness.run_child(['bash', 'make.sh'], rtw, build_timeout)
        if build['returncode'] != 0 or build['timed_out']:
            return {'valid': False, 'reason': 'build_failed'}
        moets = []
        aoets = []
        for _ in range(TRAIN_RUNS):
            run = harness.run_child(['bash', 'run.sh'], rtw, run_timeout, model=model, cleanup=True)
            if run['returncode'] != 0 or run['timed_out']:
                return {'valid': False, 'reason': 'run_failed'}
            timing = common.parse_timing(run['stdout'])
            if timing.get('AOET') is None:
                return {'valid': False, 'reason': 'missing_timing'}
            aoets.append(float(timing['AOET']))
            if timing.get('MOET') is not None:
                moets.append(float(timing['MOET']))
    finally:
        mk.write_bytes(base_mk)

    min_aoet = min(aoets)
    if min_aoet <= 0:
        return {'valid': False, 'reason': 'bad_aoet'}
    aoet_speedup = baseline_aoet / min_aoet
    result = {
        'valid': True,
        'reason': 'ok',
        'min_aoet': min_aoet,
        'aoet_speedup': aoet_speedup,
    }
    if moets:
        result['min_moet'] = min(moets)
        result['moet_speedup'] = baseline_moet / min(moets)
    return result


class Runner:
    """Execute one test model and own its timing, checkpoints, and persistence."""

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
        self.trained = set()
        self.score_by_digest = {}
        for vector in state.get('train_vectors', []):
            digest = hash_vector(vector)
            self.seen.add(digest)
            self.trained.add(digest)
        for item in state.get('all_candidates', []):
            vector = [int(bit) for bit in item.get('vector', '')]
            if len(vector) != FLAG_COUNT:
                continue
            digest = hash_vector(vector)
            self.seen.add(digest)
            # Only search-stage measurements are reusable.  Training labels are
            # kept in the RF dataset and are re-evaluated by PSO when selected.
            if (
                item.get('phase') == 's'
                and item.get('valid')
                and item.get('aoet_speedup') is not None
            ):
                self.score_by_digest[digest] = float(item['aoet_speedup'])

    def elapsed(self):
        # Resume keeps the previously consumed time; downtime is not counted.
        return self.base_elapsed + (time.monotonic() - self.start)

    def refresh(self):
        self.state['elapsed_seconds'] = round_int(self.elapsed())

    def save(self):
        save_outputs(self.log_dir, self.summary_path, self.result, current_model=self.model)

    def mark_complete(self):
        # The final state is pinned to the configured budget so a resume never
        # restarts a model that has already exhausted its slice.
        if self.state.get('status') == 'completed':
            return
        self.state['status'] = 'completed'
        self.state['elapsed_seconds'] = round_int(self.args.budget)
        if '5000' not in self.state['checkpoints']:
            self.state['checkpoints']['5000'] = snapshot(self.state, self.args.budget)
        self.save()

    def budget_hit(self):
        self.refresh()
        if self.elapsed() >= self.args.budget:
            self.mark_complete()
            return True
        return False

    def checkpoints(self):
        # Save 1250/2500/5000 snapshots, and finish the model at the budget.
        self.refresh()
        elapsed = self.elapsed()
        for checkpoint in DEFAULT_CHECKPOINTS:
            key = str(int(checkpoint))
            if elapsed >= checkpoint and key not in self.state['checkpoints']:
                self.state['checkpoints'][key] = snapshot(self.state, elapsed)
                self.save()
        if elapsed >= self.args.budget:
            self.mark_complete()

    def record_candidate(self, vector, phase, result):
        # Every real evaluation is recorded, including hard failures.  Timings
        # are null when the build or a run did not produce complete data.
        def finite(value):
            if value is None:
                return None
            value = float(value)
            if value != value or value in (float('inf'), float('-inf')):
                return None
            return value

        self.state.setdefault('all_candidates', []).append({
            'vector': bit_string(vector),
            'phase': phase,
            'valid': bool(result.get('valid')),
            'reason': result.get('reason'),
            'moet_speedup': round3(finite(result.get('moet_speedup'))),
            'aoet_speedup': round3(finite(result.get('aoet_speedup'))),
            'moet': round_int(finite(result.get('min_moet'))),
            'aoet': round_int(finite(result.get('min_aoet'))),
            'moet_cv': round3(finite(result.get('cv_moet'))),
            'aoet_cv': round3(finite(result.get('cv_aoet'))),
        })

    def update_best(self, vector, result):
        # Any successful measurement can improve best, including training-stage
        # measurements.  Missing MOET fields are stored as null.
        if not result.get('valid'):
            return
        speedup = result.get('aoet_speedup')
        if speedup is None:
            return
        best = self.state.get('best')
        if best is None or float(speedup) > best['speedup']:
            self.state['best'] = {
                'speedup': round3(speedup),
                'moet_speedup': round3(result.get('moet_speedup')),
                'vector': bit_string(vector),
                'candidate_aoet_ns': round_int(result.get('min_aoet')),
                'candidate_moet_ns': round_int(result.get('min_moet')),
                'baseline_aoet_ns': round_int(self.baseline_aoet),
                'baseline_moet_ns_raw': round_int(self.baseline_moet_raw),
                'baseline_moet_ns': round_int(self.baseline_moet),
                'evaluated_at_elapsed': round_int(self.elapsed()),
            }

    def evaluate(self, vector, phase):
        # Search-stage evaluation: one build and five runs, no retries and no
        # MOET/AOET/CV rejection.
        if self.budget_hit():
            return None
        result = evaluate_vector(
            self.model, self.flags, vector, self.baseline_aoet, self.baseline_moet,
            self.rtw, self.mk, self.base_mk, self.args.build_timeout, self.args.run_timeout
        )
        self.record_candidate(vector, phase, result)
        self.refresh()
        if result.get('valid'):
            self.update_best(vector, result)
        else:
            self.state['failures'] += 1
        return result

    def evaluate_training(self, vector):
        # Training uses the training-run protocol (TRAIN_RUNS runs).  Every
        # successfully measured candidate enters the RF dataset.
        digest = hash_vector(vector)
        if digest in self.seen:
            self.state['duplicate_skips'] += 1
            return None
        if self.budget_hit():
            return None
        result = evaluate_training_vector(
            self.model, self.flags, vector, self.baseline_aoet, self.baseline_moet,
            self.rtw, self.mk, self.base_mk, self.args.build_timeout, self.args.run_timeout
        )
        self.record_candidate(vector, 't', result)
        self.seen.add(digest)
        trained_result = None
        if result.get('valid'):
            self.update_best(vector, result)
            speedup = result.get('aoet_speedup')
            self.state['train_vectors'].append([int(bit) for bit in vector])
            self.state['train_scores'].append(float(speedup))
            self.state['train_moet_speedups'].append(
                None if result.get('moet_speedup') is None
                else float(result['moet_speedup'])
            )
            self.trained.add(digest)
            trained_result = result
        else:
            self.state['failures'] += 1
        self.refresh()
        self.checkpoints()
        self.save()
        return trained_result

    def evaluate_search(self, vector):
        # Every real search evaluation is recorded in all_candidates by
        # evaluate(); use phase='s' to select the search-only view.
        digest = hash_vector(vector)
        if digest in self.seen:
            self.state['duplicate_skips'] += 1
            return None
        result = self.evaluate(vector, 's')
        self.seen.add(digest)
        if result is not None and result.get('valid'):
            self.score_by_digest[digest] = float(result['aoet_speedup'])
        self.refresh()
        self.checkpoints()
        self.save()
        return result

    def make_rng(self, label, counter):
        # Deterministic per-phase seeds make interrupted runs reproducible.
        return random.Random(f'{self.seed}:{self.model}:{label}:{counter}')

    def random_vector(self, label, counter):
        rng = self.make_rng(label, counter)
        value = rng.getrandbits(FLAG_COUNT)
        return [int((value >> index) & 1) for index in range(FLAG_COUNT)]

    def make_pool(self, count, label, counter):
        # Generate unique 178-bit vectors for EI ranking.
        rng = self.make_rng(label, counter)
        pool = []
        seen = set()
        while len(pool) < count:
            value = rng.getrandbits(FLAG_COUNT)
            vector = [int((value >> index) & 1) for index in range(FLAG_COUNT)]
            key = tuple(vector)
            if key in seen:
                continue
            seen.add(key)
            pool.append(vector)
        return np.asarray(pool, dtype=np.int8)

    def train_model(self, count=None):
        # RF is retrained from persisted data after every checkpoint/resume.
        vectors = self.state['train_vectors'] if count is None else self.state['train_vectors'][:count]
        scores = self.state['train_scores'] if count is None else self.state['train_scores'][:count]
        if len(vectors) < 2:
            raise RuntimeError('not enough training samples')
        model = RandomForestRegressor(random_state=self.seed, n_jobs=1)
        model.fit(
            np.asarray(vectors, dtype=np.int8),
            np.asarray(scores, dtype=np.float64),
        )
        return model

    def ei_scores(self, model, pool, eta):
        # Expected Improvement computed from the dispersion of tree predictions.
        predictions = np.asarray(
            [tree.predict(pool) for tree in model.estimators_],
            dtype=np.float64,
        )
        mean = predictions.mean(axis=0)
        std = predictions.std(axis=0)
        safe = std.copy()
        safe[safe == 0.0] = 1.0
        z = (eta - mean) / safe
        score = (eta - mean) * norm.cdf(z) + safe * norm.pdf(z)
        score[std == 0.0] = 0.0
        return score

    def mean_predict(self, model, pool):
        # Forest mean prediction is used to rank candidate pools and particles.
        predictions = np.asarray(
            [tree.predict(pool) for tree in model.estimators_],
            dtype=np.float64,
        )
        return predictions.mean(axis=0)

    def predict_one(self, model, vector):
        predictions = np.asarray(
            [tree.predict(np.asarray(vector).reshape(1, -1))[0] for tree in model.estimators_],
            dtype=np.float64,
        )
        return float(predictions.mean())

    def pick_by_ei(self, pool, scores):
        # Highest-EI vector that has not been evaluated in this run.
        for index in np.argsort(-scores):
            vector = pool[index].tolist()
            if hash_vector(vector) not in self.seen:
                return vector
        return None

    def pick_by_distribution(self, pool, scores, counter):
        # selectByDistribution: probabilities are proportional to the distance
        # from the best EI, which deliberately favours poorly predicted regions
        # when the surrogate is inaccurate.
        diffs = np.abs(scores - float(np.max(scores)))
        total = float(diffs.sum())
        if total <= 0.0:
            probabilities = np.full(len(scores), 1.0 / len(scores))
        else:
            probabilities = diffs / total
        cumulative = np.cumsum(probabilities)
        rng = self.make_rng('train_dist', counter)
        training_seen = {
            hash_vector(vector) for vector in self.state.get('train_vectors', [])
        }
        for _ in range(len(scores)):
            draw = rng.random()
            index = int(np.searchsorted(cumulative, draw, side='right'))
            if index >= len(scores):
                index = len(scores) - 1
            vector = pool[index].tolist()
            if hash_vector(vector) not in training_seen:
                return vector
        # Bounded fallback: any vector outside the training set keeps the
        # round progressing.
        for index in range(len(scores)):
            vector = pool[index].tolist()
            if hash_vector(vector) not in training_seen:
                return vector
        return None

    def run_train(self):
        # Stage 1: build the RF dataset.  Two random samples are followed by
        # EI-selected samples; when the relative prediction error exceeds
        # ACC_THRESHOLD one extra sample is drawn by EI distance, exactly like
        # build_RF_by_CompTuner.
        state = self.state
        while True:
            if self.budget_hit():
                return
            if (
                len(state['train_vectors']) >= TRAIN_TARGET
                and state.get('train_stage') != 'dist'
            ):
                break
            if len(state['train_vectors']) < 2:
                vector = self.random_vector('train_init', state['train_attempts'])
                state['train_attempts'] += 1
                self.evaluate_training(vector)
                continue
            if state['train_stage'] == 'dist':
                # The original selects this sample with the model fitted before
                # this round's first sample, so rebuild it without the last
                # appended sample (also makes resume deterministic).
                count = len(state['train_vectors']) - 1
                model = self.train_model(count) if count >= 2 else self.train_model()
                eta_scores = state['train_scores'][:count] if count >= 2 else state['train_scores']
                pool = self.make_pool(TRAIN_POOL, 'train_pool', state['train_round'])
                scores = self.ei_scores(model, pool, max(eta_scores))
                chosen = self.pick_by_distribution(pool, scores, state['train_round'])
                state['train_stage'] = 'first'
                state['train_round'] += 1
                state['train_attempts'] += 1
                if chosen is not None:
                    self.evaluate_training(chosen)
                if self.budget_hit():
                    return
                continue
            model = self.train_model()
            pool = self.make_pool(TRAIN_POOL, 'train_pool', state['train_round'])
            scores = self.ei_scores(model, pool, max(state['train_scores']))
            chosen = self.pick_by_ei(pool, scores)
            if chosen is None:
                state['train_round'] += 1
                state['train_attempts'] += 1
                continue
            result = self.evaluate_training(chosen)
            state['train_attempts'] += 1
            if result is None:
                if self.budget_hit():
                    return
                continue
            predicted = self.predict_one(model, chosen)
            accuracy = abs(float(result['aoet_speedup']) - predicted) / float(result['aoet_speedup'])
            state['train_accuracies'].append(float(accuracy))
            if accuracy > ACC_THRESHOLD:
                state['train_stage'] = 'dist'
                state['train_first_acc'] = float(accuracy)
            else:
                state['train_round'] += 1
            self.refresh()
            self.checkpoints()
            self.save()
            if self.budget_hit():
                return
        if len(state['train_vectors']) >= 2:
            self.init_pso()

    def init_velocities(self, count, dim):
        rng = self.make_rng('pso_init', 0)
        return [
            [rng.random() * (PSO_VMAX - PSO_VMIN) + PSO_VMIN for _ in range(dim)]
            for _ in range(count)
        ]

    def init_pso(self):
        # Particles start as the collected training vectors, matching the
        # original where pbest = inital_indep and p_fit = inital_dep.
        state = self.state
        particles = [[int(bit) for bit in vector] for vector in state['train_vectors']]
        scores = [float(score) for score in state['train_scores']]
        best_index = int(np.argmax(scores))
        state['particles'] = particles
        state['velocities'] = self.init_velocities(len(particles), len(particles[0]))
        state['pbest'] = [list(vector) for vector in particles]
        state['p_fit'] = list(scores)
        state['gbest'] = list(particles[best_index])
        state['gbest_fit'] = scores[best_index]
        state['train_stage'] = 'first'
        state['pso_step'] = 0
        state['phase'] = 'pso'
        self.save()

    def update_swarm(self, velocities, positions, pbest, gbest, c1, c2, label, counter):
        # v = w*v + c1*a*(pbest-x) + c2*b*(gbest-x), clamped to [vmin, vmax],
        # then binarised with the sigmoid probability.
        rng = self.make_rng(f'{label}_v', counter)
        rng_bits = self.make_rng(f'{label}_b', counter)
        new_velocities = []
        new_positions = []
        for index in range(len(positions)):
            a = rng.random()
            b = rng.random()
            velocity = []
            position = []
            for dim in range(len(positions[index])):
                value = (
                    PSO_W * velocities[index][dim]
                    + c1 * a * (pbest[index][dim] - positions[index][dim])
                    + c2 * b * (gbest[dim] - positions[index][dim])
                )
                if value < PSO_VMIN:
                    value = PSO_VMIN
                if value > PSO_VMAX:
                    value = PSO_VMAX
                velocity.append(value)
                if 1.0 / (1 + math.exp(-value)) > rng_bits.random():
                    position.append(1)
                else:
                    position.append(0)
            new_velocities.append(velocity)
            new_positions.append(position)
        return new_velocities, new_positions

    def run_pso(self):
        # Stage 2: one PSO iteration per call so checkpoints stay accurate.
        state = self.state
        if not state['particles']:
            if len(state['train_vectors']) < 2:
                self.mark_complete()
                return
            self.init_pso()
            return
        if self.budget_hit():
            return
        if int(state['pso_step']) == 0:
            # The original performs the first velocity/position update without
            # any real evaluation.
            velocities, positions = self.update_swarm(
                state['velocities'], state['particles'], state['pbest'], state['gbest'],
                PSO_C1, PSO_C2, 'pso_all', 0
            )
            state['velocities'] = velocities
            state['particles'] = positions
            state['pso_step'] = 1
            self.refresh()
            self.checkpoints()
            self.save()
            return
        if not hasattr(self, '_pso_model'):
            self._pso_model = self.train_model()
        model = self._pso_model
        particles = state['particles']
        predictions = self.mean_predict(model, np.asarray(particles, dtype=np.int8))
        for index in range(len(particles)):
            if predictions[index] > state['p_fit'][index]:
                # The original updates pbest with the predicted speedup.
                state['p_fit'][index] = float(predictions[index])
                state['pbest'][index] = [int(bit) for bit in particles[index]]
        order = np.argsort(-predictions)
        current = [int(bit) for bit in particles[int(order[0])]]
        digest = hash_vector(current)
        temp = None
        if digest in self.score_by_digest:
            # Already validated by the full protocol: reuse the known speedup
            # instead of spending another build plus five runs.
            temp = self.score_by_digest[digest]
            state['reused_evaluations'] += 1
        elif digest in self.trained:
            # Training labels do not satisfy the full protocol, so the particle
            # is validated properly when PSO selects it.
            result = self.evaluate_search(current)
            if result is not None and result['valid']:
                temp = float(result['aoet_speedup'])
        elif digest in self.seen:
            # Tried earlier and rejected; treat as no improvement.
            state['duplicate_skips'] += 1
        else:
            result = self.evaluate_search(current)
            if result is not None and result['valid']:
                temp = float(result['aoet_speedup'])
        if temp is not None and temp > float(state['gbest_fit']):
            state['gbest'] = current
            state['gbest_fit'] = float(temp)
            velocities, positions = self.update_swarm(
                state['velocities'], state['particles'], state['pbest'], state['gbest'],
                PSO_C1, PSO_C2, 'pso_all', state['pso_step']
            )
            state['velocities'] = velocities
            state['particles'] = positions
        else:
            # Different update: particles closer to the best one (larger cosine
            # similarity) form the worse group, the rest form the better group.
            distances = [
                cosine_similarity(particles[index], current)
                for index in range(len(particles))
            ]
            average = sum(distances[1:]) / (len(particles) - 1)
            better_indices = [index for index in range(len(particles)) if distances[index] <= average]
            worse_indices = [index for index in range(len(particles)) if distances[index] > average]
            if better_indices:
                velocities, positions = self.update_swarm(
                    [state['velocities'][index] for index in better_indices],
                    [state['particles'][index] for index in better_indices],
                    [state['pbest'][index] for index in better_indices],
                    state['gbest'], 2 * PSO_C1, PSO_C2, 'pso_better', state['pso_step']
                )
                for offset, index in enumerate(better_indices):
                    state['velocities'][index] = velocities[offset]
                    state['particles'][index] = positions[offset]
            if worse_indices:
                velocities, positions = self.update_swarm(
                    [state['velocities'][index] for index in worse_indices],
                    [state['particles'][index] for index in worse_indices],
                    [state['pbest'][index] for index in worse_indices],
                    state['gbest'], PSO_C1, 2 * PSO_C2, 'pso_worse', state['pso_step']
                )
                for offset, index in enumerate(worse_indices):
                    state['velocities'][index] = velocities[offset]
                    state['particles'][index] = positions[offset]
        state['pso_step'] = int(state['pso_step']) + 1
        self.refresh()
        self.checkpoints()
        self.save()
        if self.budget_hit():
            return


def new_model_state(model, baseline_aoet, baseline_moet_raw, baseline_moet):
    # New model state starts in the RF dataset stage and is fully JSON
    # serializable so it can be resumed from any checkpoint.
    return {
        'status': 'pending',
        'phase': 'train',
        'elapsed_seconds': 0,
        'baseline_aoet_ns': round_int(baseline_aoet),
        'baseline_moet_ns_raw': round_int(baseline_moet_raw),
        'baseline_moet_ns': round_int(baseline_moet),
        'train_vectors': [],
        'train_scores': [],
        'train_moet_speedups': [],
        'train_accuracies': [],
        'train_round': 0,
        'train_stage': 'first',
        'train_first_acc': None,
        'train_attempts': 0,
        'particles': [],
        'velocities': [],
        'pbest': [],
        'p_fit': [],
        'gbest': [],
        'gbest_fit': 0.0,
        'pso_step': 0,
        'all_candidates': [],
        'failures': 0,
        'duplicate_skips': 0,
        'reused_evaluations': 0,
        'best': None,
        'checkpoints': {},
    }


def ensure_state_fields(state):
    # Forward-compatible defaults for a resumed model file.
    state.setdefault('all_candidates', [])
    state.setdefault('train_moet_speedups', [])
    state.setdefault('train_accuracies', [])
    state.setdefault('train_round', 0)
    state.setdefault('train_stage', 'first')
    state.setdefault('train_first_acc', None)
    state.setdefault('train_attempts', 0)
    state.setdefault('particles', [])
    state.setdefault('velocities', [])
    state.setdefault('pbest', [])
    state.setdefault('p_fit', [])
    state.setdefault('gbest', [])
    state.setdefault('gbest_fit', 0.0)
    state.setdefault('pso_step', 0)
    state.setdefault('reused_evaluations', 0)


def validate_model_file(data, group, split_name, budget, checkpoints, model):
    # Refuse to mix compatible-looking runs with different settings.  The
    # method check keeps CFSCA states in the shared log directory from being
    # resumed as CompTuner states.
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
    if [float(x) for x in data.get('checkpoints_seconds', [])] != [float(x) for x in checkpoints]:
        raise SystemExit(f'{model}: checkpoints mismatch; use --restart')
    if not isinstance(data.get('state'), dict):
        raise SystemExit(f'{model}: missing model state; use --restart')


def main():
    parser = argparse.ArgumentParser(description='CompTuner compiler autotuning test')
    parser.add_argument('--group', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--data-root', default=None,
                        help='generated configuration root (default: HDRT_DATA_ROOT or ./config)')
    parser.add_argument('--budget', type=float, default=DEFAULT_BUDGET)
    parser.add_argument('--build-timeout', type=int, default=DEFAULT_BUILD_TIMEOUT)
    parser.add_argument('--run-timeout', type=int, default=DEFAULT_RUN_TIMEOUT)
    parser.add_argument('--model', type=str, default=None, help='run only this test model')
    parser.add_argument('--restart', action='store_true')
    args = parser.parse_args()

    # The selected group defines the models that are tested; CompTuner uses
    # each test model's own source code and random initialization.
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

    log_dir = TEST_DIR / 'logs' / str(args.group)
    if args.model:
        summary_path = TEST_DIR / f'CompuTuner_result_group_{args.group}_{args.model}.json'
    else:
        summary_path = TEST_DIR / f'CompuTuner_result_group_{args.group}.json'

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

    log_dir.mkdir(parents=True, exist_ok=True)

    result = {
        'version': RESULT_VERSION,
        'method': METHOD,
        'group': args.group,
        'split': split['name'],
        'split_seed': split['seed'],
        'test_models': test_models,
        'budget_per_model_seconds': args.budget,
        'checkpoints_seconds': DEFAULT_CHECKPOINTS,
        'params': {
            'method': METHOD,
            'cv_threshold': CV_THRESHOLD,
            'runs_per_candidate': RUNS,
            'train_runs': TRAIN_RUNS,
            'train_target': TRAIN_TARGET,
            'train_pool': TRAIN_POOL,
            'acc_threshold': ACC_THRESHOLD,
            'pso_w': PSO_W,
            'pso_c1': PSO_C1,
            'pso_c2': PSO_C2,
            'pso_vmin': PSO_VMIN,
            'pso_vmax': PSO_VMAX,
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
            ensure_state_fields(state)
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

    # Normal termination signals are converted into an exception so the outer
    # handler can stop the child process and persist a checkpoint.
    def interrupt_handler(signum, frame):
        raise KeyboardInterrupt

    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, interrupt_handler)

    try:
        for model in test_models:
            state = result['models'][model]
            if state.get('status') == 'completed':
                continue
            entry = manifest_by_model[model]
            state['status'] = 'running'
            ensure_state_fields(state)
            if state.get('phase') not in ('train', 'pso'):
                state['phase'] = 'train'
            current_runner = Runner(
                result, log_dir, summary_path, state, model, entry, flags, baselines[model][0],
                baselines[model][1], baselines[model][2], args, DEFAULT_SEED
            )
            print(f'[model] {model} start phase={state["phase"]} elapsed={state["elapsed_seconds"]:.3f}', flush=True)
            # Run the two CompTuner stages until this model's budget is exhausted.
            while state.get('status') != 'completed':
                if current_runner.budget_hit():
                    break
                if state['phase'] == 'train':
                    current_runner.run_train()
                elif state['phase'] == 'pso':
                    current_runner.run_pso()
                else:
                    current_runner.mark_complete()
                    break
            current_runner.save()
            candidates = state.get('all_candidates', [])
            valid_count = sum(1 for item in candidates if item.get('valid'))
            print(
                f'[model] {model} done status={state["status"]} '
                f'candidates={len(candidates)} valid={valid_count}',
                flush=True,
            )
            current_runner = None
    except KeyboardInterrupt:
        # Persist the in-flight model exactly where it stopped.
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
