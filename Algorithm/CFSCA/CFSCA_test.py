#!/usr/bin/env python3
"""CFSCA compiler-flag tuning test for one train/test split group.

The implementation keeps the original CFSCA flow:
static related-flag extraction -> initial RandomForest training -> EI sampling
-> critical-flag voting -> critical-bit guided search.

The test harness provides per-model time budget, checkpoints, resumable JSON
results, duplicate skipping, and fixed output files.  Every evaluated candidate is recorded in
``all_candidates``; MOET/AOET/CV no longer decide whether a candidate is kept.
Every valid measured candidate enters the RF training set; an extra
distribution sample is drawn when prediction error exceeds 0.05.
"""
import argparse
import itertools
import json
import random
import re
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

# CFSCA uses all 178 flags directly; the first 78 bits are not forced on and
# normal_seq is not applied.
FLAG_COUNT = 178
RESULT_VERSION = 0
METHOD = 'CFSCA'

# CV values are still measured and recorded, but they no longer filter out a
# candidate.
CV_THRESHOLD = 0.09
RUNS = 5

# Initial RF training follows the reference CFSCA stage.  Build/run failures
# are recorded once and never retried.  Every valid measured candidate enters
# the RF training set; an extra sample is drawn when prediction error > 0.05.
TRAIN_TARGET = 11
TRAIN_ACC_THRESHOLD = 0.05
TRAIN_POOL = 30000

# Critical-stage candidate pool and top critical-flag count.
CRITICAL_TOP = 10
CRITICAL_POOL = 30000

# Final guided-search candidate pool.
SEARCH_POOL = 40960
DEFAULT_BUDGET = 5000.0
DEFAULT_CHECKPOINTS = [1250.0, 2500.0, 5000.0]
DEFAULT_SEED = 456
DEFAULT_BUILD_TIMEOUT = 300
DEFAULT_RUN_TIMEOUT = 5

# Generated runtime files excluded when building model source text.
RUNTIME_C_FILES = {'ert_main.c', 'rt_nonfinite.c', 'rtGetInf.c', 'rtGetNaN.c'}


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
        'best': dict(state['best']) if state.get('best') is not None else None,
    }


def dumps_selective(obj, level=0, key=None):
    # Objects are indented one field per line; ordinary lists stay inline.
    # Candidate lists are the exception: one compact record per line.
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
        for vector in state.get('train_vectors', []):
            self.seen.add(hash_vector(vector))
        for item in state.get('all_candidates', []):
            vector = [int(bit) for bit in item.get('vector', '')]
            if len(vector) == FLAG_COUNT:
                self.seen.add(hash_vector(vector))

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

    def evaluate(self, vector, phase):
        # One build and five runs per candidate.  There are no retries and no
        # MOET/AOET/CV rejection: every attempt is recorded.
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

    def append_train_sample(self, vector, speedup):
        self.state['train_vectors'].append([int(bit) for bit in vector])
        self.state['train_scores'].append(float(speedup))

    def cached_valid_speedup(self, vector):
        key = bit_string(vector)
        for item in reversed(self.state.get('all_candidates', [])):
            if item.get('vector') != key:
                continue
            if item.get('valid') and item.get('aoet_speedup') is not None:
                return float(item['aoet_speedup'])
        return None

    def evaluate_training(self, vector, allow_duplicate_train=False):
        # Every valid measured candidate enters the RF dataset, matching the
        # reference CFSCA.  Failed candidates are recorded but have no label.
        digest = hash_vector(vector)
        if digest in self.seen:
            self.state['duplicate_skips'] += 1
            if allow_duplicate_train:
                speedup = self.cached_valid_speedup(vector)
                if speedup is not None:
                    self.append_train_sample(vector, speedup)
                self.refresh()
                self.checkpoints()
                self.save()
            return None
        result = self.evaluate(vector, 't')
        self.seen.add(digest)
        trained = None
        if result is not None and result.get('valid'):
            speedup = result.get('aoet_speedup')
            if speedup is not None:
                self.append_train_sample(vector, speedup)
                trained = result
        self.refresh()
        self.checkpoints()
        self.save()
        return trained

    def evaluate_search(self, vector):
        # Search uses the same single-attempt evaluation; all measurements are
        # already recorded in all_candidates by evaluate().
        digest = hash_vector(vector)
        if digest in self.seen:
            self.state['duplicate_skips'] += 1
            return False
        result = self.evaluate(vector, 's')
        self.seen.add(digest)
        self.refresh()
        self.checkpoints()
        self.save()
        return result is not None and result.get('valid')

    def make_rng(self, label, counter):
        # Deterministic per-phase seeds make interrupted runs reproducible.
        return random.Random(f'{self.seed}:{self.model}:{label}:{counter}')

    def random_vector(self, label, counter):
        rng = self.make_rng(label, counter)
        value = rng.getrandbits(FLAG_COUNT)
        return [int((value >> index) & 1) for index in range(FLAG_COUNT)]

    def make_pool(self, count, label, counter, critical=None):
        # Construct the search pool used by the CFSCA search stage:
        # generate unique random vectors first, then overwrite the critical
        # bits in a 1024-pattern x 40-copy block layout.  Duplicates created by
        # overwriting the critical bits are intentionally kept.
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
        if critical:
            permutations = list(itertools.product([0, 1], repeat=len(critical)))
            block = len(permutations)
            for pattern_index, pattern in enumerate(permutations):
                for bit_index, flag_index in enumerate(critical):
                    for offset in range(0, count, block):
                        position = pattern_index + offset
                        if position >= count:
                            break
                        pool[position][flag_index] = int(pattern[bit_index])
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
        # Forest mean prediction is used to rank candidate pools.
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
        for index in np.argsort(-scores):
            vector = pool[index].tolist()
            if hash_vector(vector) not in self.seen:
                return vector
        return None

    def pick_by_distribution(self, pool, scores, counter):
        # selectByDistribution: probabilities are proportional to the distance
        # from the best EI, matching the CFSCA training branch.  The
        # duplicate check follows the reference and only excludes candidates
        # already present in the RF training set (inital_indep).
        diffs = np.abs(scores - float(np.max(scores)))
        total = float(diffs.sum())
        if total <= 0.0:
            probabilities = np.full(len(scores), 1.0 / len(scores))
        else:
            probabilities = diffs / total
        cumulative = np.cumsum(probabilities)
        rng = self.make_rng('train_dist', counter)
        training_seen = {hash_vector(vector) for vector in self.state.get('train_vectors', [])}
        for _ in range(len(scores)):
            draw = rng.random()
            index = int(np.searchsorted(cumulative, draw, side='right'))
            if index >= len(scores):
                index = len(scores) - 1
            vector = pool[index].tolist()
            if hash_vector(vector) not in training_seen:
                return vector
        for index in range(len(scores)):
            vector = pool[index].tolist()
            if hash_vector(vector) not in training_seen:
                return vector
        return None

    def run_train(self):
        # Stage 1: CFSCA training.  Start with two random samples,
        # then add EI-selected samples until rec_size reaches 11; when the
        # prediction error exceeds 0.05, add one extra distribution sample.
        state = self.state
        state.setdefault('train_stage', 'first')
        state.setdefault('train_round', 0)
        state.setdefault('train_accuracies', [])
        while True:
            if self.budget_hit():
                return
            if len(state['train_vectors']) >= TRAIN_TARGET and state.get('train_stage') != 'dist':
                break
            if len(state['train_vectors']) < 2:
                vector = self.random_vector('train_init', state['train_attempts'])
                state['train_attempts'] += 1
                self.evaluate_training(vector)
                continue
            if state.get('train_stage') == 'dist':
                # The reference selects the extra sample with the model fitted
                # before this round's first sample.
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
            predicted = self.predict_one(model, chosen)
            result = self.evaluate_training(chosen)
            state['train_attempts'] += 1
            if result is None:
                state['train_round'] += 1
                if self.budget_hit():
                    return
                continue
            speedup = float(result['aoet_speedup'])
            accuracy = abs(speedup - predicted) / speedup if speedup else 0.0
            state['train_accuracies'].append(float(accuracy))
            if accuracy > TRAIN_ACC_THRESHOLD:
                state['train_stage'] = 'dist'
            else:
                state['train_round'] += 1
            self.refresh()
            self.checkpoints()
            self.save()
            if self.budget_hit():
                return
        if len(state['train_vectors']) >= TRAIN_TARGET:
            state['phase'] = 'critical'
            state['critical_seed'] = state.get('critical_seed') or f'{self.seed}:{self.model}'
            state['critical_index'] = 0
            state['critical_pos'] = []
            state['critical_initial_done'] = False
            state['critical_base_pred'] = None
            self.save()

    def run_critical(self):
        # Stage 2: CFSCA critical-flag voting.  candidate_per is computed once from
        # the initial model; each related flag flips the pool, evaluates the
        # best flipped prediction, and votes against that fixed baseline.
        state = self.state
        state.setdefault('critical_base_pred', None)
        related = state['related_flags']
        if not related:
            state['critical_flags'] = []
            state['phase'] = 'search'
            self.save()
            return
        if not state['critical_pos']:
            state['critical_pos'] = [0] * len(related)
        pool = self.make_pool(CRITICAL_POOL, 'critical_pool', state['critical_seed'])
        if not state.get('critical_initial_done'):
            if self.budget_hit():
                return
            model = self.train_model()
            predictions = self.mean_predict(model, pool)
            state['critical_base_pred'] = [float(value) for value in predictions]
            best_index = int(np.argmax(predictions))
            vector = pool[best_index].tolist()
            self.evaluate_training(vector, allow_duplicate_train=True)
            state['critical_initial_done'] = True
            self.save()
            if self.budget_hit():
                return
        if state.get('critical_base_pred') is None:
            model = self.train_model()
            state['critical_base_pred'] = [float(value) for value in self.mean_predict(model, pool)]
        base_pred = np.asarray(state['critical_base_pred'], dtype=np.float64)
        while state['critical_index'] < len(related):
            if self.budget_hit():
                return
            flag_index = related[state['critical_index']]
            model = self.train_model()
            flipped = pool.copy()
            flipped[:, flag_index] = 1 - flipped[:, flag_index]
            # Predictions for the vote are made before appending this flag's
            # new best candidate, matching the reference order.
            flip_pred = self.mean_predict(model, flipped)
            best_index = int(np.argmax(flip_pred))
            vector = flipped[best_index].tolist()
            self.evaluate_training(vector, allow_duplicate_train=True)
            for index in range(len(pool)):
                bit = int(flipped[index, flag_index])
                if (base_pred[index] > flip_pred[index] and bit == 1) or (base_pred[index] < flip_pred[index] and bit == 0):
                    state['critical_pos'][state['critical_index']] -= 1
                else:
                    state['critical_pos'][state['critical_index']] += 1
            state['critical_index'] += 1
            self.save()
            if self.budget_hit():
                return
        order = sorted(range(len(related)), key=lambda index: state['critical_pos'][index], reverse=True)
        state['critical_flags'] = [related[index] for index in order[:min(CRITICAL_TOP, len(related))]]
        state['phase'] = 'search'
        self.save()

    def run_search(self):
        # Stage 3: enumerate all critical-bit patterns, rank the pool with the
        # fixed RF from the critical stage, and evaluate the best candidate
        # once per iteration.  Search results do not retrain the model.
        state = self.state
        if len(state['train_vectors']) < 2:
            self.mark_complete()
            return
        if self.budget_hit():
            return
        if not hasattr(self, '_search_model'):
            self._search_model = self.train_model()
        model = self._search_model
        pool = self.make_pool(SEARCH_POOL, 'search_pool', state['search_iteration'], state['critical_flags'])
        predictions = self.mean_predict(model, pool)
        order = np.argsort(-predictions)
        for index in order:
            vector = pool[index].tolist()
            if hash_vector(vector) in self.seen:
                state['duplicate_skips'] += 1
                continue
            self.evaluate_search(vector)
            break
        state['search_iteration'] += 1
        self.save()
        if self.budget_hit():
            return




# ---------------------------------------------------------------------------
# Static related-flag extraction
# ---------------------------------------------------------------------------

loop_flags = ['-floop-interchange', '-floop-unroll-and-jam', '-fpeel-loops', '-fsplit-loops',
              '-funswitch-loops', '-fmove-loop-invariants', '-ftree-loop-distribute-patterns',
              '-ftree-loop-distribution', '-ftree-loop-im', '-ftree-loop-optimize', '-ftree-loop-vectorize',
              '-fversion-loops-for-strides', '-fsplit-paths']
branch_flags = ['-fthread-jumps', '-fif-conversion', '-fif-conversion2', '-fhoist-adjacent-loads',
                  '-fprintf-return-value', '-ftree-tail-merge', '-fguess-branch-probability', '-fcse-follow-jumps',
                  '-ftree-dominator-opts', '-freorder-blocks', '-freorder-blocks-and-partition','-ftree-ch']
function_flags = ['-fipa-sra', '-ftree-pta', '-ftree-builtin-call-dce', '-fshrink-wrap',
                  '-freorder-functions', '-fcaller-saves', '-fdefer-pop', '-fdevirtualize',
                  '-fdevirtualize-speculatively', '-ffunction-cse', '-findirect-inlining',
                  '-finline-functions', '-finline-functions-called-once', '-finline-small-functions',
                  '-fipa-cp-clone', '-fipa-icf-functions', '-fipa-modref', '-fipa-profile', '-fipa-pure-const',
                  '-fipa-ra', '-fpartial-inlining']
static_variable_flags = ['-fipa-reference', '-fipa-reference-addressable', '-ftoplevel-reorder', 
                         '-fipa-icf-variables', '-ftree-bit-ccp', '-ftree-ccp', '-ftree-coalesce-vars']
pointer_flags = ['-fisolate-erroneous-paths-dereference', '-fomit-frame-pointer', '-ftree-vrp']
string_flags = ['-foptimize-strlen']
float_flags = ['-fsigned-zeros']


def contain_loop(code):
    """
    loop
    """
    for_loop_pattern = r"for\s*\(([^)]+)\)\s*{?"
    while_loop_pattern = r"while\s*\(([^)]+)\)\s*{?"
    do_while_loop_pattern = r"do\s*{?[^}]*}\s*while\s*\(([^)]+)\)"
    for_loops = re.findall(for_loop_pattern, code)
    while_loops = re.findall(while_loop_pattern, code)
    do_while_loops = re.findall(do_while_loop_pattern, code)
    matches = for_loops + while_loops + do_while_loops
    matches = list(set(matches))
    if len(matches) > 0:
        return True
    else:
        return False

def contain_branch(code):
    """
    branch
    """
    pattern = r'if\s*\(.*?\)|else\s*if\s*\(.*?\)|else|switch\s*\(.*?\)'
    matches = re.findall(pattern, code)
    matches = list(set(matches))
    if len(matches) > 0:
        return True
    else:
        return False

def contain_function(code):
    """
    call and declaration
    """
    function_call_pattern = r'\b\w+\s*\([^)]*\)'
    function_declaration_pattern = r'\b\w+\s+\w+\s*\([^)]*\)'
    function_calls = re.findall(function_call_pattern, code)
    function_declarations = re.findall(function_declaration_pattern, code)
    function_calls_names = set([re.match(r'\b\w+', call).group() for call in function_calls])
    function_declarations_names = set([re.match(r'\b\w+\s+(\w+)', decl).group(1) for decl in function_declarations])
    matched_functions = function_calls_names.intersection(function_declarations_names)
    if 'main' in matched_functions:
        matched_functions.remove('main')
    if 'int' in matched_functions:
        matched_functions.remove('int')
    if 'float' in matched_functions:
        matched_functions.remove('float')
    if 'double' in matched_functions:
        matched_functions.remove('double')
    if 'string' in matched_functions:
        matched_functions.remove('string')
    if 'long' in matched_functions:
        matched_functions.remove('long')
    return list(matched_functions)

def contain_static_variable(code):
    """
    static variable
    """
    pattern = r'\bstatic\s+\w+\s+\w+\s*=?\s*[^;]*'
    matches = re.findall(pattern, code)
    if len(matches) > 0:
        return True
    else:
        return False

def contain_pointer(code):
    """
    pointer
    """
    pattern = r'\b([_a-zA-Z][_a-zA-Z0-9]*\s+\*+\s*[_a-zA-Z][_a-zA-Z0-9]*\s*);'
    # pattern = r"\b\w+\s+\*\w+;|\b\w+\s*=\s*(&\w+|\w+);|\*\w+\s*=\s*\d+;|\b\w+->\w+\s*=\s*\w+;"
    matches = re.findall(pattern, code)
    matches = list(set(matches))
    if len(matches) > 0:
        return True
    else:
        return False

def contain_string(code):
    """
    string function
    """
    pattern = r'\b(str(?:len|cpy|ncpy|cat|ncat|cmp|ncmp|chr|rchr|str|tok|dup|ncpy))\b'
    matches = re.findall(pattern, code)
    if len(matches) > 0:
        return True
    else:
        return False

def contain_float_calculation(code):
    float_pattern = r'[-+]?[0-9]*\.[0-9]+([eE][-+]?[0-9]+)?'
    matches = re.findall(float_pattern, code)

def remove_commentsandinclude_from_c_code(c_code):
    """
    obtian pure code
    """
    # /**/
    c_code = re.sub(r'/\*.*?\*/', '', c_code, flags=re.DOTALL)
    # //
    c_code = re.sub(r'//.*', '', c_code)
    # /*
    c_code = re.sub(r'".*?"', lambda x: x.group(0) if '/*' not in x.group(0) else '', c_code)
    # include
    c_code = re.sub(r'#include\s*<.*?>', '', c_code)
    c_code = re.sub(r'#include\s*".*?"', '', c_code)
    return "\n".join([line for line in c_code.split('\n') if line.strip() != ''])


def get_related_flags(code, all_flags):
    """
    obtain the potential related flags
    """
    related_idx = []
    related_flags = []
    code_without_comment = remove_commentsandinclude_from_c_code(code)
    if contain_loop(code_without_comment):
        related_flags = related_flags + loop_flags
    if contain_branch(code_without_comment):
        related_flags = related_flags + branch_flags
    if contain_function(code_without_comment):
        related_flags = related_flags + function_flags
    if contain_static_variable(code_without_comment):
        related_flags = related_flags + static_variable_flags
    if contain_pointer(code_without_comment):
        related_flags = related_flags + pointer_flags
    if contain_string(code_without_comment):
        related_flags = related_flags + string_flags
    if contain_float_calculation(code_without_comment):
        related_flags = related_flags + float_flags
    
    for flag in related_flags:
        if flag in all_flags:
            position = all_flags.index(flag)
            related_idx.append(position)
        
    return sorted(related_idx)


def obtain_model_c_code(rtw):
    # Use only direct .c files in the rtw directory and skip generated runtime
    # files such as ert_main.c.
    folder = Path(rtw)
    sources = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix == '.c' and path.name not in RUNTIME_C_FILES
    )
    return '\n'.join(path.read_text(encoding='utf-8') for path in sources)


def compute_related(entry, flags):
    # Return related-flag indices in the original 178-flag space.  Missing flags
    # are silently ignored.
    code = obtain_model_c_code(entry['rtw_dir'])
    return get_related_flags(code, flags)


def new_model_state(model, baseline_aoet, baseline_moet_raw, baseline_moet):
    # New model state starts in the static-analysis phase and is fully JSON
    # serializable so it can be resumed from any checkpoint.
    return {
        'status': 'pending',
        'phase': 'init',
        'elapsed_seconds': 0,
        'baseline_aoet_ns': round_int(baseline_aoet),
        'baseline_moet_ns_raw': round_int(baseline_moet_raw),
        'baseline_moet_ns': round_int(baseline_moet),
        'related_flags': [],
        'critical_flags': [],
        'critical_seed': None,
        'critical_index': 0,
        'critical_pos': [],
        'critical_initial_done': False,
        'train_vectors': [],
        'train_scores': [],
        'train_attempts': 0,
        'train_stage': 'first',
        'train_round': 0,
        'train_accuracies': [],
        'critical_base_pred': None,
        'search_iteration': 0,
        'all_candidates': [],
        'failures': 0,
        'duplicate_skips': 0,
        'best': None,
        'checkpoints': {},
    }


def validate_model_file(data, group, split_name, budget, checkpoints, model):
    # Refuse to mix compatible-looking runs with different settings.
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

    # The selected group defines the models that are tested; CFSCA itself uses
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
        summary_path = TEST_DIR / f'CFSCA_result_group_{args.group}_{args.model}.json'
    else:
        summary_path = TEST_DIR / f'CFSCA_result_group_{args.group}.json'

    if args.restart:
        shutil.rmtree(log_dir, ignore_errors=True)
        summary_path.unlink(missing_ok=True)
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
            'cv_threshold': CV_THRESHOLD,
            'runs_per_candidate': RUNS,
            'train_target': TRAIN_TARGET,
            'train_acc_threshold': TRAIN_ACC_THRESHOLD,
            'critical_top': CRITICAL_TOP,
            'train_pool': TRAIN_POOL,
            'critical_pool': CRITICAL_POOL,
            'search_pool': SEARCH_POOL,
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
            state.pop('candidate_results', None)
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
            state.pop('candidate_results', None)
            if state.get('phase') not in ('init', 'train', 'critical', 'search'):
                state['phase'] = 'init'
            current_runner = Runner(
                result, log_dir, summary_path, state, model, entry, flags, baselines[model][0],
                baselines[model][1], baselines[model][2], args, DEFAULT_SEED
            )
            print(f'[model] {model} start phase={state["phase"]} elapsed={state["elapsed_seconds"]:.3f}', flush=True)
            # Run the three CFSCA stages until this model's budget is exhausted.
            while state.get('status') != 'completed':
                if current_runner.budget_hit():
                    break
                if state['phase'] == 'init':
                    state['related_flags'] = compute_related(entry, flags)
                    state['phase'] = 'train'
                    current_runner.save()
                elif state['phase'] == 'train':
                    current_runner.run_train()
                elif state['phase'] == 'critical':
                    current_runner.run_critical()
                elif state['phase'] == 'search':
                    current_runner.run_search()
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
