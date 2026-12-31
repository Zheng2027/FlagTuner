"""Pure compiler-flag helpers shared by the tuning algorithms.

This module deliberately has no filesystem or data-directory dependencies so
that it can be imported by every algorithm regardless of where the user stores
the generated configuration.
"""

from __future__ import annotations

import inspect
import random
import re
import hashlib

FLAG_COUNT = 178
FIXED_FLAG_COUNT = 78


def flag_forms(flag):
    if flag.startswith('-fno-'):
        return flag, '-f' + flag[5:]
    if flag.startswith('-f'):
        return flag, '-fno-' + flag[2:]
    if flag.startswith('-mno-'):
        return flag, '-m' + flag[5:]
    if flag.startswith('-m'):
        return flag, '-mno-' + flag[2:]
    return flag, flag


def flags_to_string(vector, flags):
    if len(vector) != len(flags):
        raise RuntimeError(
            f'flag vector length {len(vector)} != flags length {len(flags)}'
        )
    parts = []
    for bit, flag in zip(vector, flags):
        positive, negative = flag_forms(flag)
        parts.append(positive if int(bit) else negative)
    return ' '.join(parts)


def normal_seq(seq):
    if '-fno-gcse ' in seq:
        seq = seq.replace('-fgcse-lm', '-fno-gcse-lm')
        seq = seq.replace('-fgcse-las', '-fno-gcse-las')
    if '-fno-reorder-blocks' in seq:
        seq = seq.replace('-ftracer', '-fno-tracer')
    if '-fno-ssa-phiopt' in seq:
        seq = seq.replace('-fhoist-adjacent-loads', '-fno-hoist-adjacent-loads')
    if '-fno-tree-pre' in seq and '-fno-code-hoisting' in seq:
        seq = seq.replace('-ftree-tail-merge', '-fno-tree-tail-merge')
        seq = seq.replace('-ftree-partial-pre', '-fno-tree-partial-pre')
    if '-fno-tree-ccp' in seq:
        seq = seq.replace('-ftree-bit-ccp', '-fno-tree-bit-ccp')
    if '-fno-tree-ccp' in seq and '-fno-ipa-cp' in seq:
        seq = seq.replace('-fipa-cp-clone', '-fno-ipa-cp-clone')
        seq = seq.replace('-fipa-vrp', '-fno-ipa-vrp')
        seq = seq.replace('-fipa-bit-cp', '-fno-ipa-bit-cp')
    if '-fno-inline ' in seq:
        seq = seq.replace('-fearly-inlining', '-fno-early-inlining')
        seq = seq.replace('-finline-functions ', '-fno-inline-functions ')
        seq = seq.replace('-finline-small-functions', '-fno-inline-small-functions')
        seq = seq.replace('-finline-functions-called-once', '-fno-inline-functions-called-once')
        seq = seq.replace('-findirect-inlining', '-fno-indirect-inlining')
        seq = seq.replace('-fpartial-inlining', '-fno-partial-inlining')
        seq = seq.replace('-finline-atomics', '-fno-inline-atomics')
    if '-fno-unroll-loops' in seq and '-fno-unroll-all-loops' in seq:
        seq = seq.replace('-fsplit-ivs-in-unroller', '-fno-split-ivs-in-unroller')
        seq = seq.replace('-fvariable-expansion-in-unroller', '-fno-variable-expansion-in-unroller')
    if '-funroll-all-loops' in seq:
        seq = seq.replace('-fno-unroll-loops', '-funroll-loops')
    if '-ffast-math' in seq:
        seq = seq.replace('-fmath-errno', '-fno-math-errno')
        seq = seq.replace('-fno-unsafe-math-optimizations', '-funsafe-math-optimizations')
        seq = seq.replace('-fno-finite-math-only', '-ffinite-math-only')
        seq = seq.replace('-frounding-math', '-fno-rounding-math')
    if '-fno-tree-loop-optimize' in seq:
        seq = seq.replace('-ftree-scev-cprop', '-fno-tree-scev-cprop')
        seq = seq.replace('-fsplit-loops', '-fno-split-loops')
        seq = seq.replace('-fversion-loops-for-strides', '-fno-version-loops-for-strides')
        seq = seq.replace('-floop-unroll-and-jam', '-fno-loop-unroll-and-jam')
        seq = seq.replace('-ftree-loop-distribution', '-fno-tree-loop-distribution')
        seq = seq.replace('-ftree-loop-distribute-patterns', '-fno-tree-loop-distribute-patterns')
        seq = seq.replace('-floop-interchange', '-fno-loop-interchange')
        seq = seq.replace('-ftree-loop-if-convert', '-fno-tree-loop-if-convert')
        seq = seq.replace('-fpredictive-commoning', '-fno-predictive-commoning')
        seq = seq.replace('-fprefetch-loop-arrays', '-fno-prefetch-loop-arrays')
        seq = seq.replace('-fivopts', '-fno-ivopts')
        seq = seq.replace('-fkeep-gc-roots-live', '-fno-keep-gc-roots-live')
        seq = seq.replace('-fgraphite', '-fno-graphite')
        seq = seq.replace('-fgraphite-identity', '-fno-graphite-identity')
        seq = seq.replace('-floop-parallelize-all', '-fno-loop-parallelize-all')
        seq = seq.replace('-floop-nest-optimize', '-fno-loop-nest-optimize')
    if '-fno-schedule-insns ' in seq:
        seq = seq.replace('-fselective-scheduling ', '-fno-selective-scheduling ')
    if '-fno-schedule-insns2' in seq:
        seq = seq.replace('-fselective-scheduling2', '-fno-selective-scheduling2')
        seq = seq.replace('-fsched2-use-superblocks', '-fno-sched2-use-superblocks')
    if '-fno-selective-scheduling ' in seq and '-fno-selective-scheduling2' in seq:
        seq = seq.replace('-fsel-sched-pipelining ', '-fno-sel-sched-pipelining ')
    if '-fno-sel-sched-pipelining ' in seq:
        seq = seq.replace('-fsel-sched-pipelining-outer-loops', '-fno-sel-sched-pipelining-outer-loops')
    if '-fno-schedule-insns ' in seq:
        seq = seq.replace('-fsched-spec-load ', '-fno-sched-spec-load ')
    if '-fno-sched-spec-load' in seq:
        seq = seq.replace('-fsched-spec-load-dangerous', '-fno-sched-spec-load-dangerous')
    if '-fno-live-range-shrinkage' in seq:
        if '-fno-schedule-insns ' in seq or '-fselective-scheduling ' in seq:
            if '-fno-schedule-insns2' in seq or '-fselective-scheduling2' in seq:
                seq = seq.replace('-fsched-spec ', '-fno-sched-spec ')
                seq = seq.replace('-fsched-critical-path-heuristic', '-fno-sched-critical-path-heuristic')
                seq = seq.replace('-fsched-dep-count-heuristic', '-fno-sched-dep-count-heuristic')
                seq = seq.replace('-fsched-group-heuristic', '-fno-sched-group-heuristic')
                seq = seq.replace('-fsched-rank-heuristic', '-fno-sched-rank-heuristic')
                seq = seq.replace('-fsched-last-insn-heuristic', '-fno-sched-last-insn-heuristic')
            elif '-fsched2-use-superblocks' in seq:
                seq = seq.replace('-fsched-spec ', '-fno-sched-spec ')
        if '-fno-schedule-insns ' in seq:
            if '-fno-schedule-insns2 ' in seq or (
                '-fno-selective-scheduling2' in seq and '-fsched2-use-superblocks' in seq
            ):
                seq = seq.replace('-fsched-interblock', '-fno-sched-interblock')
    if '-fno-schedule-insns ' in seq:
        seq = seq.replace('-fsched-pressure ', '-fno-sched-pressure ')
    elif '-fselective-scheduling ' in seq and '-flive-range-shrinkage' in seq:
        seq = seq.replace('-fsched-pressure ', '-fno-sched-pressure ')
    if '-fno-schedule-insns2' in seq or '-fselective-scheduling2' in seq:
        seq = seq.replace('-fsched-stalled-insns ', '-fno-sched-stalled-insns ')
    return seq


def normal_seq_flag_sets(flags):
    source = inspect.getsource(normal_seq)
    tokens = set(re.findall(r'-[A-Za-z][A-Za-z0-9_-]*', source))
    bases = set()
    for token in tokens:
        if token.startswith('-fno-'):
            base = '-f' + token[5:]
        elif token.startswith('-mno-'):
            base = '-m' + token[5:]
        else:
            base = token
        bases.add(base)
    flag_set = set(flags)
    return sorted(bases & flag_set), sorted(bases - flag_set)


def sequence_to_vector(seq, flags):
    tokens = set(seq.split())
    vector = []
    for flag in flags:
        positive, negative = flag_forms(flag)
        if positive in tokens:
            vector.append(1)
        elif negative in tokens:
            vector.append(0)
        else:
            raise RuntimeError(f'normal_seq output lost flag {flag!r}')
    return vector


def normalize_vector(vector, flags):
    current = [int(bit) for bit in vector]
    for _ in range(5):
        normalized = normal_seq(flags_to_string(current, flags))
        next_vector = sequence_to_vector(normalized, flags)
        if next_vector == current:
            return next_vector
        current = next_vector
    raise RuntimeError('normal_seq did not converge after 5 passes')


def generate_vectors(model, flags, count, seed_base=0):
    seed_text = f'{model}:{seed_base}'
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'big')
    rng = random.Random(seed)
    rows = []
    seen = set()
    attempts = 0
    first_on_counts = []
    max_attempts = max(count * 100000, 1000000)
    while len(rows) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f'too many attempts generating {model}: {len(rows)}/{count}')
        vector = [1] * FIXED_FLAG_COUNT + [
            rng.randrange(2) for _ in range(FLAG_COUNT - FIXED_FLAG_COUNT)
        ]
        vector = normalize_vector(vector, flags)
        key = tuple(vector)
        if key in seen:
            continue
        seen.add(key)
        rows.append(vector)
        first_on_counts.append(sum(vector[:FIXED_FLAG_COUNT]))
    return rows, seed, attempts, first_on_counts
