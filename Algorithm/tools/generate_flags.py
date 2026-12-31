#!/usr/bin/env python3
"""Generate the 178-entry compiler flag list used by the tuning algorithms."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ALGORITHM_ROOT))
import config  # noqa: E402

DEFAULT_FLAGS = [
    '-faggressive-loop-optimizations', '-fauto-inc-dec', '-fbit-tests', '-fbranch-count-reg',
    '-fcombine-stack-adjustments', '-fcompare-elim', '-fcprop-registers', '-fdce', '-fdefer-pop',
    '-fdse', '-fearly-inlining', '-fforward-propagate', '-ffunction-cse', '-fgcse-lm',
    '-fguess-branch-probability', '-fif-conversion', '-fif-conversion2', '-finline',
    '-finline-functions-called-once', '-fipa-modref', '-fipa-profile', '-fipa-pure-const',
    '-fipa-reference', '-fipa-reference-addressable', '-fipa-stack-alignment',
    '-fipa-strict-aliasing', '-fira-hoist-pressure', '-fira-share-save-slots',
    '-fira-share-spill-slots', '-fivopts', '-fjump-tables', '-fmath-errno',
    '-fmove-loop-invariants', '-fmove-loop-stores', '-fno-inline-stringops',
    '-fomit-frame-pointer', '-fpeephole', '-freorder-blocks', '-fsched-critical-path-heuristic',
    '-fsched-dep-count-heuristic', '-fsched-group-heuristic', '-fsched-interblock',
    '-fsched-last-insn-heuristic', '-fsched-rank-heuristic', '-fsched-spec',
    '-fsched-spec-insn-heuristic', '-fsched-stalled-insns-dep', '-fschedule-fusion',
    '-fsemantic-interposition', '-fshrink-wrap', '-fshrink-wrap-separate',
    '-fsplit-ivs-in-unroller', '-fsplit-wide-types', '-fssa-backprop', '-fssa-phiopt',
    '-fthread-jumps', '-ftree-bit-ccp', '-ftree-builtin-call-dce', '-ftree-ccp', '-ftree-ch',
    '-ftree-coalesce-vars', '-ftree-copy-prop', '-ftree-dce', '-ftree-dominator-opts',
    '-ftree-dse', '-ftree-forwprop', '-ftree-fre', '-ftree-loop-im', '-ftree-loop-ivcanon',
    '-ftree-loop-optimize', '-ftree-phiprop', '-ftree-pta', '-ftree-reassoc',
    '-ftree-scev-cprop', '-ftree-sink', '-ftree-slsr', '-ftree-sra', '-ftree-ter',
    '-falign-functions', '-falign-jumps', '-falign-labels', '-falign-loops', '-fcaller-saves',
    '-fcode-hoisting', '-fcrossjumping', '-fcse-follow-jumps', '-fexpensive-optimizations',
    '-fext-dce', '-fgcse', '-fhoist-adjacent-loads', '-findirect-inlining', '-finline-functions',
    '-finline-small-functions', '-fipa-bit-cp', '-fipa-cp', '-fipa-icf', '-fipa-icf-functions',
    '-fipa-icf-variables', '-fipa-ra', '-fipa-sra', '-fipa-vrp',
    '-fisolate-erroneous-paths-dereference', '-flate-combine-instructions', '-flra-remat',
    '-foptimize-sibling-calls', '-fpartial-inlining', '-fpeephole2', '-free',
    '-freorder-blocks-and-partition', '-freorder-functions', '-frerun-cse-after-loop',
    '-fschedule-insns2', '-fstore-merging', '-fstrict-aliasing',
    '-ftree-loop-distribute-patterns', '-ftree-loop-vectorize', '-ftree-pre',
    '-ftree-slp-vectorize', '-ftree-switch-conversion', '-ftree-tail-merge', '-ftree-vrp',
    '-funroll-loops', '-fallow-store-data-races', '-favoid-store-forwarding', '-fconserve-stack',
    '-ffinite-loops', '-ffinite-math-only', '-ffloat-store', '-fgcse-after-reload', '-fgcse-las',
    '-fgcse-sm', '-fgraphite', '-fgraphite-identity', '-fipa-cp-clone', '-fipa-pta',
    '-fipa-reorder-for-locality', '-fira-loop-pressure',
    '-fisolate-erroneous-paths-attribute', '-flimit-function-alignment',
    '-flive-range-shrinkage', '-floop-interchange', '-floop-nest-optimize',
    '-floop-parallelize-all', '-floop-unroll-and-jam', '-fmodulo-sched',
    '-fmodulo-sched-allow-regmoves', '-fpcc-struct-return', '-fpeel-loops',
    '-fpredictive-commoning', '-freciprocal-math', '-frename-registers',
    '-freschedule-modulo-scheduled-loops', '-fsched2-use-superblocks', '-fsched-pressure',
    '-fsched-spec-load', '-fsched-spec-load-dangerous', '-fsched-stalled-insns',
    '-fschedule-insns', '-fselective-scheduling', '-fselective-scheduling2',
    '-fsel-sched-pipelining', '-fsel-sched-pipelining-outer-loops', '-fsignaling-nans',
    '-fsingle-precision-constant', '-fsplit-loops', '-fsplit-paths', '-fsplit-wide-types-early',
    '-ftracer', '-ftree-cselim', '-ftree-loop-distribution', '-ftree-partial-pre',
    '-ftree-vectorize', '-funroll-all-loops', '-funswitch-loops',
    '-fvariable-expansion-in-unroller', '-fversion-loops-for-strides', '-fweb', '-fwrapv',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None,
                        help='generated configuration root (default: HDRT_DATA_ROOT or ./config)')
    parser.add_argument('--output', default=None,
                        help='output flag file (default: <data-root>/inputs/tuning_flags.txt)')
    parser.add_argument('--from-file', default=None,
                        help='use flags from an existing file instead of the built-in list')
    args = parser.parse_args()

    data_root = config.resolve_data_root(args.data_root)
    output = Path(args.output) if args.output else data_root / 'inputs' / 'tuning_flags.txt'
    flags = list(DEFAULT_FLAGS)
    if args.from_file:
        flags = [line.strip() for line in Path(args.from_file).read_text().splitlines() if line.strip()]
    if len(flags) != 178 or len(set(flags)) != 178:
        raise SystemExit(f'expected 178 unique flags, found {len(flags)}')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(flags) + '\n')
    print(f'wrote {len(flags)} flags to {output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
