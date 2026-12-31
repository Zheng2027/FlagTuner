#!/usr/bin/env python3
"""Scan generated *_xert_rtw directories and write manifest.json."""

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


def parse_run_sh(path):
    text = Path(path).read_text(encoding='utf-8', errors='replace') if Path(path).is_file() else ''
    match = re.search(r'sudo\s+\.\./([^\s]+)\s+(\d+)\s+(\d+)', text)
    if match:
        return match.group(1), int(match.group(2)), int(match.group(3)), 'sudo_inline'
    match = re.search(r'\.\./([^\s]+)\s+(\d+)\s+(\d+)', text)
    if match:
        return match.group(1), int(match.group(2)), int(match.group(3)), 'plain_inline'
    return None, None, None, 'unknown'


def discover(projects_root, models=None):
    projects_root = Path(projects_root).resolve()
    if not projects_root.is_dir():
        raise SystemExit(f'projects root not found: {projects_root}')
    wanted = set(models) if models else None
    found = {}
    for rtw in sorted(projects_root.rglob('*_xert_rtw')):
        if not rtw.is_dir():
            continue
        model = rtw.name[: -len('_xert_rtw')]
        if wanted is not None and model not in wanted:
            continue
        if model in found:
            raise SystemExit(f'duplicate rtw directory for {model}: {found[model]} and {rtw}')
        mk_files = sorted(rtw.glob('*.mk'))
        if len(mk_files) != 1:
            raise SystemExit(f'{rtw}: expected exactly one .mk, found {[p.name for p in mk_files]}')
        make_sh = rtw / 'make.sh'
        run_sh = rtw / 'run.sh'
        if not make_sh.is_file() or not run_sh.is_file():
            raise SystemExit(f'{rtw}: make.sh and run.sh are required')
        mk = mk_files[0]
        mk_text = mk.read_text(encoding='utf-8', errors='replace')
        binary, core, iterations, style = parse_run_sh(run_sh)
        found[model] = {
            'model': model,
            'rtw_dir': str(rtw.resolve()),
            'mk': str(mk.resolve()),
            'mk_name': mk.name,
            'mk_sha256': common.file_sha256(mk),
            'make_sh': str(make_sh.resolve()),
            'make_sh_sha256': common.file_sha256(make_sh),
            'run_sh': str(run_sh.resolve()),
            'run_sh_sha256': common.file_sha256(run_sh),
            'run_binary': binary,
            'run_core': core,
            'run_iterations': iterations,
            'run_style': style,
            'has_o2': bool(re.search(r'(?<!\S)-O2(?!\S)', mk_text)),
            'task_isolation_count': mk_text.count('-DTASK_ISOLATION'),
        }
    if wanted is not None:
        missing = sorted(wanted - set(found))
        if missing:
            raise SystemExit(f'missing rtw directories for models: {missing}')
    if not found:
        raise SystemExit(f'no *_xert_rtw directories found below {projects_root}')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--projects-root', default=None,
                        help='root containing the generated <model>_xert_rtw directories')
    parser.add_argument('--output', default=None,
                        help='output file (default: <data-root>/manifest.json)')
    parser.add_argument('--models-file', default=None)
    parser.add_argument('--splits-file', default=None,
                        help='optional train_test_splits.json used to record model groups')
    args = parser.parse_args()

    data_root = config.resolve_data_root(args.data_root)
    if not args.projects_root:
        raise SystemExit('--projects-root is required')
    output = Path(args.output) if args.output else data_root / 'manifest.json'
    models = common.read_model_names_file(args.models_file) if args.models_file else None
    found = discover(args.projects_root, models)

    group_by_model = {}
    if args.splits_file and Path(args.splits_file).is_file():
        splits = json.loads(Path(args.splits_file).read_text()).get('splits', [])
        for group, split in enumerate(splits, 1):
            for model in split.get('test', []):
                group_by_model.setdefault(model, group)
            for model in split.get('train', []):
                group_by_model.setdefault(model, group)

    entries = []
    for index, model in enumerate(sorted(found), 1):
        row = dict(found[model])
        row['index'] = index
        row['group'] = group_by_model.get(model, 1)
        entries.append(row)
    payload = {
        'source': 'Algorithm/tools/build_manifest.py',
        'projects_root': str(Path(args.projects_root).resolve()),
        'model_count': len(entries),
        'models': entries,
    }
    common.atomic_write_json(output, payload)
    print(json.dumps({'output': str(output), 'models': len(entries)}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
