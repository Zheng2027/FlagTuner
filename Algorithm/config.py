"""Shared user-configuration path helpers for the tuning algorithms."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR_NAME = "config"


def resolve_data_root(cli_value=None):
    """Resolve the generated configuration directory.

    Priority: --data-root, HDRT_DATA_ROOT, <current working directory>/config.
    """
    value = cli_value or os.environ.get("HDRT_DATA_ROOT")
    if value:
        path = Path(value).expanduser()
    else:
        path = Path.cwd() / DEFAULT_DATA_DIR_NAME
    return path.resolve()


def require_file(path, producer, data_root):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"missing required configuration file: {path}\n"
            f"generate it with: {producer} --data-root {data_root}"
        )
    return path


def require_dir(path, producer, data_root):
    path = Path(path)
    if not path.is_dir():
        raise SystemExit(
            f"missing required configuration directory: {path}\n"
            f"generate it with: {producer} --data-root {data_root}"
        )
    return path


def load_flags(path, expected=178):
    path = Path(path)
    flags = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(flags) != expected:
        raise SystemExit(f"expected {expected} flags in {path}, found {len(flags)}")
    return flags


def load_splits(data_root):
    import json
    from pathlib import Path

    path = Path(data_root) / 'train_test_splits.json'
    payload = json.loads(path.read_text())
    splits = payload.get('splits', [])
    if not splits:
        raise SystemExit(f'{path}: no splits found')
    return splits


def select_models(data_root, group=None, models=None, role='all'):
    from pathlib import Path

    if models:
        return list(models)
    splits = load_splits(data_root)
    selected = [splits[group - 1]] if group is not None else splits
    names = []
    for split in selected:
        if role in ('all', 'train'):
            for name in split.get('train', []):
                if name not in names:
                    names.append(name)
        if role in ('all', 'test'):
            for name in split.get('test', []):
                if name not in names:
                    names.append(name)
    if not names:
        raise SystemExit(f'no models selected for group={group}, role={role}')
    return names
