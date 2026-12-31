"""Shared utility helpers for the tuning algorithms and config tools.

This module contains no fixed dataset paths.  Every user-facing tool resolves
its data directory from --data-root or HDRT_DATA_ROOT and passes concrete paths
to these helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from flags import flag_forms, flags_to_string, normalize_vector, normal_seq

CORE = 13
ITERATIONS = 10000
BASELINE_RUNS = 5
CANDIDATE_RUNS = 5
CV_THRESHOLD = 0.10
CANDIDATE_COUNT = 500
MIN_KEPT = 20
FLAG_COUNT = 178
FIXED_FLAG_COUNT = 78


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def vector_sha256(vector):
    return hashlib.sha256(bytes(int(x) for x in vector)).hexdigest()


def candidate_path(candidates_dir, model):
    return Path(candidates_dir) / f'{model}.jsonl'


def candidate_line(index, vector):
    return json.dumps(
        {'candidate_index': int(index), 'vector': [int(bit) for bit in vector]},
        separators=(',', ':'),
    )


def write_candidate_jsonl(path, vectors):
    lines = [candidate_line(index, vector) for index, vector in enumerate(vectors)]
    atomic_write_text(path, '\n'.join(lines) + ('\n' if lines else ''))


def read_candidate_jsonl(path):
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f'candidate file missing: {path}')
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f'invalid JSON in {path} line {line_number}: {exc}') from exc
        if not isinstance(row, dict):
            raise RuntimeError(f'candidate line must be a JSON object in {path} line {line_number}')
        index = row.get('candidate_index')
        vector = row.get('vector')
        if not isinstance(index, int) or index != len(rows):
            raise RuntimeError(f'invalid candidate_index in {path} line {line_number}: {index!r}')
        if (
            not isinstance(vector, list)
            or len(vector) != FLAG_COUNT
            or not all(bit in (0, 1) for bit in vector)
        ):
            raise RuntimeError(f'invalid vector in {path} line {line_number}')
        rows.append(vector)
    return rows


def read_jsonl_last(path):
    path = Path(path)
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        idx = row.get('candidate_index')
        if idx is not None:
            records[int(idx)] = row
    return records


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(obj, sort_keys=True) + '\n')
        stream.flush()


def write_log(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', errors='replace')


def update_state(path, updates):
    path = Path(path)
    state = load_json(path, {}) or {}
    state.update(updates)
    state['updated_at'] = now_iso()
    atomic_write_json(path, state)
    return state


def run_env():
    env = os.environ.copy()
    env['LC_ALL'] = 'C'
    env['LANG'] = 'C'
    env['OMP_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    return env


def run_command(cmd, cwd, timeout):
    started = time.monotonic()
    process = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        env=run_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        start_new_session=True,
    )
    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout)
        returncode = process.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            output, _ = process.communicate(timeout=10)
        except Exception:
            output = ''
        returncode = -9
    return {
        'cmd': [str(x) for x in cmd],
        'cwd': str(cwd),
        'returncode': returncode,
        'timed_out': timed_out,
        'seconds': time.monotonic() - started,
        'stdout': output,
    }


_AOET_RE = re.compile(r'(?m)^\s*AOET\s*:\s*(\d+)\s*ns\s*$')
_MOET_RE = re.compile(r'(?m)^\s*MOET\s*:\s*(\d+)\s*ns\s*$')


def parse_timing(text):
    aoet = _AOET_RE.search(text or '')
    moet = _MOET_RE.search(text or '')
    return {
        'AOET': int(aoet.group(1)) if aoet else None,
        'MOET': int(moet.group(1)) if moet else None,
    }


def timing_stats(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return {'mean': None, 'median': None, 'stdev': None, 'cv': None}
    mean = statistics.fmean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        'mean': mean,
        'median': median,
        'stdev': stdev,
        'cv': (stdev / mean) if mean else None,
    }


def find_mk(rtw):
    rtw = Path(rtw)
    mks = sorted(rtw.glob('*.mk'))
    if len(mks) != 1:
        raise RuntimeError(
            f'expected exactly one .mk in {rtw}, found {[p.name for p in mks]}'
        )
    return mks[0]


def mk_backup_path(mk):
    return Path(mk).with_name(Path(mk).name + '.orig')


def ensure_mk_backup(rtw, expected_sha=None):
    mk = find_mk(rtw)
    backup = mk_backup_path(mk)
    if not backup.exists():
        shutil.copy2(mk, backup)
    return mk, backup


def restore_mk(mk, backup):
    shutil.copy2(backup, mk)


def patch_mk(mk, flags_string):
    mk = Path(mk)
    lines = mk.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
    start = None
    for index, line in enumerate(lines):
        if re.match(r'^CFLAGS\s*=', line):
            start = index
            break
    if start is None:
        raise RuntimeError(f'CFLAGS assignment not found in {mk}')
    end = start
    while end < len(lines) and lines[end].rstrip('\r\n').endswith('\\'):
        end += 1
    block = ''.join(lines[start:end + 1])
    patched_block, count = re.subn(r'(?<!\S)-O2(?!\S)', '-O1 ' + flags_string, block)
    if count != 1:
        raise RuntimeError(f'expected exactly one -O2 in CFLAGS of {mk}, found {count}')
    lines[start:end + 1] = [patched_block]
    tmp = mk.with_name(mk.name + f'.tmp.{os.getpid()}')
    tmp.write_text(''.join(lines), encoding='utf-8')
    os.replace(tmp, mk)


def governor_state(cpu=CORE):
    path = Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor')
    try:
        return path.read_text().strip()
    except Exception:
        return None


def gcc_version():
    try:
        proc = subprocess.run(
            ['gcc', '-dumpfullversion'],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return proc.stdout.strip() or None
    except Exception:
        return None


def read_model_names_file(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'model list file not found: {path}')
    names = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line in seen:
            continue
        seen.add(line)
        names.append(line)
    if not names:
        raise SystemExit(f'no model names found in {path}')
    return names


def resolve_entries(manifest, groups, group=None, models=None):
    by_model = {row['model']: row for row in manifest['models']}
    if models:
        names = list(models)
    elif group is not None:
        names = list(groups[str(int(group))])
    else:
        names = [row['model'] for row in manifest['models']]
    missing = [name for name in names if name not in by_model]
    if missing:
        raise SystemExit(f'unknown models: {missing}')
    return [by_model[name] for name in names]
