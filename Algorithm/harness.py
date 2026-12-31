#!/usr/bin/env python3
"""Shared subprocess and JSON helpers for the compiler-flag tuning algorithms."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import common


def load_json(path):
    return json.loads(Path(path).read_text())


def model_process_pattern(model):
    # run.sh launches the model executable as "../<model>".
    return r'(^|[\s/])\.\./' + re.escape(model) + r'(\s|$)'


def kill_model_processes(model, reason):
    # run.sh starts the model through sudo, so cleanup must also use sudo.
    pattern = model_process_pattern(model)
    try:
        found = subprocess.run(
            ['sudo', '-n', 'pgrep', '-f', pattern],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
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
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        print(f'[kill] failed: {exc}', flush=True)
        return False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            left = subprocess.run(
                ['sudo', '-n', 'pgrep', '-f', pattern],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
            )
        except Exception:
            return True
        if not left.stdout.strip():
            return True
        time.sleep(0.05)
    print(f'[kill] still running: {model}', flush=True)
    return False


def run_child(cmd, cwd, timeout, model=None, cleanup=False):
    # Each command runs in its own session so the whole process group can be
    # killed on timeout or interruption.
    started = time.monotonic()
    process = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        env=common.run_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        start_new_session=True,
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
