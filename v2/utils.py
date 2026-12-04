"""Persistent run data and locks. Paths in a prepared plan are relative to its run directory."""

import fcntl
import hashlib
import json
import os
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def seed():
    import numpy as np
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Saved settings differ in {path}. Choose a new run directory.")
    else:
        write_json(path, value)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(rows, key):
    indexed = {}
    for row in rows:
        k = key(row)
        if k in indexed:
            raise ValueError(f"Duplicate entry: {k}")
        indexed[k] = row
    return indexed


@contextmanager
def lock(path, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def gpu():
    with lock(ROOT / "outputs/jenny-task-vectors.lock", wait=True):
        # A previous capture in this process can leave its CUDA context active.
        own_pid = str(os.getpid())
        while True:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
            )
            if all(pid == own_pid for pid in output.split()):
                break
            time.sleep(30)
        yield


def release_file(path, url, checksum):
    from urllib.request import urlopen

    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=120) as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected release checksum: {path}")
    if not path.exists():
        atomic_bytes(path, data)
    return data
