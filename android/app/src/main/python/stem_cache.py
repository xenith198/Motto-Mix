"""Bounded local cache for the stereo backing of an exact PCM interval."""
import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from separation import RATE


MAX_BYTES = 512 * 1024 * 1024
HEADER = hashlib.sha256().digest_size


def fingerprint(edge, engine):
    # Each separator starts from zero state on its own half. Song names, playback
    # order and cue preferences have no bearing on the output for these samples.
    digest = hashlib.sha256(f"{engine}:{RATE}:stereo:f32le:".encode())
    digest.update(memoryview(edge).cast("B"))
    return digest.hexdigest()


def read(path, shape, size):
    try:
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != size:
                return None
            expected = stream.read(HEADER)
            data = np.memmap(stream, mode="r", offset=HEADER, dtype="<f4", shape=shape)
            if hashlib.sha256(memoryview(data).cast("B")).digest() != expected:
                return None
        touch(path)
        return data
    except (OSError, ValueError):
        return None


def touch(path):
    try:
        os.utime(path)
    except OSError:
        pass  # LRU timestamps are optional even on a readable cache.


def make_room(directory, incoming, limit, suffix=".stem"):
    # Remove stale writes left by an interrupted process, then least recently used entries.
    entries = []
    for path in directory.iterdir():
        stat = path.stat()
        if path.suffix == ".tmp" and time.time() - stat.st_mtime > 3600:
            path.unlink(missing_ok=True)
        elif path.suffix == suffix:
            entries.append((stat.st_mtime_ns, path, stat.st_size))
    total = incoming + sum(size for _, _, size in entries)
    for _, path, size in sorted(entries):
        if total <= limit:
            break
        path.unlink(missing_ok=True)
        total -= size


def cached_backing(directory, edge, engine, compute, limit=MAX_BYTES, *, defer_miss=False):
    """Defer a miss until the analyzer actually needs the separated waveform."""
    size = HEADER + edge.nbytes
    if size > limit:
        return (compute if defer_miss else compute()), False
    directory = Path(directory)
    path = directory / (fingerprint(edge, engine) + ".stem")
    result = read(path, edge.shape, size)
    if result is not None:
        return result, True

    def create():
        return _store(directory, path, edge, size, compute, limit)

    return (create if defer_miss else create()), False


def _store(directory, path, edge, size, compute, limit):
    # Run outside the I/O error handler so cancellation and model errors propagate.
    result = compute()
    if result.shape != edge.shape or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Invalid backing samples")
    tmp = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        make_room(directory, size, limit)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
            payload = memoryview(np.ascontiguousarray(result)).cast("B")
            stream.write(hashlib.sha256(payload).digest())
            stream.write(payload)
        tmp.replace(path)
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return result
