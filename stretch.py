"""Stereo, offline Rubber Band R3 with a sample-accurate target frame map."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
import sys
from ctypes.util import find_library

import numpy as np


def warp_pair(left, right):
    """Run separate R3 handles on at most two workers including the caller.

    The C API releases the GIL during processing. Keep the serial path for
    identity maps, small clips and environments without a spare worker.
    """
    if ((os.cpu_count() or 1) < 2 or
            any(len(x) < 2 * 44100 or np.array_equal(src, dst) for x, src, dst in (left, right))):
        return warp(*left), warp(*right)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="MottoMix") as pool:
        try:
            pending = pool.submit(warp, *left)
        except RuntimeError:
            # Resource-limited Android hosts may decline a new thread.
            return warp(*left), warp(*right)
        incoming = warp(*right)
        return pending.result(), incoming


def warp(audio, src, dst):
    """Map increasing source sample offsets to output offsets; omit the zero key."""
    src, dst = [np.rint(v).astype(np.int64) for v in (src, dst)]
    if (
        not len(src)
        or src.shape != dst.shape
        or src.ndim != 1
        or not all((np.diff(a, prepend=0) > 0).all() for a in (src, dst))
        or src[-1] != len(audio)
        or max(src[-1], dst[-1]) >= 2**32
        or audio.shape != (len(audio), 2)
    ):
        raise ValueError("Invalid stereo warp map")
    if np.array_equal(src, dst):
        return audio.copy()
    src, dst = [np.ascontiguousarray(a, dtype=np.uint32) for a in (src, dst)]
    name = "librubberband.so" if hasattr(sys, "getandroidapilevel") else find_library("rubberband")
    if not name:
        raise RuntimeError("Install Rubber Band 3 with the R3 engine")
    lib = ct.CDLL(name)
    ptr = ct.POINTER(ct.c_float)
    channels = ct.POINTER(ptr)
    handle, uint, integer = ct.c_void_p, ct.c_uint, ct.c_int

    def bind(name, result, *args):
        f = getattr(lib, "rubberband_" + name)
        f.argtypes, f.restype = list(args), result
        return f

    def planes(x):
        return (ptr * 2)(*[row.ctypes.data_as(ptr) for row in x])

    create = bind("new", handle, uint, uint, integer, ct.c_double, ct.c_double)
    destroy = bind("delete", None, handle)
    available = bind("available", integer, handle)
    read = bind("retrieve", uint, handle, channels, uint)
    # Finer engine, stereo channels together, no parallel channel split.
    options = 0x20000000 | 0x10000000 | 0x00010000
    h = create(44100, 2, options, int(dst[-1]) / len(audio), 1.0)
    if not h:
        raise RuntimeError("Rubber Band initialization failed")
    try:
        if bind("get_engine_version", integer, handle)(h) != 3:
            raise RuntimeError("R3 engine unavailable")
        block = 1024
        bind("set_expected_input_duration", None, handle, uint)(h, len(audio))
        bind("set_max_process_size", None, handle, uint)(h, block)
        up = ct.POINTER(uint)
        bind("set_key_frame_map", None, handle, uint, up, up)(
            h, len(src), src.ctypes.data_as(up), dst.ctypes.data_as(up)
        )
        data = np.ascontiguousarray(audio.T, dtype=np.float32)
        output = []
        for stage in ("study", "process"):
            op = bind(stage, None, handle, channels, uint, integer)
            for k in range(0, len(audio), block):
                chunk = data[:, k : k + block]
                op(h, planes(chunk), chunk.shape[1], int(k + block >= len(audio)))
                if stage == "process":
                    while (count := available(h)) > 0:
                        buf = np.empty((2, count), "f")
                        got = read(h, planes(buf), count)
                        if not got:
                            raise RuntimeError("Rubber Band returned no frames")
                        output.append(buf[:, :got])
        result = np.hstack(output).T
        if len(result) != dst[-1] or not np.isfinite(result).all():
            raise ValueError("Invalid warp result")
        return result
    finally:
        destroy(h)
