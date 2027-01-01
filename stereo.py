"""Measure stereo placement on original stereo signals without stem inference."""

import argparse
import csv
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from separation import RATE

BANDS = {
    "full": (45, 15000),
    "bass": (45, 150),
    "body": (150, 1500),
    "presence": (1500, 5000),
    "high": (5000, 10000),
    "air": (10000, 15000),
}
SIZE = 4096
HOP = SIZE // 2


def frame_moments(x, *, observe=None):
    """Average L power, R power and real cross power for each FFT frame."""
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < SIZE or not np.isfinite(x).all():
        raise ValueError("Need finite stereo PCM")
    frames = np.lib.stride_tricks.sliding_window_view(x, SIZE, axis=0)[::HOP]
    f = np.fft.rfftfreq(SIZE, 1 / RATE)
    slices = [slice(*np.searchsorted(f, band)) for band in BANDS.values()]
    win = np.hanning(SIZE).astype("f")
    blocks = []
    for start in range(0, len(frames), 128):
        spec = np.fft.rfft(frames[start : start + 128] * win, axis=-1)
        if observe is not None:
            observe(spec, 2 / (SIZE * (win @ win)))
        l, r = spec[:, 0], spec[:, 1]
        products = np.stack([abs(l) ** 2, abs(r) ** 2, (l * r.conj()).real], axis=-1)
        blocks.append(np.stack([products[:, s].sum(1, dtype=float) for s in slices], axis=1))
    raw = np.concatenate(blocks) * (2 / (SIZE * (win @ win)))
    return raw


def moments(x, parts):
    raw = frame_moments(x)
    if not 1 <= parts <= len(raw):
        raise ValueError("Too few frames or invalid number of bins")
    return np.array([section.mean(0) for section in np.array_split(raw, parts)])


def beat_moments(frames, boundaries):
    """Assign frames by center sample, without resetting the FFT at beat boundaries."""
    centers = np.arange(len(frames)) * HOP + SIZE // 2
    cuts = np.searchsorted(centers, boundaries)
    if len(cuts) < 2 or np.any(np.diff(cuts) <= 0):
        raise ValueError("Each beat must contain at least one FFT center")
    return np.array([frames[l:r].mean(0) for l, r in pairwise(cuts)])


def image_metrics(p):
    """Positive balance means right-heavy. Low level or one-sided audio can lack correlation."""
    l, r, cross = np.moveaxis(np.asarray(p, dtype=float), -1, 0)
    total = l + r
    denom = np.sqrt(l * r)
    active = total > 2e-8
    side = np.clip(0.5 - cross / np.maximum(total, 1e-20), 0, 1)
    return {
        "level_db": 10 * np.log10(np.maximum(total / 2, 1e-12)),
        "balance_db": np.where(
            active, 10 * np.log10(np.maximum(r, 1e-12) / np.maximum(l, 1e-12)), np.nan
        ),
        "side_pct": np.where(active, side * 100, np.nan),
        "correlation": np.where(
            active & (np.minimum(l, r) > 1e-10),
            np.clip(cross / np.maximum(denom, 1e-20), -1, 1),
            np.nan,
        ),
        "mono_db": np.where(active, 10 * np.log10(np.maximum(1 - side, 1e-12)), np.nan),
    }


def rows(p, **labels):
    metrics = image_metrics(p)
    for i in range(len(p)):
        row = {**labels, "part": i + 1}
        for j, band in enumerate(BANDS):
            for key, values in metrics.items():
                v = values[i, j]
                row[band + "_" + key] = round(float(v), 5) if np.isfinite(v) else None
        yield row


def write_csv(path, records):
    it = iter(records)
    first = next(it)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(it)


def contrast(a, b):
    """Side energy in percentage points, relative to each source's own band level."""
    pair = np.stack((a.mean(0), b.mean(0)))
    metrics = image_metrics(pair)
    result = {}
    for j, band in enumerate(BANDS):
        values = {}
        for key, x in metrics.items():
            values[key] = [round(float(v), 4) if np.isfinite(v) else None for v in x[:, j]]
        result[band] = values
    return result


def width_change(image, *, expanding):
    """Require a consistent change in both audible midrange bands."""
    if image is None:
        return False
    for band, threshold in (("body", 15), ("presence", 8)):
        info = image[band]
        a, b = info["side_pct"]
        if min(info["level_db"]) < -55 or None in (a, b) or (b - a if expanding else a - b) < threshold:
            return False
    return True


def strong_contraction(image):
    """Corroborating evidence only. Do not reject an otherwise compatible pair on width alone."""
    return width_change(image, expanding=False)


if __name__ == "__main__":
    from trackio import decode

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float)
    p.add_argument("--parts", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    audio = decode(args.source)
    left = round(args.start * RATE)
    right = left + round(args.seconds * RATE) if args.seconds is not None else len(audio)
    if not 0 <= left < right <= len(audio):
        p.error("Interval outside source")
    m = moments(audio[left:right], args.parts)
    write_csv(args.out, rows(m, start_s=left / RATE, end_s=right / RATE))
    print(f"{len(m)} intervals in {perf_counter() - start:.3f} s")
