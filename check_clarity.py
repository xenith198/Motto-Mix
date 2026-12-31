"""Run alignment checks on a local stereo recording. Never export audio."""
import argparse
import io
import zipfile
from pathlib import Path

import av
import numpy as np

from separation import DEFAULT_MODEL, RATE, load_separator


def read_excerpt(archive, start, seconds):
    with zipfile.ZipFile(archive) as z, av.open(io.BytesIO(z.read("am/audio.mp3"))) as src:
        chunks = []
        for f in src.decode(audio=0):
            if f.sample_rate != RATE or len(f.layout.channels) != 2 or f.format.name != "fltp":
                raise ValueError("Expected original 44.1 kHz stereo AAC recording")
            offset = round(f.time * RATE)
            begin = max(0, start * RATE - offset)
            end = min(f.samples, (start + seconds) * RATE - offset)
            if end > begin:
                chunks.append(f.to_ndarray()[:, begin:end].T)
            if offset + f.samples >= (start + seconds) * RATE:
                break
    if sum(map(len, chunks)) != seconds * RATE:
        raise ValueError("Incomplete recording excerpt")
    return np.concatenate(chunks)


def lag(a, b):
    """Return the sample lag of b relative to a at their correlation peak."""
    n = len(a)
    size = 1 << (2 * n - 2).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b, size) * np.fft.rfft(a[::-1], size), size)
    return int(corr[:2*n-1].argmax()) - n + 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    model = load_separator(args.model)
    print(model.name,flush=True)
    signal = read_excerpt(args.archive, 62, 38)
    for t in (62, 76, 92):
        start = (t - 62) * RATE
        x = signal[start:start + 8*RATE]
        stems = model.separate(x, RATE)
        b, v = stems.accompaniment, stems.vocal_estimate
        if any(y.shape != x.shape or not np.isfinite(y).all() or not y.any() for y in (b, v)):
            raise ValueError("Invalid or silent stem")
        shifts = [lag(x[:, c], b[:, c]) for c in range(2)]
        error = float(np.max(np.abs(b + v - x)))
        print(f"{t} s  frames={len(x)}  lag={shifts}  max_error={error:.3g}", flush=True)
        if shifts != [0, 0] or error > 1e-6:
            raise ValueError("Check stem alignment or reconstruction")
