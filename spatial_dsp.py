"""Estimate the foreground from coherent midrange energy. No neural inference."""
import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter, gaussian_filter1d
from separation import RATE


def backing(x, tick):
    # Keep a frequency-dependent amount of the centre in the bed. This is
    # deliberately conservative for bass, hard-panned parts and stereo reverbs.
    size, hop = 2048, 512
    win = np.hanning(size + 1)[:-1].astype("f")
    f = fft.rfftfreq(size, 1 / RATE)
    band = np.interp(f, [0, 95, 175, 320, 2500, 4400, 7000],
                    [0, 0, .42, 1, 1, .55, 0]).astype("f")
    padded = np.pad(x, ((size, size), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
    lead = np.zeros(len(padded), "f")
    for start in range(0, len(frames), 128):
        tick(int(start * 100 / len(frames)))
        lo, hi = max(0, start - 8), min(len(frames), start + 136)
        spec = fft.rfft(frames[lo:hi] * win, axis=-1)
        mid = (spec[:, 0] + spec[:, 1]) * .5
        side = (spec[:, 0] - spec[:, 1]) * .5
        m = uniform_filter(abs(mid)**2, (7, 3))
        s = uniform_filter(abs(side)**2, (7, 3))
        width = s / np.maximum(m + s, 1e-9)
        centre = np.clip((.16 - width) / .14, 0, 1)
        # Require a narrow centre across the vocal band, not just one note.
        weights = (m + s) * band
        fraction = (weights * centre).sum(1) / np.maximum(weights.sum(1), 1e-7)
        confidence = np.clip((gaussian_filter1d(fraction, 3) - .22) / .48, .08, 1)
        mask = band * centre * confidence[:, None] * .90
        block = slice(start - lo, start - lo + 128)
        wave = fft.irfft(mid[block] * mask[block]) * (win / 1.5)
        for j, w in enumerate(wave):
            k = (start+j)*hop
            lead[k:k+size] += w
    return x - lead[size:size + len(x), None]
