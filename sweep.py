"""Offline, optional spectral handoff. Does not synthesize percussion."""

import numpy as np
from scipy import fft

from separation import RATE


def filter_move(x, t, incoming, *, vocal_sweep=False, narrow=False, dark_intro=False):
    """Apply a moving, smooth frequency response using overlapping Hann windows."""
    size, hop = 2048, 512
    window = np.hanning(size + 1)[:-1].astype("f")
    padded = np.pad(x, ((size, size), (0, 0)))
    out = np.zeros_like(padded)
    freq = fft.rfftfreq(size, 1 / RATE)
    for start in range(0, len(padded) - size + 1, hop):
        center = np.clip(start - size // 2, 0, len(t) - 1)
        u = t[center]
        if incoming:
            # Reveal highs first. Keep space in the bass for the outgoing track.
            cut = np.interp(
                u,
                [0, 0.32, 0.52, 0.68, 0.80, 0.90, 0.985, 1],
                [10000, 7000, 3700, 2300, 960, 220, 45, 0],
            )
            if dark_intro:
                # Let the available guitar/piano harmonics through before the bass opens.
                cut *= np.interp(u, [0, 0.32, 0.65, 0.82, 0.96], [1, 0.47, 0.39, 0.51, 1])
            gain = 1 / (1 + (cut / np.maximum(freq, 1)) ** 4)
            if narrow:
                # Keep the upper treble out of the pickup until its attacks are audible.
                top = np.interp(
                    u, [0, 0.48, 0.62, 0.76, 0.9, 1], [8500, 7000, 6500, 9000, 15000, 22050]
                )
                wet = np.interp(u, [0.85, 1], [1, 0])
                gain *= 1 - wet + wet / np.sqrt(1 + (freq / top) ** 6)
        else:
            cut = np.interp(
                u,
                [0, 0.22, 0.36, 0.49, 0.61, 0.72, 0.81, 0.91, 0.99, 1],
                [22050, 18000, 10000, 7200, 5200, 3000, 1750, 900, 390, 260],
            )
            if vocal_sweep:
                cut *= np.interp(u, [0.45, 0.65, 0.8, 1], [1, 0.8, 0.65, 0.85])
            if narrow:
                # Earlier upper roll-off. Do not stack two low-pass responses.
                cap = np.interp(
                    u,
                    [0, 0.20, 0.30, 0.43, 0.53, 0.62, 0.8],
                    [22050, 16000, 9200, 6400, 4800, 3700, 2000],
                )
                cut = min(cut, cap)
            gain = 1 / np.sqrt(1 + (freq / cut) ** 6)
            dry = np.interp(u, [0, 0.16, 0.29] if narrow else [0, 0.25, 0.45], [1, 1, 0])
            gain = dry + (1 - dry) * gain
        region = slice(start, start + size)
        spec = fft.rfft(padded[region] * window[:, None], axis=0)
        filtered = fft.irfft(spec * gain.astype("f")[:, None], axis=0)
        # Four overlapping squared Hann windows sum to 1.5.
        out[region] += filtered * (window[:, None] / 1.5)
    return out[size:-size]


def sweep_mix(
    x, backing, t, incoming, lift_db, *, vocal_sweep=False, narrow=False,
    space_db=0.0, dark_intro=False,
):
    """Handoff based on the timing of the two full tracks, with vocal protection."""
    vocal = x - backing
    if incoming:
        level = np.interp(
            t, [-0.01, 0, 0.28, 0.52, 0.68, 0.86, 0.97, 1], [0, 0, 0.26, 0.6, 0.86, 1.0, 1, 1]
        )
        # Limit compensation when a filtered intro already has clear transients.
        boost = 0 if vocal_sweep else min(3.0, lift_db)
        level *= 10 ** (np.interp(t, [0, 0.50, 0.70, 0.9], [0, boost, boost, 0]) / 20)
        if space_db:
            level *= 10 ** (np.interp(t, [0, 0.70, 0.89, 0.98], [-space_db, -space_db, -space_db/2, 0]) / 20)
        lead = np.interp(t, [0, 0.5, 0.78, 0.90, 0.97], [0, 0.05, 0.24, 0.85, 1])
    else:
        level = np.interp(t, [0, 0.38, 0.62, 0.77, 0.88, 0.95, 1], [1, 1, 1, 1.04, 1.02, 0.72, 0])
        lead = np.interp(t, [0, 0.56, 0.72, 0.85, 0.94, 1], [1, 1, 1.04, 1.04, 0.58, 0])
        if space_db:
            # Soften the last words with the moving filter before reducing vocal gain.
            lead = np.interp(t, [0, 0.94, 1], [1, 1, 0])
    signal = backing * level.astype("f")[:, None] + vocal * lead.astype("f")[:, None]
    return filter_move(
        signal, t, incoming, vocal_sweep=vocal_sweep, narrow=narrow, dark_intro=dark_intro
    )
