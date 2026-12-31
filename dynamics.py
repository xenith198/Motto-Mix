"""Beat-synchronous stereo level control after measuring the original sources."""

from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt

from separation import RATE


def curve(t, points):
    """Smooth step automation with zero slope at each node."""
    g = np.full(t.shape, points[0][1], dtype=np.float32)
    for (l, a), (r, b) in pairwise(points):
        if r <= l:
            raise ValueError("Unordered automation")
        u = np.clip((t - l) / (r - l), 0, 1)
        g += (b - a) * u * u * (3 - 2 * u)
    return g[:, None]


def pickup_voice(t):
    """Base incoming vocal envelope before the square-root accompaniment boost."""
    return curve(t, [(-0.01, 0), (0.25, 0.68), (0.65, 1.0), (0.85, 1.0)])


def pickup_bound(beats, lift_db):
    """Bound each beat by its loudest envelope point and the maximum vocal boost."""
    ends = np.arange(1, beats + 1) / beats
    # The envelope is monotone. Keep the unattenuated vocal as a safety floor.
    return np.maximum(0, 20 * np.log10(pickup_voice(ends)[:, 0]) + lift_db / 2)


def levels(x, boundaries):
    power = [np.mean(x[i:j] ** 2, dtype=np.float64) for i, j in pairwise(boundaries)]
    return 10 * np.log10(np.asarray(power) + 1e-12)


def voice_activity(x, backing, beats):
    """Estimate vocal presence at quarter-beat intervals, excluding stretch context."""
    edges = np.rint(np.linspace(0, len(x), 4 * beats + 1)).astype(int)
    vocal = levels(x - backing, edges)
    relative = vocal - levels(x, edges)
    strength = np.clip((vocal + 36) / 14, 0, 1) * np.clip((relative + 18) / 10, 0, 1)
    return gaussian_filter1d(strength, 1.2)


def duck_backing(backing, t, other_voice):
    """Leave space for the opposite singer without turning down the kick or the vocal stem."""
    centers = (np.arange(len(other_voice)) + 0.5) / len(other_voice)
    presence = np.interp(t, centers, other_voice)
    depth = presence * np.sin(np.pi * np.clip(t, 0, 1)) ** 2
    gain = (10 ** (-2 * depth / 20) - 1).astype("f")
    sos = butter(2, [300, 4500], fs=RATE, btype="bandpass", output="sos")
    mids = sosfiltfilt(sos, backing, axis=0).astype("f")
    return backing + gain[:, None] * mids


def corrections(a, b, mixed):
    """Correct sustained changes only. Respect rests and the original downbeat."""
    reference = np.maximum(a, b)
    error = median_filter(reference - mixed, size=3, mode="nearest")
    # Dead band and conservative bounds keep the mastering dynamics intact.
    delta = np.sign(error) * np.clip(abs(error) - 1.75, 0, 1.5)
    pause = (reference < -50) | (mixed < -55)
    for track in (a, b):
        pause |= track < median_filter(track, size=5, mode="nearest") - 6
    pause[0] = True
    pause[-2:] = True
    delta[pause] = 0
    delta = gaussian_filter1d(delta, 1.0)
    delta[pause] = 0
    return delta


def balance(mix, edges, source_a, source_b, match):
    """Apply the same smooth envelope to both channels, only inside the overlap."""
    a = levels(*source_a)
    b = levels(*source_b) + 20 * np.log10(match)
    measured = levels(mix, edges)
    db = corrections(a, b, measured)
    centers = (edges[1:] + edges[:-1]) / 2
    if np.any(db):
        # Cosine interpolation has zero slope at every control point.
        position = np.interp(np.arange(len(mix)), centers, np.arange(len(db)))
        left = position.astype(int)
        weight = 0.5 - 0.5 * np.cos(np.pi * (position - left))
        envelope = db[left] * (1 - weight) + db[np.minimum(left + 1, len(db) - 1)] * weight
        mix *= (10 ** (envelope / 20)).astype("f")[:, None]
    return db.tolist()
