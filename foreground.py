"""Calibrate the stereo foreground estimate before searching for a single mix."""
from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit

from separation import RATE
from stereo import SIZE, HOP

# Logistic regression trained on local stereo excerpts with separator-derived labels.
# Each scale uses six five-band profiles plus bass and treble level.
COEFFICIENTS = np.array([
    0.0619217679, 0.0529279282, 0.0345799468, 0.0145265077, 0.0327563982,
    -0.0190654521, 0.0801416886, 0.0516329629, 0.0119872369, 0.0555286294,
    0.141713022, 0.11724674, 0.0769200655, 0.0434602166, -0.00421610497,
    0.0522293172, 0.0797819387, -0.0158496164, 0.0084281613, 0.0615140243,
    0.312007281, 1.89088811, 0.537762426, 2.58021814, -1.20880333,
    -0.0363256164, -0.00874497278, 0.0327705403, -0.0012366286, -0.0913038154,
    -0.0108994199, 0.00562131618, 0.0507165474, 0.017829153, 0.00812235936,
    -0.00475479999, 0.0241308086, -0.0738791604, 0.0487154442, 0.0474326229,
    0.0372512559, 0.0447568687, 0.1783306, 0.00954179405, -0.0476957126,
    -0.0289241276, -0.0334377483, 0.0393748143, 0.230381811, 0.0537811166,
    -0.0574759324, 0.0631374645, 2.06255805, 4.82125642, 0.893294666,
    3.79046345, -6.17903262, -0.0576241111, -0.0277088298, 0.0896848542,
    0.036803908, -0.0482303057, -0.011846009, -0.00191826195, 12.185884,
])
LIMITS = np.searchsorted(np.fft.rfftfreq(SIZE, 1 / RATE),
                         [45, 150, 350, 750, 1500, 3000, 5000, 8000, 12000])


def observations(spec, scale, *, include_side=False):
    """Reuse the stereo FFT. Measure center peaks and their motion in each band."""
    left, right = spec[:, 0, :LIMITS[-1]], spec[:, 1, :LIMITS[-1]]
    mid = abs((left + right) * 0.5)
    side = abs((left - right) * 0.5)
    primary = _profile(mid, side, scale)
    if not include_side:
        return primary
    # A wide vocal may cancel in the sum. Share the FFT and keep the
    # difference signal separate from the ordinary centered voice analysis.
    return np.stack([primary, _profile(side, mid, scale)], axis=1)


def _profile(mid, side, scale):
    center = np.maximum(mid - 1.8 * side, 0)

    def bands(power):
        return np.add.reduceat(power, LIMITS[:-1], axis=1)

    peaks = np.maximum(0, center - uniform_filter1d(center, 11, axis=1))
    concentration = bands(center**4) / (1e-8 + bands(center**2)**2)
    motion = np.maximum(center - np.roll(center, 1, axis=0), 0)
    motion[0] = 0
    return np.column_stack([
        bands(mid**2) * scale, bands(side**2) * scale, bands(center**2) * scale,
        bands(peaks**2) * scale, concentration, bands(motion**2) * scale,
    ])


def features(frames):
    """Pool short syllables and longer phrases at the same frame centers."""
    mid, side, center, peaks, concentration, motion = np.split(frames.astype(float), 6, axis=1)

    def db(power):
        return 10 * np.log10(np.maximum(power, 1e-8))

    def profile(count):
        def pool(x):
            return uniform_filter1d(x, count, axis=0)

        band = db(pool(mid + side))
        voice = db(pool(center))
        level = db(center)
        deviation = np.sqrt(np.maximum(pool(level**2) - pool(level)**2, 0))
        measures = (voice, voice - band, db(pool(peaks)) - voice, db(pool(motion)) - voice,
                    pool(concentration), deviation)
        return np.column_stack([a[:, 1:6] for a in measures] + [band[:, [0, 6]]])

    return np.column_stack([profile(11), profile(41)])


def refine(edge, likelihood, incoming):
    """Protect likely vocals. Only clear a lead-in with a confirmed new vocal phrase."""
    context = uniform_filter1d(likelihood, 3)
    voice = edge.vocal.copy()
    if incoming:
        for k in range(edge.downbeat, len(voice) - 7, 4):
            if k < 8 or voice[k] <= -24 or likelihood[k] < 0.70:
                continue
            if (np.count_nonzero(likelihood[k:k+8] > 0.5) < 5
                    or np.median(likelihood[k-8:k]) >= 0.40 or np.max(context[k-8:k]) >= 0.55):
                continue
            # Include the two preceding beats checked for a clipped pickup.
            for i in range(k - 1, max(-1, k - 35), -1):
                sustained = i > 0 and min(likelihood[i - 1], likelihood[i]) >= 0.70
                if sustained or context[i] >= 0.60 or likelihood[i] >= 0.90:
                    break
                voice[i] = min(voice[i], -36)

    strong = (likelihood >= 0.86) & (context >= 0.68)
    voice[strong] = np.maximum(voice[strong], np.minimum(edge.loud[strong] - 6, -18))
    return replace(edge, vocal=voice)


def calibrate(edge, frames, incoming):
    if edge is None or edge.projected:
        return edge
    centers = (np.arange(len(frames)) * HOP + SIZE / 2) / RATE
    beats = edge.beats + edge.pulse.period / 2

    def predictions(data):
        return expit(features(data) @ COEFFICIENTS[:-1] + COEFFICIENTS[-1])

    primary = frames[:, 0] if frames.ndim == 3 else frames
    likelihood = np.interp(beats, centers, predictions(primary))
    adjusted = refine(edge, likelihood, incoming)
    if frames.ndim == 2:
        return adjusted

    # Only trust the alternate estimate where side power dominates the
    # 150–5000 Hz region. It may flag collisions, never clear a lead-in.
    mid = uniform_filter1d(primary[:, 1:6].sum(1), 11)
    side = uniform_filter1d(primary[:, 9:14].sum(1), 11)
    dominant = (side > mid) & (side > 1e-4)
    if not dominant.any():
        return adjusted
    wide = np.interp(beats, centers, predictions(frames[:, 1]) * dominant)
    return refine(adjusted, wide, incoming=False)
