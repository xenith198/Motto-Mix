"""Local arrangement and intensity comparisons using source beats only."""
import numpy as np


def character(edge, span, reference):
    """Two-bar profile. Dynamics are relative to this recording's active level."""
    if edge.stereo is None or edge.bass_sustain is None or len(edge.loud[span]) < 4:
        return None
    p = edge.stereo[span, :, :2].mean(axis=2)
    db = 10 * np.log10(np.maximum(p, 1e-12))
    if np.median(db[:, 0]) < -65:
        return None
    level = edge.loud[span]
    bands = np.median(db[:, 1:5] - db[:, :1], axis=0)
    # Cross power distinguishes centrally concentrated and wide arrangements.
    lr = edge.stereo[span, 0]
    width = np.median(1 - np.clip(lr[:, 2] / np.maximum(p[:, 0], 1e-12), -1, 1))
    pulse = np.clip(edge.attacks[span], 0, 3)
    return np.r_[bands, np.median(edge.bass_sustain[span] - level),
                 width, np.median(pulse), np.std(pulse), np.std(level),
                 np.median(level) - reference]


def intensity(profile):
    """Estimate arousal from attack density, brightness, bass and dynamics."""
    _, _, presence, high, bass, _, attack, _, _, level = profile
    cues = np.array([attack / 1.5, (presence + high + 56) / 32,
                     (bass + 26) / 22, (level + 14) / 13])
    return float(np.clip(cues, 0, 1).mean())


# Pairwise distances fitted with train_matching.style_examples. The units
# match character(), including the zero coefficients selected by the fit.
_STYLE = np.array([0., .1610741, .0539014, .0384652, .0046173,
                   1.4396623, 0., .5893482, .0228067, 0.])


def contrast_cost(left, right):
    """A bounded tie-breaker, with a veto for large sustained intensity jumps."""
    if left is None or right is None:
        return 0.0
    gap = abs(intensity(left) - intensity(right))
    distance = abs(left - right) @ _STYLE
    if gap > 0.40 and distance > 1.5:
        return None
    return float(min(8, 2 * max(0, distance - 1) + 12 * max(0, gap - 0.12)))
