"""Local phrase, harmony and arrangement evidence for a proposed overlap."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


# Krumhansl–Kessler key profiles, ordered from the tonic up by semitones.
_PROFILES = np.array(
    [
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    ]
)
_KEYS = unit(np.array([np.roll(row - row.mean(), k) for row in _PROFILES for k in range(12)]))
_TRIADS = np.array(
    [np.roll(np.isin(np.arange(12), [0, third, 7]), k) for third in (4, 3) for k in range(12)]
)
_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def label(index):
    return _NAMES[index % 12] + (" major" if index < 12 else " minor")


def key(pitches):
    """Return a local key index only for unambiguous multi-note evidence."""
    profile = np.mean(pitches, axis=0)
    if np.count_nonzero(profile >= 0.22 * profile.max()) < 3:
        return None
    scores = _KEYS @ unit(profile - profile.mean())
    second, best = np.argsort(scores)[-2:]
    if scores[best] < 0.62 or scores[best] - scores[second] < 0.065:
        return None
    return int(best)


def chords(pitches):
    """Fit one triad per two beats. Abstain on sparse or percussive content."""
    result = []
    for row in unit(pitches.reshape(-1, 2, 12).mean(axis=1)):
        scores = _TRIADS @ row / np.sqrt(3)
        second, best = np.argsort(scores)[-2:]
        certain = (
            scores[best] >= 0.8
            and scores[best] - scores[second] >= 0.08
            and row[_TRIADS[best]].min() >= 0.2
        )
        result.append(int(best) if certain else None)
    return result


@dataclass(frozen=True)
class Tonality:
    key_a: str | None
    key_b: str | None
    compared_beats: int
    conflicting_beats: int
    adjustment: float


def tonality(a, b):
    """Compare aligned backing chords, with only a small prior from local keys."""
    ka, kb = key(a), key(b)
    prior = 0.0
    if ka is not None and kb is not None:
        # Map minor keys to their relative major, then to circle-of-fifths positions.
        distance = (7 * ((ka + 3 * (ka // 12)) - (kb + 3 * (kb // 12)))) % 12
        distance = min(distance, 12 - distance)
        prior = 1.0 if distance <= 1 else (-1.0 if distance >= 4 else 0.0)
    matched = conflicts = compared = 0
    for ca, cb in zip(chords(a), chords(b), strict=True):
        if ca is None or cb is None:
            continue
        compared += 2
        common = np.count_nonzero(_TRIADS[ca] & _TRIADS[cb])
        if common >= 2:
            matched += 2
        elif common == 0 or ((ca - cb) % 12 in (1, 6, 11)):
            conflicts += 2
    delta = prior + (3 * matched - 10 * conflicts) / len(a)
    return Tonality(
        label(ka) if ka is not None else None,
        label(kb) if kb is not None else None,
        compared,
        conflicts,
        delta,
    )


@dataclass(frozen=True)
class Section:
    start_s: float
    end_s: float
    kind: str
    boundary: float


def vocal_mask(edge):
    return (edge.vocal > -26) & (edge.vocal > edge.loud - 12)


def sections(edge):
    """Group local bars by changes in dynamics, singing, accents and pitch content."""
    n = len(edge.beats)
    voice = vocal_mask(edge)
    loud = edge.loud
    reference = np.percentile(loud, 80)
    boundaries = [(0, 0.0)]
    for k in range(edge.downbeat, n - 3, 4):
        if k < 4:
            continue
        l, r = slice(k - 4, k), slice(k, k + 4)
        lift = float(np.median(loud[r]) - np.median(loud[l]))
        singing = abs(voice[r].mean() - voice[l].mean())
        rhythm = abs(edge.attacks[r].mean() - edge.attacks[l].mean())
        pitch = 1 - unit(edge.pitches[l].mean(0)) @ unit(edge.pitches[r].mean(0))
        novelty = min(abs(lift) / 9, 1) + 0.9 * singing + 0.35 * min(rhythm, 1) + 0.35 * pitch
        if novelty >= 0.62:
            boundaries.append((k, float(min(novelty, 1))))
    boundaries.append((n, 0.0))

    def time(k):
        return float(edge.offset + edge.beats[0] + k * edge.pulse.period)

    result = []
    for (i, score), (j, _) in pairwise(boundaries):
        if voice[i:j].mean() >= 0.375:
            kind = "vocal"
        elif np.median(loud[i:j]) < reference - 9:
            kind = "quiet"
        elif np.median(edge.attacks[i:j]) >= 0.8:
            kind = "rhythmic"
        else:
            kind = "instrumental"
        result.append(Section(time(i), time(j), kind, score))
    return tuple(result)


def at_boundary(regions, t):
    return max((s.boundary for s in regions if abs(s.start_s - t) < 0.001), default=0.0)


def strategy(a, b, i, j, lift):
    """Select a processing path without changing compatibility checks."""
    # When only A sings over an increasingly rhythmic B, open space for B's
    # transients instead of suppressing its backing under the outgoing vocal.
    half = (j.start + j.stop) // 2
    if (
        j.stop - j.start >= 16
        and min(a.pulse.confidence, b.pulse.confidence) >= 0.4
        and vocal_mask(a)[i].mean() >= 0.5
        and np.max(b.vocal[j]) < -30
        and np.median(b.attacks[half : j.stop]) >= 0.9
        and np.median(b.loud[half : j.stop]) - np.median(b.loud[j.start : half]) >= 5
    ):
        return "vocal_sweep"
    if max(vocal_mask(a)[i].mean(), vocal_mask(b)[j].mean()) >= 0.125:
        return "vocal"
    if (
        i.stop - i.start >= 16
        and lift <= 3
        and min(a.pulse.confidence, b.pulse.confidence) >= 0.4
        and min(np.median(a.attacks[i]), np.median(b.attacks[j])) >= 0.75
    ):
        return "sweep"
    return "balanced"
