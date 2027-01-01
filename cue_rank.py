"""Continuity of two source bars on either side of a proposed handoff."""
from dataclasses import dataclass

import numpy as np

from expression import character, intensity
from melody import line, line_gaps
from musical import pitch_agreement


@dataclass(frozen=True)
class Context:
    profile: np.ndarray
    accents: np.ndarray
    pitches: np.ndarray
    phrase: tuple | None
    boundary: int
    intensity: float


def context(edge, voice, boundary, reference, *, outgoing):
    start = boundary - 8 if outgoing else boundary
    if start < 0 or start + 8 > len(edge.loud) or edge.mix_pitches is None:
        return None
    span = slice(start, start + 8)
    profile = character(edge, span, reference)
    if profile is None:
        return None
    beats = edge.attacks[span].reshape(2, 4).mean(axis=0)
    accents = beats / max(np.linalg.norm(beats), 1e-6)
    phrase = line(voice, start, start + 8, last=outgoing)
    return Context(profile, accents, edge.mix_pitches[span], phrase, boundary, intensity(profile))


def differences(a, b):
    """No position, identity, candidate score or rendered audio is used."""
    delta = abs(a.profile - b.profile)
    gaps = line_gaps(a.phrase, b.phrase, a.boundary, b.boundary)
    voice = np.zeros(2)
    if gaps is not None:
        gap, leap, _, motion = gaps
        voice = np.clip(1 - gap / 4, 0, 1) * np.array([min(leap, 12), motion])
    return np.r_[delta, abs(a.intensity - b.intensity),
                 np.linalg.norm(a.accents - b.accents),
                 1 - pitch_agreement(a.pitches, b.pitches),
                 1 - pitch_agreement(a.pitches[-2:], b.pitches[:2]), voice]


# Fitted by train_matching.py --task cues on natural vs shifted continuations.
_WEIGHTS = np.array([.0120195, .1299284, .0676141, .0259768, .0047952,
                     1.4575586, .4938101, .7402737, 0., .0762139,
                     .3472529, .0879983, 0., 1.5329115, .0100458, 0.])


def distance(left, right):
    if left is None or right is None:
        return None
    return float(differences(left, right) @ _WEIGHTS)


def adjustments(distances):
    """Bound the learned preference. Repeated lengths at one cue get one vote."""
    known = sorted({x for x in distances if x is not None})
    if len(known) < 2:
        return [0.] * len(distances)
    center = np.median(known)
    # Pairwise logistic preference over a typical alternative in this pair.
    return [0. if x is None else float(6 * np.tanh((center - x) / 2)) for x in distances]
