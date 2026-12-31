"""Plan a shorter entry when a quiet intro repeatedly anticipates a strong beat."""

from dataclasses import dataclass

import numpy as np

from dynamics import curve


@dataclass(frozen=True)
class Pickup:
    hold_beats: int
    early_hits: tuple[float, ...]


def repeated_hits(a, b, period):
    """Return early B onsets in beat units. Require repeat evidence across bars."""
    hits = []
    span = round(0.030 / period * a.shape[1])
    ahead = 1 - np.arange(b.shape[1]) / b.shape[1]
    early = (ahead * period >= 0.035) & (ahead * period <= 0.090)
    for k in range(1, len(a) - 1):
        attack = np.r_[a[k - 1, -span:], a[k, : span + 1]]
        if attack.max() < 1:
            continue
        peak = np.argmax(b[k - 1] * early)
        if b[k - 1, peak] < 1 or not early[peak]:
            continue
        # Do not treat the same syncopation on both tracks as a clash.
        if a[k - 1, peak - 2 : peak + 3].max() >= 1:
            continue
        gap = ahead[peak] * period
        hits.append((k, k - ahead[peak], gap))
    # A single syncopation or a fill should not change the arrangement.
    return tuple(
        float(t)
        for k, t, gap in hits
        if sum(j % 4 == k % 4 and abs(delay - gap) < 0.015 for j, _, delay in hits) >= 3
    )


def pulse_map(onsets, start, period, beats):
    time, flux = onsets
    grid = start + np.arange(beats * 96) * period / 96
    values = np.interp(grid, time, flux[0]).reshape(beats, 96)
    return values / max(1e-6, np.percentile(values, 95))


def plan_pickup(a, b, period, vocal):
    hits = repeated_hits(a, b, period)
    if not hits:
        return None
    # Keep the entire pickup if it contains a prominent singer or cuts a phrase.
    hold = 0
    if (
        len(vocal) == 16
        and any(t < 4 for t in hits)
        and any(4 <= t < 8 for t in hits)
        and max(vocal[:8]) <= -24
        and max(vocal[6:10]) < -38
    ):
        hold = 8
    return Pickup(hold, hits)


def shape_pickup(x, backing, beat, period, plan):
    """Soften conflicting backing attacks while preserving the incoming vocal stem."""
    if plan.hold_beats:
        gain = curve(beat, [(plan.hold_beats, 0), (plan.hold_beats + 2, 1)])
        x = x * gain
        backing = backing * gain
    voice = x - backing
    for hit in plan.early_hits:
        if hit < plan.hold_beats:
            continue
        ms = (beat - hit) * period * 1000
        # Avoid a second attack on release. The original downbeat is untouched.
        backing = backing * curve(ms, [(-45, 1), (-12, 0.12), (38, 0.12), (125, 1)])
    return voice + backing, backing
