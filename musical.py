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


def fifths(a, b):
    """Fold relative minors into their major family before measuring distance."""
    if a is None or b is None:
        return None
    distance = 7 * ((a + 3 * (a // 12)) - (b + 3 * (b // 12))) % 12
    return min(distance, 12 - distance)


def pitch_agreement(a, b):
    """Correlate distributions after removing the unpitched background."""
    def profile(x):
        pooled = x.mean(axis=-2)
        centered = pooled - pooled.mean(axis=-1, keepdims=True)
        # Tiny peaks on top of flat percussion are not evidence of a shared key.
        contrast = np.linalg.norm(centered, axis=-1, keepdims=True)
        return np.where(contrast > 0.18 * np.linalg.norm(pooled, axis=-1, keepdims=True),
                        unit(centered), 0.0)

    return np.sum(profile(a) * profile(b), axis=-1)


def chord_evidence(a, b):
    """Return a signed decision per half bar, zero for unidentified triads."""
    result = np.zeros(len(a) // 2, dtype=int)
    for k, (ca, cb) in enumerate(zip(chords(a), chords(b), strict=True)):
        if ca is None or cb is None:
            continue
        common = np.count_nonzero(_TRIADS[ca] & _TRIADS[cb])
        if common >= 2:
            result[k] = 2
        elif common == 0 or ((ca - cb) % 12 in (1, 6, 11)):
            result[k] = -1
        else:
            result[k] = 1
    return result


@dataclass(frozen=True)
class Tonality:
    key_a: str | None
    key_b: str | None
    compared_beats: int
    conflicting_beats: int
    adjustment: float
    fifths_distance: int | None = None
    agreement: float = 0.0
    arrival_agreement: float = 0.0
    supported_beats: int = 0
    weakest_bar: float = 0.0
    exposed_clash_beats: int = 0

    def can_layer(self, beats):
        """Require positive evidence throughout the exposed melodic overlap."""
        if self.conflicting_beats or self.exposed_clash_beats or self.arrival_agreement < 0.20:
            return False
        if self.fifths_distance is None:
            # A shared sustained note or closely matching passage can be clear
            # even when the tonic is ambiguous. Silence cannot qualify.
            if self.agreement < 0.80:
                return False
        elif self.fifths_distance > 1:
            return False
        return (self.agreement >= (0.55 if beats > 16 else 0.45)
                and self.supported_beats >= 0.75 * beats and self.weakest_bar >= 0.12)

    def can_resolve(self, a, b):
        """Check only the sounding bars before a one-bar instrumental release."""
        if self.can_layer(len(a)):
            return True
        # An ambiguous tonic across a changing phrase needs independent
        # confirmation from the last sung bar and support in every half bar.
        return (
            self.fifths_distance is None and fifths(key(a[-4:]), key(b[-4:])) in (0, 1)
            and self.compared_beats > 0 and not self.conflicting_beats
            and not self.exposed_clash_beats and self.supported_beats == len(a)
            and self.weakest_bar >= 0.35 and self.agreement >= 0.55
            and self.arrival_agreement >= 0.35
        )


def tonality(a, b, *, mix_a=None, mix_b=None, arrival=None):
    """Check both backing chords and the pitches audible with the voices present."""
    x = a if mix_a is None else mix_a
    y = b if mix_b is None else mix_b
    ka, kb = key(x), key(y)
    distance = fifths(ka, kb)
    evidence = chord_evidence(a, b)
    if mix_a is not None or mix_b is not None:
        whole = chord_evidence(x, y)
        # Count a pair only once. A clear conflict in either view wins.
        evidence = np.where((whole < 0) | (evidence < 0), -1, np.maximum(whole, evidence))
    compared = int(2 * np.count_nonzero(evidence))
    conflicts = int(2 * np.count_nonzero(evidence < 0))
    matched = int(2 * np.count_nonzero(evidence == 2))
    left, right = x.reshape(-1, 2, 12), y.reshape(-1, 2, 12)
    # A sparse sustained note can clash even when neither triad is identifiable.
    pa, pb = unit(left.mean(1)), unit(right.mean(1))
    exposed = np.minimum(pa.max(1), pb.max(1)) >= 0.80
    interval = (pa.argmax(1) - pb.argmax(1)) % 12
    clash = exposed & np.isin(interval, (1, 6, 11))
    pairs = pitch_agreement(left, right)
    supported = int(2 * np.count_nonzero((pairs >= 0.20) & (evidence >= 0) & ~clash))
    if len(x) % 4:
        bars = pairs
    else:
        bars = pitch_agreement(x.reshape(-1, 4, 12), y.reshape(-1, 4, 12))
    agreement = float(pitch_agreement(x, y))
    after = agreement if arrival is None else float(pitch_agreement(x[-8:], arrival))
    # Normalize chord penalties by actual coverage, never by unknown beats.
    adjustment = (3 * matched - 10 * conflicts) / max(1, compared)
    if distance is not None:
        adjustment += 3 if distance == 0 else 1 if distance == 1 else -4
    return Tonality(
        label(ka) if ka is not None else None,
        label(kb) if kb is not None else None,
        compared, conflicts, adjustment, distance, agreement, after, supported, float(bars.min()),
        int(2 * np.count_nonzero(clash)),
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


def stereo_pitches(audio, boundaries, rate):
    """Pool pitched peaks across both channels, including non-centered singing."""
    from scipy.fft import rfft
    from scipy.signal import resample_poly

    # 0.36 s windows resolve bass notes while keeping two or more looks per beat.
    decimation = 10
    samples = resample_poly(audio, 1, decimation, axis=0)
    width, hop, size = 1600, 400, 4096
    windows = np.lib.stride_tricks.sliding_window_view(samples, width, axis=0)[::hop]
    window = np.hanning(width).astype("f")
    centers = (np.arange(len(windows)) * hop + width // 2) * decimation
    beats = np.searchsorted(boundaries, centers, side="right") - 1
    result = np.zeros((len(boundaries) - 1, 12))
    hz = rate / (decimation * size)
    for start in range(0, len(windows), 64):
        frames = windows[start:start + 64]
        spec = rfft(frames * window, size, axis=-1)
        # Do not sum the channels before measuring power. Wide voices can cancel.
        mag = np.sqrt(np.sum(abs(spec[:, :, :int(1600 / hz)]) ** 2, axis=1))
        middle = mag[:, 1:-1]
        peaks = (middle > mag[:, :-2]) & (middle >= mag[:, 2:])
        peaks &= middle > np.maximum(0.02, mag.max(1, keepdims=True) * 0.05)
        row, col = np.nonzero(peaks)
        col += 1
        beat = beats[start + row]
        keep = (beat >= 0) & (beat < len(result)) & (col * hz >= 60)
        row, col, beat = row[keep], col[keep], beat[keep]
        amp = mag[row, col]
        left, right = mag[row, col - 1], mag[row, col + 1]
        offset = 0.5 * (right - left) / np.maximum(2 * amp - left - right, 1e-8)
        pitch = 69 + 12 * np.log2((col + offset) * hz / 440)
        nearest = np.rint(pitch)
        weight = amp ** 0.7 * np.cos((pitch - nearest) * np.pi * 0.9) ** 2
        np.add.at(result, (beat, nearest.astype(int) % 12), weight)
    return unit(result)
