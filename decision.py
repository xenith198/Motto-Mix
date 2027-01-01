"""Offline pair search for stereo tracks with a steady four-beat grid."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, correlate, sosfiltfilt

from cue_rank import adjustments, context, distance
from dynamics import pickup_bound
from expression import character, contrast_cost
from melody import backing_correlation, contour, held_note, line, line_cost, line_gaps, pickup_status, residual_levels, singing
from musical import Section, Tonality, at_boundary, pitch_agreement, sections, stereo_pitches, strategy, tonality
from pickup import Pickup, plan_pickup, pulse_map
from planner import ChangeTrack, propose
from separation import RATE
from stereo import BANDS, beat_moments, contrast, frame_moments, strong_contraction, width_change

Priority = Literal["end", "best"]


def check_priority(priority: Priority):
    if priority not in ("end", "best"):
        raise ValueError("priority must be 'end' or 'best'")


MIX_BEATS = tuple(range(8, 33, 4))
HOP = 220
FPS = RATE / HOP
TEMPO_LIMIT = 1.12
# The first phase pass samples every other hundredth of a BPM.
PHASE_STRIDE = 2


@dataclass(frozen=True)
class Grid:
    bpm: float
    phase: float
    confidence: float

    @property
    def period(self):
        return 60 / self.bpm


def mono_mix(x):
    """Mean of the two PCM channels without a reduction for every frame."""
    return (x[:, 0] + x[:, 1]) * .5


def onset(x):
    """Positive log magnitude changes, broadband and bass."""
    width = 2048
    windows = np.lib.stride_tricks.sliding_window_view(mono_mix(x), width)[::HOP]
    taper = np.hanning(width).astype("f")
    pieces = []
    for i in range(0, len(windows) - 2, 512):
        spectrum = np.fft.rfft(windows[i : i + 514] * taper, axis=1)
        mag = np.log1p(2 * np.abs(spectrum[:, :500]))
        delta = np.maximum(mag[2:] - mag[:-2], 0.0)
        pieces.append(np.stack((delta.sum(1), delta[:, :8].sum(1))))
    strength = np.concatenate(pieces, axis=1)
    return (np.arange(strength.shape[1]) * HOP + width / 2 + HOP) / RATE, strength


def tempo_scores(envelope, lag):
    env = envelope.astype(float)
    env -= env.mean()
    norm = env @ env
    if norm < 1e-7:
        return np.zeros_like(lag)
    ac = correlate(env, env, method="fft")[len(env) - 1 :] / norm
    return sum(
        w * np.interp(k * lag, np.arange(len(ac)), ac)
        for k, w in ((1, 0.35), (2, 0.25), (4, 0.25), (8, 0.15))
    )


def grid(times, strength):
    """Score multiple periods and verify the dominant pulse phase across thirds."""
    candidates = np.arange(7200, 16501) / 100
    lag = 60 * FPS / candidates
    scores = tempo_scores(strength[0], lag)
    best = scores.argmax()
    if scores[best] < 0.15:
        return None
    # Resolve competing metrical levels only when the bass has a clear preference.
    bass = tempo_scores(strength[1], lag)
    alternate = bass.argmax()
    if (
        abs(candidates[alternate] - candidates[best]) > 3
        and scores[alternate] >= max(0.15, scores[best] * 0.97)
        and bass[alternate] >= max(0.2, bass[best] + 0.05)
    ):
        best = alternate
    nearby = candidates[max(0, best - 38) : best + 39 : PHASE_STRIDE]
    return fit_phase(times, strength, nearby, scores[best])


def local_grid(times, strength):
    """Find a sustained pulse after a failed full-span fit, without using the other song."""
    # Two overlapping windows cover at least 48 s. Require phase agreement
    # at both ends of the overlap, then verify the complete run from scratch.
    width, step = 32, 16

    def measure(start, stop):
        lo, hi = np.searchsorted(times, (start, stop))
        t, f = times[lo:hi] - start, strength[:, lo:hi]
        return grid(t, f)

    def agrees(first, second, offset, duration):
        if abs(first.bpm - second.bpm) > .35:
            return False
        for t in (offset, offset + duration):
            a = (t - first.phase) / first.period
            b = (t - offset - second.phase) / second.period
            if abs(a - b - round(a - b)) * first.period > .035:
                return False
        return True

    runs = []
    run = []
    # Onset frames are centered inside the PCM, leaving a short margin at the end.
    duration = int(times[-1] + (1024 + HOP) / RATE + 1e-9)
    for start in range(0, duration - width + 1, step):
        pulse = measure(start, start + width)
        if pulse is None or pulse.confidence < .20:
            run = []
            continue
        if not run or not agrees(run[-1][1], pulse, step, width - step):
            run = []
            runs.append(run)
        run.append((start, pulse))

    for run in sorted(runs, key=lambda r: (len(r), sum(p.confidence for _, p in r)), reverse=True):
        if len(run) < 2:
            break
        start, stop = run[0][0], run[-1][0] + width
        fit = measure(start, stop)
        if fit and fit.confidence >= .20 and all(
            agrees(fit, p, pos - start, width) for pos, p in run
        ):
            return start, stop, fit
    return None


def near_tempo_limit(a, b):
    """Recheck either side of the threshold if grid resolution can change the result."""
    if a is None or b is None or a.projected or b.projected:
        return False
    slow, fast = sorted((a.pulse.bpm, b.pulse.bpm))
    uncertainty = PHASE_STRIDE / 200  # half a search step per track
    return abs(fast - TEMPO_LIMIT * slow) <= uncertainty * (1 + TEMPO_LIMIT) + 1e-9


def refine_grid(times, strength, bpm):
    """Check the missing phase candidates without bias toward the other track."""
    center = round(bpm * 100)
    neighbors = [center, center - 1, center + 1]
    tempos = [k / 100 for k in neighbors if 7200 <= k <= 16500]
    return fit_phase(times, strength, tempos, None)


def half_time_side(a, b):
    """Only revisit an otherwise incompatible pair within the measured tempo range."""
    if a is None or b is None:
        return None
    fast, slow = (a, b) if a.pulse.bpm > b.pulse.bpm else (b, a)
    half = fast.pulse.bpm / 2
    if fast.projected or half < 72 or fast.pulse.bpm <= TEMPO_LIMIT * slow.pulse.bpm:
        return None
    if max(half, slow.pulse.bpm) / min(half, slow.pulse.bpm) <= TEMPO_LIMIT:
        return 2 if fast is a else 3
    return None


def half_time_grid(times, strength, bpm):
    """Confirm a competing pulse on the original recording, independent of the other song."""
    lags = 60 * FPS / np.array([bpm, bpm / 2])
    primary, half = tempo_scores(strength[0], lags)
    if half < max(.15, .90 * primary):
        return None
    # A different metric level can put the strongest attacks off the old grid.
    return fit_phase(times, strength, [bpm / 2], half)


def fit_phase(times, strength, tempos, confidence):
    features = strength / np.maximum(1e-6, strength.mean(axis=1, keepdims=True))
    impulses = gaussian_filter1d(features[0] + 0.45 * features[1], 1.6)
    # Refine tempo and phase together, without assuming the first sound is beat one.
    fit = None
    for bpm in tempos:
        period = 60 / bpm
        phases = np.arange(0, period, 0.002)
        offsets = np.arange(1, int(times[-1] / period)) * period
        support = np.interp(offsets[:, None] + phases, times, impulses)
        means = support.mean(0)
        j = means.argmax()
        if fit is None or means[j] > fit[0]:
            stability = min(
                seg[:, j].mean() / max(1e-6, seg.mean()) for seg in np.array_split(support, 3)
            )
            fit = means[j], bpm, phases[j], stability
    _, bpm, phase, stability = fit
    if stability < 1.08:
        return None
    if confidence is None:
        confidence = tempo_scores(strength[0], np.array([60 * FPS / bpm]))[0]
        if confidence < .15:
            return None
    return Grid(float(bpm), float(phase), float(confidence))


def level(x):
    return 10 * np.log10(1e-10 + np.mean(x * x))


@lru_cache(maxsize=8)
def taper_for(frames):
    window = np.hanning(frames)
    window.setflags(write=False)
    return window


def chroma(x):
    """Pitch-class energy per beat from the backing track."""
    mono = mono_mix(x)
    n = 32768
    mag = np.abs(np.fft.rfft(mono * taper_for(len(mono)), n))
    bins = np.arange(45, 1000)
    pc = np.rint(69 + 12 * np.log2(bins * RATE / n / 440)).astype(int) % 12
    energy = np.bincount(pc, weights=mag[bins] ** 1.5, minlength=12)
    return energy / max(1e-10, np.linalg.norm(energy))


@dataclass
class Edge:
    pulse: Grid
    beats: np.ndarray
    loud: np.ndarray
    vocal: np.ndarray
    pitches: np.ndarray
    attacks: np.ndarray
    downbeat: int
    offset: float
    tone: np.ndarray
    rhythm: np.ndarray
    transients: np.ndarray | None = None
    bass_attacks: np.ndarray | None = None
    backing_flux: tuple[np.ndarray, np.ndarray] | None = None
    bass_sustain: np.ndarray | None = None
    stereo: np.ndarray | None = None
    projected: bool = False
    mix_pitches: np.ndarray | None = None
    melody: np.ndarray | None = None
    backing_corr: np.ndarray | None = None
    local_window: tuple[int, int] | None = None
    voice_levels: np.ndarray | None = None


def beat_blocks(times, length):
    """Bound filter scratch space. Discard a quarter second of context at internal edges."""
    for first in range(0, len(times) - 1, 16):
        stop = min(first + 16, len(times) - 1)
        lo = max(0, times[first] - RATE // 4)
        hi = min(length, times[stop] + RATE // 4)
        yield first, stop, lo, hi


def bass_sustain(backing, times):
    """Body of each beat, excluding the initial kick and the next attack."""
    sos = butter(3, [40, 100], fs=RATE, btype="bandpass", output="sos")
    widths = np.diff(times)
    starts = times[:-1] + np.rint(widths * 0.25).astype(int)
    stops = times[:-1] + np.rint(widths * 0.94).astype(int)
    levels = np.empty(len(widths))
    for first, stop, lo, hi in beat_blocks(times, len(backing)):
        low = sosfiltfilt(sos, backing[lo:hi], axis=0)
        for k in range(first, stop):
            levels[k] = level(low[starts[k] - lo : stops[k] - lo])
    return levels


def bass_phrase(edge, drop):
    """Require a recurring bass accent and two bars of sustained sub-bass lift."""
    if (
        edge.bass_sustain is None
        or edge.bass_attacks is None
        or drop < 16
        or drop + 8 > len(edge.beats)
        or edge.pulse.confidence < 0.4
        or min(edge.bass_attacks[drop - 8], edge.bass_attacks[drop]) < 2
        or edge.attacks[drop] < 0.75
    ):
        return 0.0
    levels = edge.bass_sustain
    before = np.median(levels[drop - 8 : drop])
    bars = levels[drop : drop + 8].reshape(2, 4)
    rise = np.median(bars, axis=1) - before
    if min(rise) < 4 or np.min(np.median(bars, axis=1)) < -24:
        return 0.0
    return float(np.median(bars) - before)


def beat_envelopes(backing, times):
    """Sample 3.5–10 kHz backing energy on a common 64-bin grid per beat."""
    sos = butter(3, [3500, 10000], fs=RATE, btype="bandpass", output="sos")
    edges = np.rint(np.linspace(times[0], times[-1], 64 * (len(times) - 1) + 1)).astype(int)
    result = np.empty((len(times) - 1, 64))
    for first, stop, lo, hi in beat_blocks(times, len(backing)):
        high = sosfiltfilt(sos, mono_mix(backing[lo:hi]))
        power = np.r_[0.0, np.cumsum(high**2)]
        cuts = edges[first * 64 : stop * 64 + 1] - lo
        result[first:stop] = np.sqrt(np.diff(power[cuts]) / np.diff(cuts)).reshape(-1, 64)
    return result


def accent_shift(a, b, end, drop):
    """Try delaying A's exit one beat only for consistent alternating accents."""
    if (
        a.transients is None
        or b.transients is None
        or min(end, drop) < 16
        or end + 1 >= len(a.beats)
    ):
        return 0

    def agreement(x, y):
        x = x.ravel() - x.mean()
        y = y.ravel() - y.mean()
        return max(similarity(x[1:-1], y[j : j + len(x) - 2]) for j in range(3))

    for k in (16, 8):
        x, y = a.transients[end - k : end - k + 9], b.transients[drop - k : drop - k + 8]
        base, shifted = agreement(x[:8], y), agreement(x[1:], y)
        if shifted < 0.4 or shifted - base < 0.3:
            return 0
    return 1


def preceding_grid(previous, t, flux):
    """Project a previous window only when the tail still supports that pulse and phase."""
    if len(previous) < 8 * RATE:
        return None
    p = grid(*onset(previous))
    if p is None or p.confidence < 0.25:
        return None
    phase = (p.phase - len(previous) / RATE) % p.period
    beats = np.arange(phase, t[-1], p.period)
    score = tempo_scores(flux[0], np.array([FPS * p.period]))[0]
    if score < 0.15 or np.mean(np.interp(beats, t, flux[0])) < 1.1 * flux[0].mean():
        return None
    return Grid(p.bpm, phase, min(p.confidence, float(score)))


def describe(x, backing, offset=0.0, *, spatial_frames=None, previous=None, check_bleed=False,
             measurement=None):
    if measurement is None:
        t, flux = onset(x)
        pulse = grid(t, flux)
    else:
        t, flux, pulse = measurement
    projected = pulse is None
    if projected and previous is not None:
        pulse = preceding_grid(previous, t, flux)
    if pulse is None:
        return None
    starts = np.arange(pulse.phase, len(x) / RATE, pulse.period)
    times = np.rint(starts * RATE).astype(int)
    spans = [slice(i, j) for i, j in pairwise(times)]
    loud = np.array([level(x[s]) for s in spans])
    vocal = np.array([level(x[s] - backing[s]) for s in spans])
    pitches = np.stack([chroma(backing[s]) for s in spans])
    # Bass attacks, harmonic changes, and section-level energy changes vote for bar phase.
    left = np.searchsorted(t, starts[:-1] - 0.035, side="right")
    right = np.searchsorted(t, starts[:-1] + 0.035)
    peaks = np.array([flux[:, i:j].max(1, initial=0) for i, j in zip(left, right, strict=True)])
    peaks /= np.maximum(peaks.mean(0), 1e-6)
    novelty = 1 - (pitches * np.roll(pitches, 1, axis=0)).sum(1)
    contrast = np.clip(abs(loud - np.roll(loud, 1)), 0, 16)
    emphasis = 0.9 * peaks[:, 1] + 0.2 * peaks[:, 0] + novelty + 0.08 * contrast
    bars = np.array([emphasis[i::4].mean() for i in range(4)])
    # Compare tone and beat accents only where the full mix is audible.
    active = loud > np.percentile(loud, 80) - 7
    indices = np.flatnonzero(active)
    if len(indices) < 8:
        return None
    freq = np.fft.rfftfreq(32768, 1 / RATE)
    band = np.searchsorted(freq, [40, 120, 300, 700, 2000, 5500, 12000, 16000])
    profiles = []
    for i in indices:
        wave = mono_mix(x[spans[i]])
        power = abs(np.fft.rfft(wave * taper_for(len(wave)), 32768)) ** 2
        profiles.append(10 * np.log10(1e-8 + np.add.reduceat(power, band)[:-1]))
    tone = np.median(profiles, axis=0)
    rhythm = np.array([np.median(peaks[i::4, 0]) for i in range(4)])
    return Edge(
        pulse,
        starts[:-1],
        loud,
        vocal,
        pitches,
        peaks[:, 0],
        int(bars.argmax()),
        offset,
        tone - tone.mean(),
        np.roll(rhythm, -bars.argmax()),
        beat_envelopes(backing, times),
        peaks[:, 1],
        onset(backing),
        bass_sustain(backing, times),
        beat_moments(frame_moments(x) if spatial_frames is None else spatial_frames, times),
        projected,
        stereo_pitches(x, times, RATE),
        contour(x, backing, times),
        backing_correlation(x, backing, times) if check_bleed else None,
        voice_levels=residual_levels(x, backing, times) if check_bleed else None,
    )


@dataclass(frozen=True)
class Choice:
    first: int
    a_start: float
    b_start: float
    beats: int
    bpm_a: float | None
    bpm_b: float | None
    score: float
    tone_gap: float
    harmony: float
    vocal_overlap: float
    intro_lift_db: float
    strategy: str = "balanced"
    tonality: Tonality | None = None
    phrase_bonus: float = 0.0
    sections_a: tuple[Section, ...] = ()
    sections_b: tuple[Section, ...] = ()
    accent_shift_beats: int = 0
    pickup: Pickup | None = None
    stereo: dict | None = None
    vocal_space_db: float = 0.0
    phrase_seconds: float = 0.0
    position_bonus: float = 0.0
    release_before_pickup: bool = False
    continuity_distance: float | None = None
    continuity_bonus: float = 0.0
    tempo_flexibility: tuple[float, ...] = ()

    @property
    def timeline(self):
        if self.phrase_seconds:
            return None
        weights = self.tempo_flexibility
        return propose(self.bpm_a, self.bpm_b, self.beats,
                       flexibility=weights if len(weights) == self.beats else ())

    @property
    def switch(self):
        if self.phrase_seconds:
            return self.a_start + self.phrase_seconds
        if self.strategy == "outro_bridge":
            return self.a_start + (self.beats + 4) * 60 / self.bpm_a
        return self.a_start + self.timeline.boundaries_s[-1]


def rank_choices(choices, priority: Priority, offset, span):
    """Position only affects ranking after all musical checks have passed."""
    check_priority(priority)
    if priority == "end":
        ranked = []
        for choice in choices:
            duration = choice.phrase_seconds or choice.beats * 60 / choice.bpm_a
            if choice.strategy == "outro_bridge":
                duration += 4 * 60 / choice.bpm_a
            exit_fraction = min(1.0, (choice.a_start + duration - offset) / span)
            bonus = 16.0 * float(exit_fraction)
            ranked.append(replace(choice, score=choice.score + bonus, position_bonus=bonus))
        choices = ranked
    return sorted(choices, key=lambda c: -c.score)


def similarity(a, b):
    return float(a @ b / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def entry_contrast(b: Edge, drop: int) -> float:
    """Measure a bar lift or the return from a break into a sustained first vocal."""
    before, after = b.loud[drop - 4 : drop], b.loud[drop : drop + 4]
    contrast = float(np.median(after) - np.median(before))
    # Only the local lead-in needs to be free of foreground singing.
    # A loud instrumental build can mask the one-beat break in the bar medians.
    voice = b.vocal[drop : drop + 4]
    if (
        np.max(b.vocal[drop - 8 : drop]) <= -26
        and voice[0] > -24
        and np.count_nonzero(voice > -24) >= 3
        and before[-1] <= np.median(before[:-1]) - 6
        and after[0] >= before[-1] + 6
    ):
        return max(contrast, float(np.median(after) - before[-1]))
    # An internal instrumental break can resolve to a new verse without a level jump.
    if drop >= 8 and drop + 8 <= len(b.beats) and np.any(b.vocal[: drop - 8] > -24):
        if (
            np.max(b.vocal[drop - 8 : drop]) < -32
            and voice[0] > -24
            and np.count_nonzero(b.vocal[drop : drop + 8] > -24) >= 5
        ):
            contrast = max(contrast, 6.0)
    # A long instrumental build can reach full level before the first vocal.
    # Require both bars of singing and a strong, sustained preceding rise.
    if drop >= 16 and drop + 8 <= len(b.beats) and np.max(b.vocal[drop - 16 : drop]) <= -30:
        lead = b.vocal[drop : drop + 8]
        rise = np.median(before) - np.median(b.loud[max(0, drop - 32) : drop - 8])
        if (
            rise >= 6
            and min(lead[:2]) > -24
            and np.count_nonzero(lead > -24) >= 5
            and np.median(after) >= np.median(before) - 3
        ):
            return max(contrast, float(rise))
    return contrast


def outro_strategy(a, b, i, j, mode):
    """For a large drop in sustained texture, require a playable instrumental ending."""
    if any(edge.transients is None or edge.bass_sustain is None for edge in (a, b)):
        return mode

    def texture(edge, span):
        # Normalize within each beat so mastering gain doesn't decide the direction.
        level = edge.loud[span]
        bed = np.median(edge.transients[span], axis=1)
        high = 20 * np.log10(np.maximum(bed, 1e-8))
        return np.median(high - level), np.median(edge.bass_sustain[span] - level)

    high_a, low_a = texture(a, i)
    high_b, low_b = texture(b, j)
    if high_a - high_b < 12 or low_a - low_b < 4:
        return mode
    end = i.stop
    if end + 6 > len(a.beats) or j.start != 0 or b.beats[0] > b.pulse.period:
        return None
    tail = slice(end, end + 4)
    # A full bar free of strong bass and vocals, with room for the new downbeat.
    bar = a.loud[tail]
    if (
        np.max(a.vocal[end:]) > -32
        or np.max(a.bass_sustain[tail]) > -32
        or np.median(bar) < -28
        or bar[-1] > np.median(bar[:3]) - 6
        or np.max(a.loud[end + 4 :]) > -30
        or b.attacks[0] < 0.6
        or b.bass_attacks is None
        or b.bass_attacks[0] < 1.5
    ):
        return None
    return "outro_bridge"


def quiet_tail(a):
    """Find an extended low-activity ending after a clear musical release."""
    for k in range(a.downbeat, len(a.beats) - 7, 4):
        if k < 8 or np.max(a.vocal[k:]) > -34:
            continue
        prior = np.median(a.loud[k - 8 : k])
        if np.median(a.loud[k:]) > min(-30, prior - 7):
            continue
        if np.median(a.attacks[k - 8 : k]) < 0.65:
            continue
        quiet = (a.attacks[k:] < 0.55) & (a.loud[k:] < -29)
        if quiet[:4].sum() >= 3 and quiet.mean() >= 0.85:
            return k
    return len(a.beats)


def entry_candidates(b, allow_bass):
    """Check each incoming bar once, including the last full bar before the midpoint."""
    for drop in range(b.downbeat, len(b.beats) - 3, 4):
        if drop < 8 or np.median(b.loud[drop : drop + 4]) < -24:
            continue
        if b.local_window is not None and drop + 8 > len(b.beats):
            continue
        b_entry = entry_contrast(b, drop)
        sustained = b_entry < 3
        if sustained:
            if not allow_bass or drop < 16 or drop not in MIX_BEATS:
                continue
            b_entry = bass_phrase(b, drop)
        # A bass downbeat can follow a brighter pickup. Require independent
        # evidence of a sustained bar lift before using the bass attack alone.
        bass_entry = (
            b.bass_attacks is not None
            and b.bass_attacks[drop] >= 1.5
            and np.median(b.loud[drop : drop + 4]) - np.median(b.loud[drop - 4 : drop]) >= 6
        )
        if b_entry < 3 or (b.attacks[drop] < 0.55 and not bass_entry):
            continue
        yield drop, b_entry, sustained


def exit_contrast(a, end):
    """Evaluate both possible exits before comparing accents against the incoming bars."""
    if end >= len(a.beats) or np.max(a.vocal[end : end + 2]) > -24:
        return 0.0
    last_bar = np.median(a.loud[end - 4 : end])
    if last_bar < np.median(a.loud[end - 8 : end - 4]) - 6:
        return 0.0
    contrast = float(last_bar - np.median(a.loud[end : end + 4]))
    # A verse can resolve into an instrumental section at the same loudness.
    if end + 4 <= len(a.beats) and np.max(a.vocal[end : end + 4]) < -32:
        voice = a.vocal[end - 4 : end]
        if np.count_nonzero(voice > -24) >= 2 and voice[-1] < -28:
            contrast = max(contrast, 6.0)
    return contrast


def rhythmic_exit(a, end):
    """Find a break in the drums and bass even when a new line follows it.

    Require a vocal rest one beat before the boundary. The renderer closes
    the foreground in that rest and keeps the backing on the grid.
    """
    if (
        end < 8 or end + 8 > len(a.beats) or a.projected or a.pulse.confidence < 0.4
        or a.bass_sustain is None or a.stereo is None
    ):
        return 0.0
    rest = a.vocal[end - 2]
    lead = np.max(a.vocal[end - 8:end - 2])
    if (
        lead < -24 or rest > -28 or rest > lead - 8
        or rest > a.loud[end - 2] - 12 or a.vocal[end - 1] > a.loud[end - 1] - 9
    ):
        return 0.0
    before, after = slice(end - 8, end), slice(end, end + 8)
    if np.median(a.attacks[before]) < 1 or np.median(a.loud[before]) < -22:
        return 0.0
    bass = np.median(a.bass_sustain[before]) - np.median(a.bass_sustain[after])
    # Compare the last bar against the following two in the original
    # stereo mix. A separator may assign bright drum hits to the foreground.
    band = list(BANDS).index("high")
    treble = a.stereo[end - 4:end + 8, band, :2].mean(axis=1)
    high = 10 * np.log10((np.median(treble[:4]) + 1e-10) / (np.median(treble[4:]) + 1e-10))
    if bass < 6 or high < 4:
        return 0.0
    return float(min(14, (bass + high) / 2))


def activity(edge, span, reference):
    """Local beat activity relative to this track's own active passages."""
    level = np.median(edge.loud[span]) - reference
    attack = np.clip(np.median(edge.attacks[span]) / 1.2, 0, 1)
    energy = np.clip((level + 15) / 12, 0, 1)
    if edge.bass_sustain is None:
        return float((attack + energy) / 2)
    bass = np.median(edge.bass_sustain[span]) - reference
    return float(0.4 * attack + 0.4 * energy + 0.2 * np.clip((bass + 24) / 16, 0, 1))


def interleaved_lines(va, vb):
    """Block a second lead entering before the last line has resolved.

    Two established leads can alternate syllables without sharing a single
    loud beat. A single accent or the planned pickup alone is insufficient.
    """
    left = np.flatnonzero(va >= 0.70)
    right = np.flatnonzero(vb >= 0.70)
    return len(left) >= 2 and len(right) >= 2 and left[-1] > right[0]


def abrupt_change(a, b, end, drop):
    """A short overlap cannot conceal a large change of percussion and brightness."""
    if a.stereo is None or b.stereo is None:
        return False

    def texture(edge, span):
        power = np.mean(edge.stereo[span, 4, :2], axis=1)
        high = 10 * np.log10(power + 1e-12)
        return np.median(edge.attacks[span]), np.median(high - edge.loud[span])

    attack_a, high_a = texture(a, slice(end - 8, end))
    attack_b, high_b = texture(b, slice(drop, drop + 8))
    return ((attack_a - attack_b > 0.65 and high_a - high_b > 6)
            or (attack_b - attack_a > 0.65 and high_b - high_a > 6))


def rhythm_bridge(a, b, i, j, tonal, exit_db, entry_db, sustained):
    """Only introduce percussion early when the melody needs a separate entrance."""
    return (
        not sustained and i.stop - i.start <= 16
        and not tonal.conflicting_beats and not tonal.exposed_clash_beats
        and tonal.fifths_distance in (0, 1, 2)
        and tonal.agreement >= 0.30 and tonal.arrival_agreement >= 0.35
        and min(exit_db, entry_db) >= 5
        and min(a.pulse.confidence, b.pulse.confidence) >= 0.35
        and np.max(a.vocal[i.stop - 2:i.stop]) < -30
        and np.max(b.vocal[j]) < -32
        and np.percentile(b.attacks[j], 75) >= 0.75
    )


def texture_mismatch(a, b, diagnostics=None):
    """Detect a simultaneous change in sustained bass and upper-band balance."""
    def profile(edge):
        active = edge.loud > np.percentile(edge.loud, 80) - 9
        if edge.stereo is None or edge.bass_sustain is None or active.sum() < 8:
            return None
        power = edge.stereo[active, :, :2].mean(axis=2)
        db = 10 * np.log10(np.maximum(power, 1e-12))
        upper = np.median(db[:, list(BANDS).index("presence"):] - db[:, :1], axis=0)
        low = np.median(edge.bass_sustain[active] - edge.loud[active])
        return low, upper

    x, y = profile(a), profile(b)
    if x is None or y is None:
        return False
    low = x[0] - y[0]
    # Two of presence, high and air must move in the same direction as bass.
    high = np.median(x[1] - y[1])
    if diagnostics is not None:
        diagnostics.update(low=float(low), high=float(high))
    return abs(low) >= 5 and np.sign(low) * high >= 4


def sung_release(a, end):
    """Allow one bar for the new backing alone after a sustained final line."""
    return (
        not a.projected and end + 8 <= len(a.beats)
        and exit_contrast(a, end) >= 9
        and np.count_nonzero(a.vocal[end - 4:end] > -26) >= 3
        and np.count_nonzero(a.vocal[end - 8:end - 4] > -26) >= 2
    )


def tempo_flexibility(a, b, i, j, va, vb):
    """Move speed most in vocal gaps and away from strong shared attacks."""
    if a.pulse.bpm == b.pulse.bpm:
        return ()
    voice = np.maximum(va, vb)
    hits = np.clip(np.minimum(a.attacks[i], b.attacks[j]) / 2, 0, 1)
    return tuple(map(float, 1 - .65 * voice - .25 * hits))


def phrase_length(n, start_b, boundary_a, boundary_b):
    """Allow intermediate bar counts only at an observed phrase opening."""
    return n in (8, 16, 32) or start_b == 0 or max(boundary_a, boundary_b) >= .62


def shared_instrumental_bar(a, b, i, j):
    """Verify just the pitched overlap. Bar two carries percussion alone."""
    left, right = slice(i, i + 4), slice(j, j + 4)
    x, y = a.mix_pitches[left], b.mix_pitches[right]
    p, q = a.pitches[left], b.pitches[right]
    tonal = tonality(p, q, mix_a=x, mix_b=y)
    if (tonal.conflicting_beats or tonal.exposed_clash_beats
            or tonal.fifths_distance not in (None, 0, 1)):
        return None
    # A common prominent pitch must persist in the master and backing.
    # Reject flat spectra and a disagreement in either half of the bar.
    common = np.ones(12, dtype=bool)
    for u, v in ((x, y), (p, q)):
        if np.min(pitch_agreement(u.reshape(2, 2, 12), v.reshape(2, 2, 12))) <= 0:
            return None
        for chord in (u.mean(axis=0), v.mean(axis=0)):
            common &= chord >= .80 * chord.max()
    return tonal if common.any() else None


def drum_carries(a, b, entries, music_end, first, gap, rhythm, diagnostics):
    """Look inside A's instrumental outro for a beat to carry B's sparse intro."""
    if (a.projected or b.projected or b.local_window is not None or rhythm < .90
            or min(a.pulse.confidence, b.pulse.confidence) < .4
            or any(e.mix_pitches is None or e.stereo is None or e.bass_sustain is None
                   for e in (a, b))):
        return
    sung = np.flatnonzero(a.vocal[:music_end] > -26)
    if not len(sung):
        return
    ref_a, ref_b = (np.percentile(e.loud, 80) for e in (a, b))
    for drop, rise, sustained in entries:
        j = drop - 8
        if (sustained or rise < 5 or drop + 8 > len(b.beats)
                or np.max(b.vocal[:drop]) > -35 or np.max(b.attacks[j:drop]) > .65
                or np.max(b.bass_sustain[j:drop]) > -30
                or np.median(b.loud[j:drop]) < -26 or b.attacks[drop] < 1):
            continue
        target = character(b, slice(drop, drop + 8), ref_b)
        if target is None:
            continue
        for i in range(a.downbeat, music_end - 7, 4):
            if i < sung[-1] + 5 or np.max(a.vocal[i-2:i+8]) > -32:
                continue
            span = slice(i, i + 8)
            hits = a.attacks[span].reshape(2, 4)
            if (np.min(hits.max(axis=1)) < 1.25 or similarity(*hits) < .90
                    or np.median(a.loud[span]) < ref_a - 6):
                continue
            source = character(a, span, ref_a)
            if source is None:
                continue
            cost = contrast_cost(source, target)
            if cost is None or cost > 3:
                continue
            if diagnostics is not None:
                diagnostics["instrumental"] += 1
                diagnostics["tested"] += 1
            tonal = shared_instrumental_bar(a, b, i, j)
            if tonal is None:
                if diagnostics is not None:
                    diagnostics["rejected"]["instrumental"] += 1
                continue
            harmony = float(np.mean((a.pitches[i:i+4] * b.pitches[j:j+4]).sum(1)))
            lift = float(np.clip(np.median(a.loud[span] - b.loud[j:drop]) - 3, 0, 4))
            score = 55 + 10 * tonal.agreement + 10 * harmony + 5 * similarity(*hits) - cost
            yield Choice(first, float(a.offset + a.beats[i]), float(b.beats[j]),
                         8, a.pulse.bpm, b.pulse.bpm, float(score), gap, harmony,
                         0., lift, "drum_carry", tonal, tempo_flexibility=(1.,) * 8)


def quiet_intro(a, b, end, drop, rhythm, gap):
    """Exchange a quiet instrumental intro for A's drums before B's pickup.

    Check the two exposed phrases across the percussion break. A's last
    eight beats lose their tonal body, so they cannot supply key evidence.
    """
    if (drop not in (16, 32) or end < drop or drop + 8 > len(b.beats)
            or a.projected or b.projected or b.local_window is not None
            or min(a.pulse.confidence, b.pulse.confidence) < .4
            or rhythm < .92 or gap > 5
            or max(a.pulse.bpm, b.pulse.bpm) > 1.03 * min(a.pulse.bpm, b.pulse.bpm)
            or any(e.mix_pitches is None or e.bass_sustain is None or e.melody is None
                   for e in (a, b)) or a.transients is None):
        return None
    # A quiet repeated figure followed by a one-beat pickup. Keep that
    # pickup intact, including any unpitched consonant before the first note.
    intro = slice(0, drop-1)
    arrival = slice(drop, drop+8)
    level = np.median(b.loud[intro])
    if (level < -38 or np.max(b.loud[intro]) > level + 6
            or np.median(b.loud[arrival]) - level < 12
            or np.max(b.vocal[intro]) > -32 or np.max(b.bass_sustain[intro]) > -32
            or np.max(b.attacks[intro]) > .7 or b.attacks[drop] < 1
            or b.vocal[drop-1] < -26 or b.loud[drop-1] < level + 8
            or np.count_nonzero(b.vocal[arrival] > -26) < 3
            or pitch_agreement(b.mix_pitches[:7], b.mix_pitches[drop-8:drop-1]) < .8):
        return None
    cut = end-8
    phrase, kit = slice(cut-8, cut), slice(cut, end)
    # Do not remove the end of a lead or mistake a soft instrumental
    # release for a usable drum bed.
    if (np.max(a.vocal[cut-2:cut]) > -32 or np.max(a.vocal[cut-4:cut]) > -26
            or held_note(singing(a), cut) or held_note(singing(a), end)
            or np.max(a.vocal[kit]) > -22 or np.max(a.vocal[end-2:end]) > -28
            or np.count_nonzero(a.vocal[kit] > -26) > 1
            or np.median(a.vocal[kit] - a.loud[kit]) > -14
            or np.min(a.attacks[kit].reshape(2, 4).max(axis=1)) < 1.1
            or np.median(a.transients[kit].max(axis=1)) < .015
            or abs(np.median(a.loud[phrase]) - np.median(b.loud[arrival])) > 5):
        return None
    evidence = tonality(a.pitches[phrase], b.pitches[arrival],
                        mix_a=a.mix_pitches[phrase], mix_b=b.mix_pitches[arrival])
    return evidence if evidence.can_layer(8) else None


def percussion_intros(a, b, blocked, first, gap, rhythm, diagnostics):
    """Recheck blocked full-mix starts with B's lead muted until a new phrase."""
    if (not blocked or b.voice_levels is None or b.melody is None or a.melody is None
            or a.projected or b.projected or gap > 5 or rhythm < .90
            or min(a.pulse.confidence, b.pulse.confidence) < .25
            or max(a.pulse.bpm, b.pulse.bpm) > 1.002 * min(a.pulse.bpm, b.pulse.bpm)
            or a.bass_sustain is None or b.bass_sustain is None or b.transients is None):
        return
    left, right = singing(a), singing(b)
    for end, drop, rise, cost in blocked:
        if (min(end, drop) < 20 or drop + 8 > len(b.beats) or rise < 4 or cost > 4
                or not sung_release(a, end) or held_note(left, end)
                or a.vocal[end] > -27 or np.max(a.vocal[end+1:end+4]) > -35
                or np.max(a.bass_sustain[end-8:end]) > -34):
            continue
        closing = line(left, end-8, end, last=True)
        if closing is None or closing[0] < end-1:
            continue
        # Require audible backing attacks in both middle bars and a bass
        # break before B returns. A strong lead alone cannot supply the beat.
        hits = b.transients[drop-12:drop-4].reshape(2, -1)
        if (np.min(hits.max(axis=1)) < .01 or np.min(hits.max(axis=1) / (hits.mean(axis=1) + 1e-8)) < 2
                or b.attacks[drop] < .8 or np.max(b.bass_sustain[drop-3:drop]) > -30
                or b.bass_sustain[drop] < np.max(b.bass_sustain[drop-3:drop]) + 8):
            continue
        if diagnostics is not None:
            diagnostics["percussion"] = diagnostics.get("percussion", 0) + 1
            diagnostics["tested"] += 1
        # The renderer unmutes the master inside this half-beat only.
        rest = b.voice_levels[drop-1, 4:]
        onset = b.voice_levels[drop, :4]
        opening = line(right, drop, drop+8, last=False)
        if (np.max(rest) > -24 or np.median(onset) - np.max(rest) < 7
                or np.any(b.melody[drop-1, 4:, 1] >= .72)
                or opening is None or opening[0] > drop+1):
            if diagnostics is not None:
                diagnostics["rejected"]["opening"] += 1
            continue
        score = 55 + min(10, rise) + 5 * rhythm - cost - line_cost(line_gaps(closing, opening, end, drop))
        yield Choice(first, float(a.offset + a.beats[end-16]), float(b.beats[drop-16]),
                     16, a.pulse.bpm, b.pulse.bpm, float(score), gap, 0., 0., 0.,
                     "percussion_intro", tempo_flexibility=(1.,) * 16)


def search(a: Edge | None, b: Edge | None, first=0, *, priority: Priority = "end", diagnostics=None):
    """Rank bar-aligned handoffs. Fail closed when overlap evidence is insufficient."""
    check_priority(priority)
    counts = Counter()
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(bpm=[e.pulse.bpm if e is not None else None for e in (a, b)],
                           rejected=counts, exits=0, tested=0, eligible=0, intense=0,
                           releases=0, alignment=0, no_length=0)
        if b is not None and b.local_window is not None:
            diagnostics["local_window"] = b.local_window
    if a is None or b is None:
        return ChangeTrack("unreliable_beats")
    ratio = max(a.pulse.bpm, b.pulse.bpm) / min(a.pulse.bpm, b.pulse.bpm)
    gap = float(np.mean(abs(a.tone - b.tone)))
    rhythm = similarity(a.rhythm, b.rhythm)
    texture = texture_mismatch(a, b, diagnostics)
    if diagnostics is not None:
        diagnostics.update(ratio=ratio, gap=gap, rhythm=rhythm, texture=bool(texture))
    if ratio > TEMPO_LIMIT or gap > 7 or rhythm < 0.72 or texture:
        return ChangeTrack("style_mismatch")
    music_end = quiet_tail(a)
    if a.projected and music_end == len(a.beats):
        return ChangeTrack("unreliable_beats")
    allow_bass = (
        b.local_window is None and min(a.pulse.confidence, b.pulse.confidence) >= 0.4
        and rhythm >= 0.9 and ratio <= 1.03
    )
    entries = list(entry_candidates(b, allow_bass))
    if diagnostics is not None:
        diagnostics["entries"] = len(entries)
    if not entries:
        return ChangeTrack("no_candidate")
    regions_a, regions_b = sections(a), sections(b)
    ref_a, ref_b = (np.percentile(e.loud, 80) for e in (a, b))
    # Compare the outgoing groove with what the listener will hear after B
    # takes over. A sparse lead-in alone can disguise an energetic downbeat.
    arrivals = {k: activity(b, slice(k, k + 8), ref_b) for k, _, _ in entries}
    # Match the sounding bars to the arrangement after the pickup.
    incoming = {k: character(b, slice(k, k + 8), ref_b) for k, _, _ in entries}
    outgoing = {}
    full_a = a.pitches if a.mix_pitches is None else a.mix_pitches
    full_b = b.pitches if b.mix_pitches is None else b.mix_pitches
    voice_a, voice_b = singing(a), singing(b)
    pickups = {}
    blocked = []
    quiet_options = []
    before, after = {}, {}
    ranked = []
    bass_options = []
    for boundary in range(a.downbeat, len(a.beats), 4):
        if boundary < min(MIX_BEATS):
            continue
        release = boundary > music_end
        if release:
            # The last sung bar provides the exit, never a peak in its reverb.
            if boundary != music_end + 4 or not sung_release(a, music_end):
                break
            exits = (exit_contrast(a, music_end), 0.0)
            breaks = (0.0, 0.0)
        else:
            exits = (exit_contrast(a, boundary), exit_contrast(a, boundary + 1))
            breaks = (rhythmic_exit(a, boundary), rhythmic_exit(a, boundary + 1))
        if max(exits + breaks) < 3:
            continue
        if diagnostics is not None:
            diagnostics["releases" if release else "exits"] += 1
        for drop, b_entry, sustained in entries:
            shift = accent_shift(a, b, boundary, drop)
            end = boundary + shift
            if (release and sustained) or (shift and end > music_end):
                if diagnostics is not None:
                    diagnostics["alignment"] += 1
                continue
            a_exit = exits[shift]
            early = (
                breaks[shift] >= 3 and not sustained and b_entry >= 6
                and arrivals[drop] >= 0.65 and b.vocal[drop - 1] > -26
                and np.max(b.vocal[drop - 8:drop - 1]) < -32
                and np.count_nonzero(b.vocal[drop:drop + 4] > -26) >= 2
            )
            if early:
                a_exit = max(a_exit, breaks[shift])
            if a_exit < 3:
                if diagnostics is not None:
                    diagnostics["alignment"] += 1
                continue
            live_end = min(end, music_end)
            last = slice(live_end - 8, live_end)
            if live_end not in outgoing:
                outgoing[live_end] = character(a, last, ref_a)
            cost = contrast_cost(outgoing[live_end], incoming[drop])
            if cost is None:
                if diagnostics is not None:
                    diagnostics["intense"] += 1
                continue
            departure = activity(a, last, ref_a)
            has_length = False
            for n in MIX_BEATS:
                if sustained and (n < 16 or drop != n):
                    continue
                if min(end, drop) < n:
                    continue
                # A local window is not the beginning of the recording.
                # Leave a bar of evidence for pre-entry vocal and pitch checks.
                if b.local_window is not None and drop - n < 4:
                    continue
                i, j = slice(end - n, end), slice(drop - n, drop)
                boundary_a = at_boundary(regions_a, a.offset + a.beats[i.start])
                boundary_b = at_boundary(regions_b, b.offset + b.beats[j.start])
                if not phrase_length(n, j.start, boundary_a, boundary_b):
                    continue
                has_length = True
                if diagnostics is not None:
                    diagnostics["tested"] += 1
                live_a = slice(i.start, live_end)
                live_b = slice(j.start, drop - (end - live_end))
                if release and n < 16:
                    counts["short"] += 1
                    continue
                if release and (
                    np.max(b.vocal[j]) >= -32
                    or np.median(b.loud[live_b]) < max(-30, np.median(a.loud[live_a]) - 12)
                    or np.median(b.loud[drop - 8:drop - 4]) < -30
                    or np.median(b.loud[drop - 4:drop]) < -30
                ):
                    counts["release"] += 1
                    continue
                # Multiple exits and lengths can share one incoming start.
                if j.start not in pickups:
                    pickups[j.start] = pickup_status(b, j.start)
                if pickups[j.start] == "pickup":
                    counts["pickup"] += 1
                    if n == 16 and not (release or early or shift or sustained):
                        blocked.append((end, drop, b_entry, cost))
                    continue
                aa, bb = a.loud[i], b.loud[j]
                if min(np.median(aa), np.median(bb)) < -40:
                    counts["quiet"] += 1
                    continue
                # Account for the quiet intro before estimating potential vocal collisions.
                lift = float(np.clip(np.median(aa - bb) - 7, 0, 12))
                # Use the larger bound across automatic and manually selectable modes.
                voice_lift = pickup_bound(n, lift)
                va = np.clip((a.vocal[i] + 36) / 14, 0, 1)
                if early:
                    # Only ignore the beat removed from A by the render plan.
                    va[-1] = 0
                vb = np.clip((b.vocal[j] + voice_lift + 36) / 14, 0, 1)
                overlap = float(np.mean(va * vb))
                if overlap > 0.16 or (va * vb).max() > 0.68 or interleaved_lines(va, vb):
                    counts["voices"] += 1
                    continue
                harmony = float(np.mean((a.pitches[live_a] * b.pitches[live_b]).sum(1)))
                if harmony < 0.18:
                    counts["pitch"] += 1
                    continue
                structure = min(1, a_exit / 14) * 0.5 + min(1, b_entry / 14) * 0.5
                # Favor clear space at both exposed ends, independent of song position.
                clearance = 1 - 0.5 * (va[-2:].mean() + vb[:2].mean())
                musical_fraction = np.clip((music_end - i.start) / n, 0, 1)
                # A rubric for comparison, not a calibrated listening score.
                score = (
                    30 * structure
                    + 20 * clearance
                    + 15 * harmony * musical_fraction
                    + 10 * rhythm
                    + 10 * min(n / 32, 1)
                    + 15 * (1 - overlap / 0.16)
                    - gap
                    - 75 * (ratio - 1)
                )
                if score < 56:
                    counts["weak"] += 1
                    continue
                tonal = tonality(
                    a.pitches[live_a], b.pitches[live_b],
                    mix_a=full_a[live_a], mix_b=full_b[live_b],
                    arrival=full_b[live_b.stop:drop + 8],
                )
                if release:
                    layered = tonal.can_resolve(full_a[live_a], full_b[live_b])
                else:
                    layered = tonal.can_layer(n)
                if not layered and (release or not rhythm_bridge(
                    a, b, i, j, tonal, a_exit, b_entry, sustained
                )):
                    # Only revisit clear, full intro starts. Never waive the
                    # ordinary vocal, style or score gates to recover a mix.
                    if (not (release or early or sustained or shift) and j.start == 0
                            and not tonal.conflicting_beats and not tonal.exposed_clash_beats
                            and a_exit >= 8 and b_entry >= 10 and cost <= 3 and score - cost >= 56):
                        evidence = quiet_intro(a, b, end, drop, rhythm, gap)
                        if evidence is not None:
                            quiet_options.append(Choice(
                                first, float(a.offset + a.beats[i.start]), float(b.beats[0]), n,
                                a.pulse.bpm, b.pulse.bpm, float(score - cost), gap,
                                evidence.agreement, 0., min(10., lift), "quiet_intro", evidence,
                                sections_a=regions_a, sections_b=regions_b,
                                tempo_flexibility=tempo_flexibility(a, b, i, j, va, vb),
                            ))
                    if tonal.conflicting_beats or tonal.exposed_clash_beats:
                        counts["clash"] += 1
                    elif tonal.fifths_distance is not None and tonal.fifths_distance > 1:
                        counts["key"] += 1
                    else:
                        counts["uncertain"] += 1
                    continue
                if n == 8 and layered and abrupt_change(a, b, end, drop):
                    counts["abrupt"] += 1
                    continue
                # Reward clear phrase starts only after the original compatibility gate.
                bonus = 1.5 * (boundary_a + boundary_b)
                score += bonus + tonal.adjustment
                score += 10 * (tonal.agreement - 0.5) + 5 * (tonal.arrival_agreement - 0.5)
                if score >= 56:
                    # Rank only accepted candidates. A strong change in level
                    # with no common pulse should not win on contrast alone.
                    opening = activity(a, slice(i.start, i.start + 8), ref_a)
                    mismatch = abs(arrivals[drop] - departure) * 0.7 + abs(arrivals[drop] - opening) * 0.3
                    score -= 22 * max(0, mismatch - 0.20)
                    if score < 56:
                        counts["groove"] += 1
                        continue
                    # Protect the actual vocal cuts, including early closure
                    # before a pickup. The next lead may precede B's downbeat.
                    stop = end - int(early)
                    if held_note(voice_a, stop) or held_note(voice_b, j.start):
                        counts["held"] += 1
                        continue
                    left = line(voice_a, max(i.start, stop - 8), stop, last=True)
                    right = line(voice_b, j.start, drop + 8, last=False)
                    gaps = line_gaps(left, right, end, drop)
                    phrasing = line_cost(gaps)
                    if phrasing is None:
                        counts["voices"] += 1
                        continue
                    score -= cost + phrasing
                    if not layered:
                        mode = "rhythm_bridge"
                    else:
                        mode = "vocal" if early or release else strategy(a, b, i, j, lift)
                    image = None
                    if a.stereo is not None and b.stereo is not None:
                        image = contrast(a.stereo[i], b.stereo[j])
                    if sustained:
                        mode = outro_strategy(a, b, i, j, mode)
                        if mode is None or (
                            mode == "outro_bridge"
                            and image is not None
                            and strong_contraction(image)
                        ):
                            counts["outro"] += 1
                            continue
                    pickup = None
                    if (
                        mode == "balanced"
                        and n >= 16
                        and lift > 3
                        and a.backing_flux is not None
                        and b.backing_flux is not None
                    ):
                        pickup = plan_pickup(
                            pulse_map(a.backing_flux, a.beats[i.start], a.pulse.period, n),
                            pulse_map(b.backing_flux, b.beats[j.start], b.pulse.period, n),
                            (a.pulse.period + b.pulse.period) / 2,
                            b.vocal[j],
                        )
                    space = 0.0
                    if mode == "vocal" and max(b.vocal[j]) < -32:
                        # Protect a soft solo line from a much louder instrumental pickup.
                        lead = a.vocal[i]
                        active = (lead > -32) & (lead > aa - 8)
                        if active.mean() >= 0.375:
                            space = float(np.clip(np.median((bb - lead)[active]) - 3, 0, 8))
                    if n >= 16 and space >= 3 and width_change(image, expanding=True):
                        mode = "vocal_sweep"
                    if live_end not in before:
                        before[live_end] = context(a, voice_a, live_end, ref_a, outgoing=True)
                    if drop not in after:
                        after[drop] = context(b, voice_b, drop, ref_b, outgoing=False)
                    target = bass_options if sustained else ranked
                    target.append(
                        Choice(
                            first,
                            float(a.offset + a.beats[end - n]),
                            float(b.beats[drop - n]),
                            n,
                            a.pulse.bpm,
                            b.pulse.bpm,
                            float(score),
                            gap,
                            harmony,
                            overlap,
                            lift,
                            mode,
                            tonal,
                            bonus,
                            regions_a,
                            regions_b,
                            shift,
                            pickup,
                            image,
                            space,
                            release_before_pickup=early,
                            continuity_distance=distance(before[live_end], after[drop]),
                            tempo_flexibility=tempo_flexibility(a, b, i, j, va, vb),
                        )
                    )
                else:
                    counts["weak"] += 1
            if diagnostics is not None and not has_length:
                diagnostics["no_length"] += 1
    if not ranked and not bass_options:
        if diagnostics is not None:
            diagnostics["instrumental"] = 0
        ranked.extend(drum_carries(a, b, entries, music_end, first, gap, rhythm, diagnostics))
    if not ranked and not bass_options:
        ranked.extend(percussion_intros(a, b, blocked, first, gap, rhythm, diagnostics))
    if not ranked and not bass_options and quiet_options:
        ranked.extend(quiet_options)
        if diagnostics is not None:
            diagnostics["quiet_intro"] = len(quiet_options)
            diagnostics["tested"] += len(quiet_options)
    if diagnostics is not None:
        diagnostics["eligible"] = len(ranked) + len(bass_options)
        diagnostics["starts"] = Counter(pickups.values())
        for k, status in pickups.items():
            if status == "pickup":
                diagnostics["pickup_example"] = (
                    float(b.offset + b.beats[k]), float(b.vocal[k-1] - b.loud[k-1]),
                    float(b.vocal[k] - b.loud[k]),
                )
                break
    accepted = ranked or bass_options
    if not accepted:
        return ChangeTrack("no_candidate")
    bonuses = adjustments([c.continuity_distance for c in accepted])
    scored = [replace(c, score=c.score + bonus, continuity_bonus=bonus)
              for c, bonus in zip(accepted, bonuses, strict=True)]
    return rank_choices(scored, priority, a.offset, a.beats[music_end - 1] + a.pulse.period)
