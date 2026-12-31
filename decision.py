"""Offline pair search for stereo tracks with a steady four-beat grid."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, correlate, sosfiltfilt

from dynamics import pickup_bound
from musical import Section, Tonality, at_boundary, sections, strategy, tonality
from pickup import Pickup, plan_pickup, pulse_map
from planner import ChangeTrack, propose
from separation import RATE
from stereo import beat_moments, contrast, frame_moments, strong_contraction, width_change

MIX_BEATS = (8, 16, 32)
HOP = 220
FPS = RATE / HOP


@dataclass(frozen=True)
class Grid:
    bpm: float
    phase: float
    confidence: float

    @property
    def period(self):
        return 60 / self.bpm


def onset(x):
    """Positive log magnitude changes, broadband and bass."""
    width = 2048
    windows = np.lib.stride_tricks.sliding_window_view(x.mean(1), width)[::HOP]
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
    features = strength / np.maximum(1e-6, strength.mean(axis=1, keepdims=True))
    impulses = gaussian_filter1d(features[0] + 0.45 * features[1], 1.6)
    # Refine tempo and phase together, without assuming the first sound is beat one.
    fit = None
    for bpm in candidates[max(0, best - 38) : best + 39 : 2]:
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
    return Grid(float(bpm), float(phase), float(scores[best]))


def level(x):
    return 10 * np.log10(1e-10 + np.mean(x * x))


def chroma(x):
    """Pitch-class energy per beat from the backing track."""
    mono = x.mean(1)
    n = 32768
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n))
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
        high = sosfiltfilt(sos, backing[lo:hi].mean(1))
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


def describe(x, backing, offset=0.0, *, spatial_frames=None, previous=None):
    t, flux = onset(x)
    pulse = grid(t, flux)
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
        wave = x[spans[i]].mean(1)
        power = abs(np.fft.rfft(wave * np.hanning(len(wave)), 32768)) ** 2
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
    )


@dataclass(frozen=True)
class Choice:
    first: int
    a_start: float
    b_start: float
    beats: int
    bpm_a: float
    bpm_b: float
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

    @property
    def timeline(self):
        return propose(self.bpm_a, self.bpm_b, self.beats)

    @property
    def switch(self):
        if self.strategy == "outro_bridge":
            return self.a_start + (self.beats + 4) * 60 / self.bpm_a
        return self.a_start + self.timeline.boundaries_s[-1]


def similarity(a, b):
    return float(a @ b / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def entry_contrast(b: Edge, drop: int) -> float:
    """Measure a bar lift or the return from a break into a sustained first vocal."""
    before, after = b.loud[drop - 4 : drop], b.loud[drop : drop + 4]
    contrast = float(np.median(after) - np.median(before))
    # A loud instrumental build can mask the one-beat break in the bar medians.
    voice = b.vocal[drop : drop + 4]
    if (
        np.max(b.vocal[:drop]) <= -26
        and voice[0] > -24
        and np.count_nonzero(voice > -24) >= 3
        and before[-1] <= np.median(before[:-1]) - 6
        and after[0] >= before[-1] + 6
    ):
        return max(contrast, float(np.median(after) - before[-1]))
    # A long instrumental build can reach full level before the first vocal.
    # Require both bars of singing and a strong, sustained preceding rise.
    if drop >= 16 and drop + 8 <= len(b.beats) and np.max(b.vocal[:drop]) <= -30:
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


def entry_candidates(b, first_voice, allow_bass):
    """Check each incoming bar once, including the last full bar before the midpoint."""
    for drop in range(b.downbeat, len(b.beats) - 3, 4):
        if drop - max(MIX_BEATS) > first_voice:
            break
        if drop < 8 or np.median(b.loud[drop : drop + 4]) < -24:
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


def exit_contrast(a, end, last_voice):
    """Evaluate both possible exits before comparing accents against the incoming bars."""
    if end >= len(a.beats) or end <= last_voice:
        return 0.0
    last_bar = np.median(a.loud[end - 4 : end])
    if last_bar < np.median(a.loud[end - 8 : end - 4]) - 6:
        return 0.0
    return float(last_bar - np.median(a.loud[end : end + 4]))


def search(a: Edge | None, b: Edge | None, first=0):
    """Rank bar-aligned handoffs. Fail closed when overlap evidence is insufficient."""
    if a is None or b is None:
        return ChangeTrack("unreliable_beats")
    ratio = max(a.pulse.bpm, b.pulse.bpm) / min(a.pulse.bpm, b.pulse.bpm)
    gap = float(np.mean(abs(a.tone - b.tone)))
    rhythm = similarity(a.rhythm, b.rhythm)
    if ratio > 1.12 or gap > 7 or rhythm < 0.72:
        return ChangeTrack("style_mismatch")
    music_end = quiet_tail(a)
    if a.projected and music_end == len(a.beats):
        return ChangeTrack("unreliable_beats")
    # The overlap may include a lead line, but never cut past a strong one.
    last_voice = np.flatnonzero(a.vocal > -24).max(initial=-1)
    first_voice = np.flatnonzero(b.vocal > -26).min(initial=len(b.beats))
    allow_bass = (
        min(a.pulse.confidence, b.pulse.confidence) >= 0.4 and rhythm >= 0.9 and ratio <= 1.03
    )
    entries = list(entry_candidates(b, first_voice, allow_bass))
    if not entries:
        return ChangeTrack("no_candidate")
    regions_a, regions_b = sections(a), sections(b)
    ranked = []
    bass_options = []
    for boundary in range(a.downbeat, len(a.beats), 4):
        # A one-beat accent correction may still clear the last vocal.
        if boundary < 12 or boundary < last_voice:
            continue
        if a.projected and boundary > music_end:
            continue
        exits = (exit_contrast(a, boundary, last_voice), exit_contrast(a, boundary + 1, last_voice))
        if max(exits) < 3:
            continue
        for drop, b_entry, sustained in entries:
            shift = accent_shift(a, b, boundary, drop)
            end = boundary + shift
            a_exit = exits[shift]
            if a_exit < 3:
                continue
            for n in MIX_BEATS:
                if sustained and (n < 16 or drop != n):
                    continue
                if min(end, drop) < n:
                    continue
                if drop - n > first_voice:
                    continue
                i, j = slice(end - n, end), slice(drop - n, drop)
                aa, bb = a.loud[i], b.loud[j]
                if min(np.median(aa), np.median(bb)) < -40:
                    continue
                # Account for the quiet intro before estimating potential vocal collisions.
                lift = float(np.clip(np.median(aa - bb) - 7, 0, 12))
                # Use the larger bound across automatic and manually selectable modes.
                voice_lift = pickup_bound(n, lift)
                va = np.clip((a.vocal[i] + 36) / 14, 0, 1)
                vb = np.clip((b.vocal[j] + voice_lift + 36) / 14, 0, 1)
                overlap = float(np.mean(va * vb))
                if overlap > 0.16 or (va * vb).max() > 0.68:
                    continue
                harmony = float(np.mean((a.pitches[i] * b.pitches[j]).sum(1)))
                if harmony < 0.18:
                    continue
                structure = min(1, a_exit / 14) * 0.5 + min(1, b_entry / 14) * 0.5
                # Do not reward waiting through ambience or aligning background noise as chords.
                skipped = max(0, music_end - end)
                keep = 1 - min(1, (drop - n + skipped) / 32)
                musical_fraction = np.clip((music_end - i.start) / n, 0, 1)
                # A rubric for comparison, not a calibrated listening score.
                score = (
                    30 * structure
                    + 20 * keep
                    + 15 * harmony * musical_fraction
                    + 10 * rhythm
                    + 10 * min(n / 32, 1)
                    + 15 * (1 - overlap / 0.16)
                    - gap
                    - 75 * (ratio - 1)
                )
                if score < 56:
                    continue
                tonal = tonality(a.pitches[i], b.pitches[j])
                if tonal.conflicting_beats >= 0.75 * n:
                    continue
                # Reward clear phrase starts only after the original compatibility gate.
                bonus = 1.5 * (
                    at_boundary(regions_a, a.offset + a.beats[i.start])
                    + at_boundary(regions_b, b.offset + b.beats[j.start])
                )
                score += bonus + tonal.adjustment
                if score >= 56:
                    mode = strategy(a, b, i, j, lift)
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
                        )
                    )
    return sorted(ranked or bass_options, key=lambda c: -c.score) or ChangeTrack("no_candidate")
