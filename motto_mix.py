"""Prepare a transition on a worker thread using full-length stereo PCM or memory maps."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from decision import (Choice, Priority, check_priority, describe, grid, half_time_grid, half_time_side, local_grid,
                      near_tempo_limit, onset, refine_grid, search)
from planner import ChangeTrack
from render import render
from separation import RATE
from spatial_dsp import backing
from stereo import frame_moments

MIN_TRACK_SECONDS = 45


def _ignore(*args):
    pass


def analyze(
    a, b, *, first=0, priority: Priority = "end", separate=None, progress=_ignore,
    timings=None, cache_analysis=None, cache_half_time=None, cache_refined=None, cache_local=None,
    stereo_voice=None, diagnostics=None,
):
    """Rank plans in source coordinates.

    A custom separator can return a zero-argument loader on a cache miss.
    Cached features can then reject a pair without recomputing missing stems.
    Optional cache_analysis(part, compute) returns Edge or None. Cache by full
    PCM, role (2 outgoing, 3 incoming), separator, stereo_voice and analysis version.
    Optional cache_half_time, cache_refined and cache_local use this contract, each in
    its own namespace. A cached None means the original grid was retained.
    Stereo calibration defaults on for the built-in DSP. Set stereo_voice=True
    for a custom adapter that supplies cached DSP backing.
    """
    check_priority(priority)
    if min(len(a), len(b)) < MIN_TRACK_SECONDS * RATE:
        return ChangeTrack("unsupported_track")
    if any(x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.float32 for x in (a, b)):
        raise ValueError("Expected stereo float32 PCM at 44100 Hz")

    # Use independent frame counts. Never round either midpoint to whole seconds.
    offset = len(a) - len(a) // 2
    tail, head = a[offset:], b[:len(b) // 2]

    if stereo_voice is None:
        stereo_voice = separate is None

    def inspect(samples, part, previous=None):
        start = perf_counter()
        if separate is None:
            stem = backing(samples, lambda p: progress(part, p))
        else:
            stem = separate(samples, part)
        if timings is not None:
            timings["separation"] = timings.get("separation", 0.0) + (perf_counter() - start)

        def materialize():
            nonlocal stem
            if callable(stem):
                begin = perf_counter()
                stem = stem()
                if timings is not None:
                    timings["separation"] += perf_counter() - begin
            return stem

        incoming_onsets = None

        def compute(measurement=None, window=None):
            nonlocal incoming_onsets
            # Avoid separating or analyzing stereo frames twice on a failed grid.
            if part == 3 and measurement is None and len(samples) >= 48 * RATE:
                progress(1, 0)
                incoming_onsets = onset(samples)
                pulse = grid(*incoming_onsets)
                if pulse is None:
                    return None
                measurement = (*incoming_onsets, pulse)
            materialize()
            span = slice(None) if window is None else slice(window[0] * RATE, window[1] * RATE)
            audio = samples[span]
            progress(1, 0)
            start = perf_counter()
            if stereo_voice:
                from foreground import calibrate, observations
                frames = []

                def observe(spec, scale):
                    frames.append(observations(spec, scale, include_side=True))

                spatial = frame_moments(audio, observe=observe)
            else:
                spatial = frame_moments(audio)
            if timings is not None:
                timings["stereo"] = timings.get("stereo", 0.0) + (perf_counter() - start)
            edge = describe(audio, stem[span], offset / RATE if part == 2 else 0.,
                            spatial_frames=spatial, previous=previous,
                            check_bleed=part == 3 and not stereo_voice, measurement=measurement)
            if stereo_voice and frames:
                edge = calibrate(edge, np.vstack(frames), incoming=part == 3)
            if edge is not None and window is not None:
                # Calibrate on the excerpt, then move all lookup times back to
                # the original B timeline used by the renderer and preview.
                edge.local_window = window
                edge.beats += window[0]
                t, strength = edge.backing_flux
                edge.backing_flux = (t + window[0], strength)
            return edge

        edge = compute() if cache_analysis is None else cache_analysis(part, compute)

        def remeasure(fit, cache):
            def measure():
                progress(1, 0)
                times, flux = onset(samples)
                pulse = fit(times, flux, edge.pulse.bpm)
                if pulse is None or pulse.bpm == edge.pulse.bpm:
                    return None
                return compute((times, flux, pulse))

            return measure() if cache is None else cache(part, measure)

        def local():
            progress(1, 0)
            times, strength = incoming_onsets if incoming_onsets is not None else onset(samples)
            match = local_grid(times, strength)
            if match is None:
                return None
            start, stop, pulse = match
            lo, hi = np.searchsorted(times, (start, stop))
            return compute((times[lo:hi] - start, strength[:, lo:hi], pulse), (start, stop))

        return materialize, edge, remeasure, local

    load_left, outgoing, refit_left, _ = inspect(tail, 2, a[:offset])
    load_right, incoming, refit_right, find_local = inspect(head, 3)
    retry_local = outgoing is not None and incoming is None and len(head) >= 48 * RATE
    if retry_local:
        incoming = find_local() if cache_local is None else cache_local(3, find_local)
    # A whole-track refit cannot stand in for the locally verified beat grid.
    side = None if retry_local else half_time_side(outgoing, incoming)
    refine = not retry_local and near_tempo_limit(outgoing, incoming)
    if refine:
        initial = [outgoing.pulse.bpm, incoming.pulse.bpm]
        outgoing = refit_left(refine_grid, cache_refined) or outgoing
        incoming = refit_right(refine_grid, cache_refined) or incoming
    elif side is not None:
        original = [outgoing.pulse.bpm, incoming.pulse.bpm]
        refit = refit_left if side == 2 else refit_right
        alternative = refit(half_time_grid, cache_half_time)
        if alternative is not None:
            if side == 2:
                outgoing = alternative
            else:
                incoming = alternative
    progress(4, 0)
    options = search(outgoing, incoming, first, priority=priority, diagnostics=diagnostics)
    if retry_local and diagnostics is not None:
        diagnostics["checked_local"] = True
    if refine and diagnostics is not None:
        diagnostics["initial_bpm"] = initial
    elif side is not None and diagnostics is not None:
        diagnostics.update(original_bpm=original, half_time_side=side, half_time=alternative is not None)
    if outgoing is None and incoming is None:
        from phrases import instrumental_phrases

        options = instrumental_phrases(
            tail, head, load_left(), load_right(), offset, first=first, priority=priority
        ) or options
    if isinstance(options, ChangeTrack):
        return options
    left, right = load_left(), load_right()
    return [(choice, left, right) for choice in options]


@dataclass(frozen=True)
class Transition:
    """Frame offsets on the output timeline, except resume which indexes the original B."""

    start: int
    cue: int
    handoff: int
    resume: int
    choice: Choice
    preview: np.ndarray

    @property
    def join_frames(self) -> int:
        return len(self.preview)


def prepare(
    a, b, stream_path, *, priority: Priority = "end", on_cue=_ignore, progress=_ignore, separate=None,
    cache_analysis=None, cache_half_time=None, cache_refined=None, cache_local=None,
    stereo_voice=None, diagnostics=None,
) -> Transition | ChangeTrack:
    """Write gapless playback PCM to stream_path. Publish the route only on success."""
    ranked = analyze(a, b, priority=priority, separate=separate, progress=progress,
                     cache_analysis=cache_analysis, cache_half_time=cache_half_time, cache_refined=cache_refined,
                     cache_local=cache_local, stereo_voice=stereo_voice, diagnostics=diagnostics)
    if isinstance(ranked, ChangeTrack):
        return ranked
    plan, left, right = ranked[0]
    cue = round(plan.a_start * RATE)
    on_cue(cue)
    progress(5, 0)
    preview, stats = render(
        a, b, left, right, plan, pre=4.5, post=10, stream_path=str(stream_path)
    )
    start = round(stats["clip_start_s"] * RATE)
    return Transition(
        start=start,
        cue=cue,
        handoff=start + round(stats["clip_switch_s"] * RATE),
        resume=stats["resume_frame"],
        choice=plan,
        preview=preview,
    )
