"""Prepare a transition on a worker thread using full-length stereo PCM or memory maps."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from decision import Choice, describe, search
from planner import ChangeTrack
from render import render
from separation import RATE
from spatial_dsp import backing
from stereo import frame_moments

MIN_TRACK_SECONDS = 45


def _ignore(*args):
    pass


def analyze(a, b, *, first=0, separate=None, progress=_ignore, timings=None):
    """Rank plans in source coordinates. All candidates share the same two backing arrays."""
    if min(len(a), len(b)) < MIN_TRACK_SECONDS * RATE:
        return ChangeTrack("unsupported_track")
    if any(x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.float32 for x in (a, b)):
        raise ValueError("Expected stereo float32 PCM at 44100 Hz")

    # Use independent frame counts. Never round either midpoint to whole seconds.
    offset = len(a) - len(a) // 2
    tail, head = a[offset:], b[:len(b) // 2]
    progress(1, 0)
    start = perf_counter()
    sa, sb = frame_moments(tail), frame_moments(head)
    if timings is not None:
        timings["stereo"] = timings.get("stereo", 0.0) + (perf_counter() - start)

    start = perf_counter()
    if separate is None:
        left = backing(tail, lambda p: progress(2, p))
        right = backing(head, lambda p: progress(3, p))
    else:
        left, right = separate(tail, 2), separate(head, 3)
    if timings is not None:
        timings["separation"] = timings.get("separation", 0.0) + (perf_counter() - start)

    progress(4, 0)
    options = search(
        describe(tail, left, offset / RATE, spatial_frames=sa, previous=a[:offset]),
        describe(head, right, spatial_frames=sb),
        first,
    )
    if isinstance(options, ChangeTrack):
        return options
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
    a, b, stream_path, *, on_cue=_ignore, progress=_ignore, separate=None
) -> Transition | ChangeTrack:
    """Write gapless playback PCM to stream_path. Publish the route only on success."""
    ranked = analyze(a, b, separate=separate, progress=progress)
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
