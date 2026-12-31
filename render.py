"""Render one accepted Motto-Mix plan using separate vocal and backing envelopes."""

import numpy as np
import pyloudnorm as pyln
from scipy.signal import butter, resample_poly, sosfiltfilt

from decision import Choice
from dynamics import balance, curve, duck_backing, pickup_voice, voice_activity
from pickup import shape_pickup
from separation import RATE
from stretch import warp


def low(audio):
    sos = butter(2, 170, fs=RATE, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype("f")


def loudness(audio):
    return pyln.Meter(RATE).integrated_loudness(audio)


def true_peak(audio):
    peak = 0.0
    for k in range(0, len(audio), RATE * 4):
        start = max(0, k - 100)
        y = resample_poly(audio[start : k + RATE * 4 + 100], 4, 1, axis=0, window=("kaiser", 9.0))
        offset = (k - start) * 4
        peak = max(peak, np.max(abs(y[offset : offset + RATE * 16])))
    return float(peak)


def automation(x, backing, t, incoming, lift_db, *, other_voice=None, space_db=0.0):
    """t goes from 0 at the start of overlap to 1 on the new downbeat."""
    v = x - backing
    if other_voice is not None:
        backing = duck_backing(backing, t, other_voice)
    bass = low(backing)
    if incoming:
        # A quiet pickup may be lifted, but give up all extra gain before the drop.
        lift = 10 ** (lift_db / 20)
        gain = curve(t, [(-0.02, 0), (0.10, 0.55), (0.42, 0.95), (0.70, 1.0), (1, 1.0)])
        gain *= curve(t, [(0, 1.0), (0.35, lift), (0.80, lift), (0.95, 1.0)])
        if space_db:
            # Recover the full pickup before the first unprocessed downbeat.
            gain *= curve(t, [(0, 10 ** (-space_db / 20)), (0.78, 10 ** (-space_db / 20)), (0.98, 1)])
        lows = curve(t, [(0.25, 0), (0.74, 0.14), (0.93, 0.42), (0.997, 1.0)])
        vocals = pickup_voice(t)
        # Allow some of the quiet pickup vocal through, then restore unity.
        vocals *= np.sqrt(np.maximum(gain, 1.0))
        return gain * (backing + (lows - 1) * bass) + vocals * v
    lows = curve(t, [(0, 1), (0.60, 0.96), (0.90, 0.81), (0.966, 0.54), (0.996, 0)])
    mids = curve(t, [(0, 1), (0.54, 0.97), (0.82, 0.87), (0.943, 0.78), (0.987, 0.54), (1.0, 0)])
    vocals = curve(t, [(0, 1), (0.85, 1), (0.946, 0.50), (0.98, 0)])
    if space_db:
        # Let the backing change underneath the intact closing line.
        mids *= curve(t, [(0.35, 1), (0.86, 0.30), (1, 0)])
        vocals = curve(t, [(0, 1), (0.94, 1), (1, 0)])
    return bass * lows + (backing - bass) * mids + vocals * v


def resolve_strategy(choice, sweep):
    if sweep is not None:
        return "sweep" if sweep else "balanced"
    return choice.strategy


def outro_transition(a, b, choice):
    """Let an instrumental closing bar resolve before introducing B at its first beat."""
    from sweep import filter_move

    period = 60 / choice.bpm_a
    start = round(choice.a_start * RATE)
    handoff = round(choice.switch * RATE)
    entry = round(choice.b_start * RATE)
    # Keep the first two beats of A's quiet decay under B, without stretching the attacks.
    tail = min(round(2 * period * RATE), len(a) - handoff, len(b) - entry)
    if start < 0 or entry < 0 or entry > handoff - start or tail < 2:
        raise ValueError("Insufficient outro context")
    end = handoff + tail
    beat = (np.arange(start, end) - handoff) / (period * RATE) + 4
    # Sweep down the last three bars, then reopen for the natural ending.
    sweep = curve(
        beat, [(-12, 0), (-7, 0.40), (-3, 0.67), (-1.25, 0.79), (-0.35, 0.60), (2, 0.58), (6, 0.72)]
    )[:, 0]
    shape = curve(
        beat,
        [
            (-12, 1),
            (-6, 0.92),
            (-2, 0.68),
            (-1.25, 0.60),
            (-0.25, 0.94),
            (2.4, 0.94),
            (4, 1.8),
            (5, 1.35),
            (6, 0),
        ],
    )
    xa = filter_move(a[start:end], sweep, False) * shape
    xb = np.zeros_like(xa)
    first = handoff - entry - start
    xb[first:] = b[: entry + tail]
    # De-click only the file edges. Leave the incoming kick at full level.
    lead = min(entry // 2, round(0.008 * RATE))
    if lead > 1:
        xb[first : first + lead] *= curve(np.arange(lead), [(0, 0), (lead - 1, 1)])
    fade = min(tail, round(0.02 * RATE))
    xa[-fade:] *= curve(np.arange(fade), [(0, 1), (fade - 1, 0)])
    return xa, xb, start, entry + tail


def transition(a, b, backing_a, backing_b, choice: Choice, *, sweep=None, narrow=False):
    """Return two isolated, synchronized buses over the transition including overlap handles."""
    if resolve_strategy(choice, sweep) == "outro_bridge":
        return outro_transition(a, b, choice)
    start = round(choice.a_start * RATE)
    entry = round(choice.b_start * RATE)
    ta = np.rint(np.arange(choice.beats + 1) * RATE * 60 / choice.bpm_a).astype(int)
    tb = np.rint(np.arange(choice.beats + 1) * RATE * 60 / choice.bpm_b).astype(int)
    out = np.rint(np.array(choice.timeline.boundaries_s) * RATE).astype(int)
    length = out[-1]
    lead = min(start, entry, round(0.35 * RATE))
    tail = min(round(0.35 * RATE), len(b) - entry - tb[-1])
    if lead < 0 or tail < 2:
        raise ValueError("Plan outside track")
    # Give the stretcher context at both ends. The old track ends on the handoff,
    # the incoming song returns to its original master before the downbeat.
    left = min(start - (len(a) - len(backing_a)), RATE)
    right = min(len(backing_b) - entry - tb[-1], RATE)
    lead = min(lead, left)
    if left < 0 or right < tail:
        raise ValueError("Missing context")
    sa = slice(start - left, start + ta[-1])
    sb = slice(entry - lead, entry + tb[-1] + right)
    base_a = len(a) - len(backing_a)
    mode = resolve_strategy(choice, sweep)
    aa, bb = a[sa], b[sb]
    ba, bs = backing_a[sa.start - base_a : sa.stop - base_a], backing_b[sb]
    opts_a, opts_b = {}, {}
    process = automation
    if mode in ("sweep", "vocal_sweep"):
        from sweep import sweep_mix

        process = sweep_mix
        opts_a["narrow"] = opts_b["narrow"] = narrow
        opts_a["vocal_sweep"] = opts_b["vocal_sweep"] = mode == "vocal_sweep"
        if mode == "vocal_sweep" and choice.vocal_space_db > 0:
            opts_a["space_db"] = opts_b["space_db"] = choice.vocal_space_db
            spectrum = choice.stereo
            if spectrum is not None:
                high = spectrum["high"]["level_db"][1]
                presence = spectrum["presence"]["level_db"][1]
                opts_b["dark_intro"] = high < presence - 18
    elif mode == "vocal":
        opts_a["space_db"] = opts_b["space_db"] = choice.vocal_space_db
        core = slice(lead, lead + tb[-1])
        opts_a["other_voice"] = voice_activity(bb[core], bs[core], choice.beats)
        opts_b["other_voice"] = voice_activity(aa[left:], ba[left:], choice.beats)
    elif mode != "balanced":
        raise ValueError("Unknown transition strategy")
    pickup = choice.pickup if mode == "balanced" else None
    if pickup:
        beat = np.arange(-lead, tb[-1] + right) * choice.beats / tb[-1]
        bb, bs = shape_pickup(bb, bs, beat, 60 / choice.bpm_b, pickup)
    wa = process(aa, ba, np.arange(-left, ta[-1]) / ta[-1], False, 0, **opts_a)
    if pickup and pickup.hold_beats:
        # Keep the outgoing master dry until the incoming pickup actually begins.
        beat = np.arange(-left, ta[-1]) * choice.beats / ta[-1]
        wet = curve(beat, [(pickup.hold_beats, 0), (pickup.hold_beats + 1, 1)])
        wa = aa + wet * (wa - aa)
    wb = process(
        bb, bs, np.arange(-lead, tb[-1] + right) / tb[-1], True, choice.intro_lift_db, **opts_b
    )
    shifted_a = warp(wa, ta[1:] + left, out[1:] + left)
    shifted_b = warp(
        wb,
        np.r_[tb[1:] + lead, tb[-1] + lead + right],
        np.r_[out[1:] + lead, length + lead + right],
    )
    xa = np.zeros((length + lead + tail, 2), "f")
    xa[: length + lead] = shifted_a[left - lead :]
    xb = shifted_b[: len(xa)].copy()
    # Only join processed and unprocessed copies of the same source away from attacks.
    join = min(lead, round(0.075 * RATE))
    if join > 1:
        w = curve(np.arange(join), [(0, 0), (join - 1, 1)])
        xa[:join] = xa[:join] * w + a[start - lead : start - lead + join] * (1 - w)
    join = round(0.055 * RATE)
    guard = round(0.060 * RATE)
    end = lead + length
    w = curve(np.arange(join), [(0, 0), (join - 1, 1)])
    old = b[entry + tb[-1] - guard - join : entry + tb[-1] + tail]
    xb[end - guard - join : end - guard] = (
        xb[end - guard - join : end - guard] * (1 - w) + old[:join] * w
    )
    xb[end - guard :] = old[join:]
    fade = min(round(0.018 * RATE), len(xb))
    xb[:fade] *= curve(np.arange(fade), [(0, 0), (fade - 1, 1)])
    xa[end - fade : end] *= curve(np.arange(fade), [(0, 1), (fade - 1, 0)])
    return xa, xb, start - lead, entry + tb[-1] + tail


def render(
    a, b, backing_a, backing_b, choice, *, sweep=None, narrow=False, pre=6.0, post=10.0, energy=True, stream_path=None
):
    """Render only the transition and a short amount of neighboring material."""
    if not (1 <= pre <= 20 and 1 <= post <= 20):
        raise ValueError("Use 1 to 20 seconds of context per side")
    xa, xb, before, after = transition(
        a, b, backing_a, backing_b, choice, sweep=sweep, narrow=narrow
    )
    # Measure the same source regions used for planning, without copying entire tracks.
    la, lb = loudness(a[-len(backing_a):]), loudness(b[:len(backing_b)])
    match = 10 ** ((la - lb) / 20)
    overlap_start = round(choice.a_start * RATE)
    handoff = overlap_start + round(choice.timeline.boundaries_s[-1] * RATE)
    bridge = resolve_strategy(choice, sweep) == "outro_bridge"
    if bridge:
        handoff = round(choice.switch * RATE)
    start = max(0, overlap_start - round(pre * RATE))
    # The processed buses already include a short portion of B after the handoff.
    tail = before + len(xa) - handoff
    end_b = min(len(b), after + round(post * RATE) - tail)
    overlap = xa + match * xb
    changes = []
    protected = resolve_strategy(choice, sweep) in ("vocal", "vocal_sweep") and choice.vocal_space_db > 0
    if energy and not bridge and not protected:
        beats = np.arange(choice.beats + 1) * RATE * 60
        a_edges = overlap_start + np.rint(beats / choice.bpm_a).astype(int)
        b_edges = round(choice.b_start * RATE) + np.rint(beats / choice.bpm_b).astype(int)
        shared = (
            overlap_start
            - before
            + np.rint(np.array(choice.timeline.boundaries_s) * RATE).astype(int)
        )
        changes = balance(overlap, shared, (a, a_edges), (b, b_edges), match)
    x = np.concatenate((a[start:before], overlap, b[after:end_b] * match)).astype("f")
    # The player joins at exact PCM offsets. Keep file-edge fades exclusive
    # to the standalone preview; ease only the loudness match on the handles.
    if stream_path is not None:
        peak = true_peak(x)
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError("Invalid transition")
        g = min(10 ** ((-12.5 - la) / 20), 10 ** (-1.3 / 20) / peak)
        live = x * g
        front, back = before - start, end_b - after
        if front > 1:
            u = curve(np.arange(front), [(0, 1), (front-1, 0)])
            live[:front] += x[:front] * (1 - g) * u
        if back > 1:
            u = curve(np.arange(back), [(0, 0), (back-1, 1)])
            live[-back:] += b[after:end_b] * (1 - g * match) * u
        live.astype("<f4", copy=False).tofile(stream_path)
    n = round(0.35 * RATE)
    x[:n] *= curve(np.arange(n), [(0, 0), (n - 1, 1)])
    n = round(0.85 * RATE)
    x[-n:] *= curve(np.arange(n), [(0, 1), (n - 1, 0)])
    peak = true_peak(x)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid output peak")
    gain = min(10 ** ((-12.5 - la) / 20), 10 ** (-1.3 / 20) / peak)
    x *= gain
    if not np.isfinite(x).all():
        raise ValueError("Invalid output")
    return x, {
        "strategy": resolve_strategy(choice, sweep),
        "narrow_sweep": narrow and resolve_strategy(choice, sweep) in ("sweep", "vocal_sweep"),
        "energy_gain_db": changes,
        "resume_frame": int(end_b),
        "clip_start_s": start / RATE,
        "clip_switch_s": (handoff - start) / RATE,
        "true_peak_dbtp": float(20 * np.log10(peak * gain)),
        "gain_a_db": float(20 * np.log10(gain)),
        "gain_b_db": float(20 * np.log10(gain * match)),
    }
