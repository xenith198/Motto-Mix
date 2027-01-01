"""Render one accepted Motto-Mix plan using separate vocal and backing envelopes."""

import numpy as np
import pyloudnorm as pyln
from scipy.signal import butter, resample_poly, sosfiltfilt

from decision import Choice
from dynamics import balance, curve, duck_backing, pickup_voice, vocal_mask, voice_activity
from pickup import shape_pickup
from separation import RATE
from stretch import warp_pair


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
    if other_voice is not None:
        from sweep import filter_move

        upper = filter_move((backing - bass) * mids + vocals * v, t, False, gentle=True)
        return bass * lows + upper
    return bass * lows + (backing - bass) * mids + vocals * v


def bass_pickup_depth(choice, intro, following, backing, voice_a, voice_b):
    """Detect a bass-led instrumental pickup with a strong first downbeat.

    Use only original source frames. Leave immediate vocal entries and soft
    solo lines on the existing vocal protection path.
    """
    if (choice.intro_lift_db < 3 or choice.vocal_space_db or choice.beats < 8
            or np.max(voice_a) <= 0.25 or np.max(voice_b) >= 0.15):
        return 0.0
    beat = round(RATE * 60 / choice.bpm_b)
    if len(backing) < 2 * beat or len(following) < 2 * beat:
        return 0.0
    if np.max(voice_activity(following[:2 * beat], backing[:2 * beat], 2)) >= 0.15:
        return 0.0
    power = np.mean(intro ** 2)
    if power < 1e-7 or np.mean(low(intro) ** 2) < 0.40 * power:
        return 0.0
    before = np.mean(intro[-4 * beat:] ** 2)
    after = np.mean(backing[:beat] ** 2)
    jump = 10 * np.log10((after + 1e-10) / (before + 1e-10))
    return float(np.clip((jump - 4) / 5, 0, 1))


def vocal_pickup(x, backing, t, incoming, lift_db, *, other_voice):
    """Trade the bass before the downbeat and soften the closing vocal separately."""
    from sweep import filter_move

    voice = x - backing
    backing = duck_backing(backing, t, other_voice)
    bass = low(backing)
    if incoming:
        lift = min(10 ** (lift_db / 20), 1.85)
        gain = curve(t, [(0, 0), (0.23, 0.48), (0.50, 1)])
        gain *= curve(t, [(0.14, 1), (0.55, min(lift, 1.45)), (0.72, min(lift, 1.45)),
                          (0.86, lift), (0.96, lift), (0.985, 1)])
        lows = curve(t, [(0.26, 0), (0.425, 0.20), (0.55, 0.86), (0.72, 1)])
        detail = curve(t, [(0.28, 1), (0.55, 1.20), (0.82, 1.32), (0.96, 1.32), (0.985, 1)])
        return gain * (bass * lows + (backing - bass) * detail) + pickup_voice(t) * voice

    lows = curve(t, [(0.36, 1), (0.51, 0.55), (0.65, 0.09), (0.78, 0)])
    mids = curve(t, [(0.34, 1), (0.56, 0.78), (0.75, 0.67), (0.88, 0.49), (0.96, 0.34), (1, 0)])
    sweep = np.interp(t, [0, 0.4, 0.64, 0.83, 0.965, 1], [0, 0.24, 0.47, 0.69, 0.89, 1])
    body = filter_move(backing - bass, sweep, False)
    # The backing already has its own full sweep.
    voice = filter_move(voice, t, False, gentle=True)
    return bass * lows + body * mids + voice * curve(t, [(0.88, 1), (0.99, 0)])


def release_tail(xa, xb, end, beat, depth):
    """Carry only diffuse midrange over the downbeat. Both buses finish dry."""
    from scipy.signal import oaconvolve

    # Short stereo room response. Exclude direct sound and bass to avoid a
    # second kick or intelligible echoes. Keep the response identical on replay.
    dry = xa[end - 5 * beat:end].copy()
    dry *= curve(np.arange(len(dry)) / beat, [(0, 0), (2, 1)])
    response = np.random.default_rng(7).standard_normal((round(3.5 * beat), 2)).astype("f")
    response *= np.exp(-1.05 * np.arange(len(response)) / beat).astype("f")[:, None]
    response[:round(0.06 * beat)] = 0
    response /= np.linalg.norm(response, axis=0)
    tail = len(xa) - end
    wet = oaconvolve(dry, response, axes=0)[:len(dry) + tail]
    band = butter(2, [370, 6200], fs=RATE, output="sos", btype="bandpass")
    wet = sosfiltfilt(band, wet, axis=0).astype("f")
    wet *= curve(np.arange(len(wet)) / beat, [
        (0, 0), (2, 0.42), (4, 1.0), (5, 1.32), (5 + (tail - 1) / beat, 0)
    ])
    xa[end - len(dry):] += wet * depth
    xb *= curve((np.arange(len(xb)) - end) / beat, [
        (-0.3, 1), (-0.04, 1 - 0.24 * depth), (0.45, 1 - 0.16 * depth), (min(1.75, (tail - 1) / beat), 1)
    ])


def resolve_strategy(choice, sweep):
    if choice.strategy in ("resonance", "rhythm_bridge", "drum_carry", "percussion_intro", "quiet_intro"):
        return choice.strategy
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


def percussion_transition(a, b, backing_a, backing_b, choice):
    """Align near-unison beats and let A's quiet release survive the handoff."""
    from scipy.ndimage import map_coordinates
    from sweep import filter_move, percussion_bed

    if choice.beats != 16 or max(choice.bpm_a, choice.bpm_b) > 1.002 * min(choice.bpm_a, choice.bpm_b):
        raise ValueError("Invalid percussion intro")
    start, entry = round(choice.a_start * RATE), round(choice.b_start * RATE)
    period_a, period_b = RATE * 60 / choice.bpm_a, RATE * 60 / choice.bpm_b
    out = np.rint(np.array(choice.timeline.boundaries_s) * RATE).astype(int)
    lead, tail = round(.75 * RATE), round(.90 * RATE)
    resume = entry + round(16 * period_b) + tail
    pos = np.arange(-lead, out[-1] + tail)
    beat = np.interp(pos, out, np.arange(17))
    beat[:lead] = pos[:lead] / period_a
    beat[-tail:] = 16 + np.arange(tail) / period_b

    def sample(audio, loc):
        if loc[0] < 0 or loc[-1] > len(audio) - 1:
            raise ValueError("Missing percussion intro context")
        lo, hi = max(0, int(loc[0]) - 12), int(loc[-1]) + 13
        return np.column_stack([map_coordinates(ch, [loc-lo], order=3) for ch in audio[lo:hi].T])

    # Both channels and the corresponding stem follow exactly the same clock.
    ta = start + beat * period_a
    tb = entry + beat * period_b
    tb += curve(beat, [(15, 0), (15.9, 1)])[:, 0] * (round(16 * period_b) - 16 * period_b)
    tb[-tail:] = np.arange(resume-tail, resume)
    left = sample(a, ta)
    bed = sample(backing_a, ta - (len(a) - len(backing_a)))
    voice = left - bed
    voice += .62 * (filter_move(voice, beat / 16, False, gentle=True) - voice)
    # Use a fixed handle for the tail so a one-second post-roll always
    # includes some dry B, even at slower tempos.
    release = beat.copy()
    release[-tail:] = np.linspace(16, 18.2, tail)
    voice *= curve(release, [(0, 1), (7, 1.06), (12, 1.13), (15.75, 1.06),
                             (16.15, .9), (16.95, .38), (18.1, 0)])
    bed = filter_move(bed, beat / 18, False, gentle=True)
    xa = voice + bed * curve(release, [(0, 1), (5, .95), (9, .77), (14, .64), (16, .47), (17.85, 0)])
    xa[:lead] = a[start-lead:start]
    xa[release >= 18.1] = 0

    xb = percussion_bed(sample(backing_b, tb), beat)
    # Restore the master during the verified rest, ahead of the new consonant.
    restore = curve(beat, [(15.5, 0), (15.9, 1)])
    xb += restore * (sample(b, tb) - xb)
    xb *= curve(release, [(0, 1), (12, 1), (15.8, .87), (16.7, .94), (18.15, 1)])
    dry = np.count_nonzero(release >= 18.15)
    xb[-dry:] = b[resume-dry:resume]
    return xa, xb, start - lead, resume


def transition(a, b, backing_a, backing_b, choice: Choice, *, sweep=None, narrow=False):
    """Return two isolated, synchronized buses over the transition including overlap handles."""
    if choice.strategy == "percussion_intro":
        return percussion_transition(a, b, backing_a, backing_b, choice)
    if choice.strategy == "resonance":
        from phrases import resonance_transition

        return resonance_transition(a, b, choice)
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
    if choice.release_before_pickup:
        # End A's vocal in the detected rest before B's one-beat pickup.
        # The backing stays live and follows the original tempo map.
        beat = (np.arange(len(aa)) - len(aa)) * choice.beats / ta[-1]
        aa = ba + (aa - ba) * curve(beat, [(-2, 1), (-1.15, 0)])
    opts_a, opts_b = {}, {}
    process = automation
    depth = 0.0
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
    elif mode == "quiet_intro":
        from sweep import quiet_intro_mix

        process = quiet_intro_mix
        opts_a["beats"] = opts_b["beats"] = choice.beats
    elif mode == "drum_carry":
        from sweep import drum_carry_mix

        process = drum_carry_mix
    elif mode == "rhythm_bridge":
        from sweep import rhythm_bridge_mix

        process = rhythm_bridge_mix
        # Measure only the source, before any gain or time processing.
        closing = aa[left + ta[1]:]
        opts_b["sparse"] = np.mean(closing ** 2) < 10 ** (-29 / 10)
    elif mode == "vocal":
        core = slice(lead, lead + tb[-1])
        opts_a["other_voice"] = voice_activity(bb[core], bs[core], choice.beats)
        opts_b["other_voice"] = voice_activity(aa[left:], ba[left:], choice.beats)
        downbeat = entry + tb[-1]
        depth = bass_pickup_depth(
            choice, bs[core], b[downbeat:], backing_b[downbeat:],
            opts_b["other_voice"], opts_a["other_voice"],
        )
        if depth:
            process = vocal_pickup
        elif (choice.tonality is not None and choice.tonality.compared_beats < choice.beats / 2
              and choice.intro_lift_db >= 3 and not choice.vocal_space_db
              and choice.beats >= 16 and np.max(opts_a["other_voice"]) < 0.15
              and np.max(opts_b["other_voice"][-16:]) < 0.15):
            # A quiet instrumental pickup can take over the backing earlier
            # once the closing vocal has a full bar of space.
            from sweep import instrumental_handoff

            process = instrumental_handoff
        else:
            opts_a["space_db"] = opts_b["space_db"] = choice.vocal_space_db
    elif mode == "balanced":
        if choice.tonality is not None and choice.tonality.compared_beats < choice.beats / 2:
            from sweep import instrumental_handoff

            process = instrumental_handoff
    else:
        raise ValueError("Unknown transition strategy")
    if mode in ("vocal", "vocal_sweep"):
        core = slice(lead, lead + tb[-1])
        opts_a["other_voice"] = vocal_mask(bb[core], bs[core], choice.beats,
                                           opts_a.get("other_voice"))
        opts_b["other_voice"] = vocal_mask(aa[left:], ba[left:], choice.beats,
                                           opts_b.get("other_voice"))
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
    # Pin beat zero when the stretcher has pre-roll. Otherwise it spreads
    # the first beat's tempo change into the preceding dry material.
    key_a = 0 if left else 1
    key_b = 0 if lead else 1
    shifted_a, shifted_b = warp_pair(
        (wa, ta[key_a:] + left, out[key_a:] + left),
        (wb, np.r_[tb[key_b:] + lead, tb[-1] + lead + right],
         np.r_[out[key_b:] + lead, length + lead + right]),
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
    # The bass pickup already sweeps its backing. Keep the gentle treatment
    # for exposed soft lines and short pickups that have no room to darken.
    if mode == "vocal" and not depth and not choice.vocal_space_db and choice.beats >= 16:
        from sweep import soften_exit

        soften_exit(xa, lead + out)
    if depth:
        # Extend only the already unwarped portion of B. Keep the output
        # clock and resume frame identical to those of the dry mix.
        beat = round(RATE * 60 / choice.bpm_b)
        # The shortest supported post-roll is one second.
        extended = min(2 * beat, RATE)
        xa = np.pad(xa, ((0, extended - tail), (0, 0)))
        xb = np.concatenate((xb, b[downbeat + tail:downbeat + extended]))
        tail = extended
        release_tail(xa, xb, end, beat, depth)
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
    if choice.strategy == "percussion_intro":
        # A long quiet live intro can bias a whole-half loudness match.
        cue = round(choice.a_start * RATE)
        arrival = round(choice.b_start * RATE) + round(16 * RATE * 60 / choice.bpm_b)
        la = loudness(a[max(0, cue - round(36 * RATE * 60 / choice.bpm_a)):cue])
        if not np.isfinite(la):
            la = loudness(a[cue:round(choice.switch * RATE)])
        lb = loudness(b[arrival:arrival + round(24 * RATE * 60 / choice.bpm_b)])
    else:
        la, lb = loudness(a[-len(backing_a):]), loudness(b[:len(backing_b)])
    match = 10 ** ((la - lb) / 20)
    overlap_start = round(choice.a_start * RATE)
    bridge = resolve_strategy(choice, sweep) in ("outro_bridge", "resonance")
    if bridge:
        handoff = round(choice.switch * RATE)
    else:
        handoff = overlap_start + round(choice.timeline.boundaries_s[-1] * RATE)
    start = max(0, overlap_start - round(pre * RATE))
    # The processed buses already include a short portion of B after the handoff.
    tail = before + len(xa) - handoff
    end_b = min(len(b), after + round(post * RATE) - tail)
    overlap = xa + match * xb
    changes = []
    protected = resolve_strategy(choice, sweep) in ("vocal", "vocal_sweep") and choice.vocal_space_db > 0
    if energy and not bridge and not protected and choice.strategy != "percussion_intro":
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
