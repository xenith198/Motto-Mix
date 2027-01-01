"""Offline, optional spectral handoff. Does not synthesize percussion."""

import numpy as np
from scipy import fft

from separation import RATE


def filter_move(x, t, incoming, *, vocal_sweep=False, narrow=False, dark_intro=False, gentle=False):
    """Apply a moving, smooth frequency response using overlapping Hann windows."""
    size, hop = 2048, 512
    window = np.hanning(size + 1)[:-1].astype("f")
    padded = np.pad(x, ((size, size), (0, 0)))
    out = np.zeros_like(padded)
    freq = fft.rfftfreq(size, 1 / RATE)
    if gentle:
        # Preserve the body of a vocal. Above 2 kHz, retain at least 60%
        # of the direct signal even as the cutoff moves through the phrase.
        upper = np.clip((freq - 1250) / 750, 0, 1)
        upper = upper * upper * (3 - 2 * upper)
    for start in range(0, len(padded) - size + 1, hop):
        center = np.clip(start - size // 2, 0, len(t) - 1)
        u = t[center]
        if incoming:
            # Reveal highs first. Keep space in the bass for the outgoing track.
            cut = np.interp(
                u,
                [0, 0.32, 0.52, 0.68, 0.80, 0.90, 0.985, 1],
                [10000, 7000, 3700, 2300, 960, 220, 45, 0],
            )
            if dark_intro:
                # Let the available guitar/piano harmonics through before the bass opens.
                cut *= np.interp(u, [0, 0.32, 0.65, 0.82, 0.96], [1, 0.47, 0.39, 0.51, 1])
            gain = 1 / (1 + (cut / np.maximum(freq, 1)) ** 4)
            if narrow:
                # Keep the upper treble out of the pickup until its attacks are audible.
                top = np.interp(
                    u, [0, 0.48, 0.62, 0.76, 0.9, 1], [8500, 7000, 6500, 9000, 15000, 22050]
                )
                wet = np.interp(u, [0.85, 1], [1, 0])
                gain *= 1 - wet + wet / np.sqrt(1 + (freq / top) ** 6)
        elif gentle:
            cut = np.interp(u, [0.25, 0.45, 0.62, 0.78, 0.94], [11000, 4900, 2750, 1450, 900])
            wet = np.interp(u, [0.25, 0.50, 0.75, 0.94], [0, 0.22, 0.36, 0.40])
            gain = 1 - wet * upper * (1 - 1 / np.sqrt(1 + (freq / cut) ** 6))
        else:
            cut = np.interp(
                u,
                [0, 0.22, 0.36, 0.49, 0.61, 0.72, 0.81, 0.91, 0.99, 1],
                [22050, 18000, 10000, 7200, 5200, 3000, 1750, 900, 390, 260],
            )
            if vocal_sweep:
                cut *= np.interp(u, [0.45, 0.65, 0.8, 1], [1, 0.8, 0.65, 0.85])
            if narrow:
                # Earlier upper roll-off. Do not stack two low-pass responses.
                cap = np.interp(
                    u,
                    [0, 0.20, 0.30, 0.43, 0.53, 0.62, 0.8],
                    [22050, 16000, 9200, 6400, 4800, 3700, 2000],
                )
                cut = min(cut, cap)
            gain = 1 / np.sqrt(1 + (freq / cut) ** 6)
            dry = np.interp(u, [0, 0.16, 0.29] if narrow else [0, 0.25, 0.45], [1, 1, 0])
            gain = dry + (1 - dry) * gain
        region = slice(start, start + size)
        spec = fft.rfft(padded[region] * window[:, None], axis=0)
        filtered = fft.irfft(spec * gain.astype("f")[:, None], axis=0)
        # Four overlapping squared Hann windows sum to 1.5.
        out[region] += filtered * (window[:, None] / 1.5)
    return out[size:-size]


def soften_exit(outgoing, boundaries):
    """Roll off the upper band of the outgoing bus on the shared beat clock.

    Apply after stretching. The first 3/8 of the mix and the dry master after
    the handoff stay untouched. Shorter phrases use a shallower shelf.
    """
    size, hop = 2048, 512
    beats = len(boundaries) - 1
    end = int(boundaries[-1])
    if beats < 16:
        return
    first = int(boundaries[3 * beats // 8])
    # Keep the window grid anchored to the start of the stretched bus.
    start = max(0, (first - size) // hop * hop)
    region = outgoing[start:end]
    win = np.hanning(size + 1)[:-1].astype("f")[:, None]
    padded = np.pad(region, ((size, size), (0, 0)))
    delta = np.zeros_like(padded)
    freq = fft.rfftfreq(size, 1 / RATE)
    upper = np.clip((freq - 1350) / 1300, 0, 1)
    safe_freq = np.maximum(freq, 1)
    centers = np.arange(0, len(padded) - size, hop) - size // 2 + start
    phase = np.interp(centers, boundaries, np.arange(beats + 1))
    remaining = (beats - phase) * (32 / beats)
    knots = [0, 3, 6, 10, 14, 20]
    cuts = np.interp(remaining, knots, [1700, 2150, 2900, 4250, 6900, 12800])
    depths = np.interp(remaining, knots, [20, 17, 13, 10, 6, 0]) * min(1, beats / 32)
    for k, (cut, depth) in enumerate(zip(cuts, depths)):
        if not depth:
            continue
        shelf = 1 / (1 + (cut / safe_freq) ** 4)
        change = np.expm1(-depth * shelf * upper * np.log(10) / 20).astype("f")
        span = slice(k * hop, k * hop + size)
        bins = fft.rfft(padded[span] * win, axis=0)
        delta[span] += fft.irfft(bins * change[:, None], axis=0) * win / 1.5
    region[first - start:] += delta[size + first - start:-size]


def sweep_mix(
    x, backing, t, incoming, lift_db, *, vocal_sweep=False, narrow=False,
    space_db=0.0, dark_intro=False, other_voice=None,
):
    """Handoff based on the timing of the two full tracks, with vocal protection."""
    vocal = x - backing
    if other_voice is not None:
        from dynamics import duck_backing

        backing = duck_backing(backing, t, other_voice)
    if incoming:
        level = np.interp(
            t, [-0.01, 0, 0.28, 0.52, 0.68, 0.86, 0.97, 1], [0, 0, 0.26, 0.6, 0.86, 1.0, 1, 1]
        )
        # Limit compensation when a filtered intro already has clear transients.
        boost = 0 if vocal_sweep else min(3.0, lift_db)
        level *= 10 ** (np.interp(t, [0, 0.50, 0.70, 0.9], [0, boost, boost, 0]) / 20)
        if space_db:
            level *= 10 ** (np.interp(t, [0, 0.70, 0.89, 0.98], [-space_db, -space_db, -space_db/2, 0]) / 20)
        lead = np.interp(t, [0, 0.5, 0.78, 0.90, 0.97], [0, 0.05, 0.24, 0.85, 1])
    else:
        level = np.interp(t, [0, 0.38, 0.62, 0.77, 0.88, 0.95, 1], [1, 1, 1, 1.04, 1.02, 0.72, 0])
        lead = np.interp(t, [0, 0.56, 0.72, 0.85, 0.94, 1], [1, 1, 1.04, 1.04, 0.58, 0])
        if space_db:
            # Soften the last words with the moving filter before reducing vocal gain.
            lead = np.interp(t, [0, 0.94, 1], [1, 1, 0])
    signal = backing * level.astype("f")[:, None] + vocal * lead.astype("f")[:, None]
    return filter_move(
        signal, t, incoming, vocal_sweep=vocal_sweep, narrow=narrow, dark_intro=dark_intro
    )


def rhythm_bridge_mix(x, backing, t, incoming, lift_db, *, sparse=False):
    """Carry attacks from B under A's release, delaying sustained pitched material."""
    from scipy.signal import butter, sosfiltfilt

    from dynamics import curve

    if incoming:
        # A shared stereo envelope preserves the position of each transient.
        # A short peak above the preceding bed opens a high-passed percussion bus.
        high = sosfiltfilt(butter(3, 2200, btype="highpass", fs=RATE, output="sos"),
                           backing, axis=0).astype("f")
        hop = RATE // 100
        power = np.mean(high ** 2, axis=1)
        bins = np.arange(0, len(high), hop)
        energy = np.add.reduceat(power, bins) / np.diff(np.r_[bins, len(high)])
        history = np.pad(energy, (8, 0), mode="edge")
        bed = np.lib.stride_tricks.sliding_window_view(history, 8)[:-1].mean(1)
        attacks = np.clip((energy - bed) / (energy + 1e-8), 0, 1)
        gate = np.interp(np.arange(len(x)), bins + hop / 2, attacks).astype("f")[:, None]
        pickup = high * gate * min(1.6, 10 ** (lift_db / 20))
        pickup *= curve(t, [(0, 0), (0.35, 0.85), (0.75, 1)])
        # Restore the source before its first downbeat, with no pickup gain left.
        # A naturally quiet tail has already left space for an earlier reveal.
        if sparse:
            body = curve(t, [(0.18, 0), (0.50, 0.38), (0.82, 0.86), (0.96, 1)])
        else:
            body = curve(t, [(0.74, 0), (0.87, 0.25), (0.96, 0.90), (0.985, 1)])
        return pickup * (1 - body) + x * body

    # The final two beats have already been checked for a rest in the vocal.
    # Hand the treble to the incoming hits first, holding the low pulse longer.
    bass = sosfiltfilt(butter(2, 160, fs=RATE, output="sos"), backing, axis=0).astype("f")
    body = filter_move(backing - bass, t, False)
    body *= curve(t, [(0.50, 1), (0.72, 0.70), (0.85, 0.15), (0.90, 0)])
    bass *= curve(t, [(0.72, 1), (0.85, 0.68), (0.94, 0)])
    return body + bass + (x - backing) * curve(t, [(0.78, 1), (0.88, 0)])


def instrumental_handoff(x, backing, t, incoming, lift_db, *, other_voice=None):
    """Exchange treble, pitched body and bass at separate points in the phrase."""
    from scipy.signal import butter, sosfiltfilt

    from dynamics import curve, duck_backing, pickup_voice

    def lowpass(hz):
        sos = butter(3, hz, fs=RATE, output="sos")
        return sosfiltfilt(sos, backing, axis=0).astype("f")

    voice = x - backing
    if other_voice is not None:
        backing = duck_backing(backing, t, other_voice)
    bass = lowpass(155)
    below = lowpass(3200)
    body, treble = below - bass, backing - below
    if incoming:
        # Reveal attacks before the new accompaniment. Avoid boosting the
        # pitched bands while the other instrument is still exposed.
        treble *= curve(t, [(0, 0), (0.28, 0.45), (0.65, 1)])
        body *= curve(t, [(0, 0), (0.38, 0.08), (0.58, 0.42), (0.78, 1)])
        bass *= curve(t, [(0.55, 0), (0.80, 0.24), (0.96, 1)])
        lift = min(1.6, 10 ** (lift_db / 20))
        gain = curve(t, [(0.40, 1), (0.78, lift), (0.97, 1)])
        return (treble + body + bass) * gain + voice * pickup_voice(t)
    treble *= curve(t, [(0.18, 1), (0.55, 0.32), (0.85, 0)])
    body *= curve(t, [(0.32, 1), (0.58, 0.65), (0.76, 0.12), (0.95, 0)])
    bass *= curve(t, [(0.60, 1), (0.80, 0.85), (0.965, 0)])
    return treble + body + bass + voice * curve(t, [(0.80, 1), (0.98, 0)])


def percussion(x):
    """Keep transient energy shared by neighboring bins, suppress sustained notes.

    Apply a single soft mask to both channels. Limit scratch space by processing
    overlapping blocks with enough context for the temporal median.
    """
    from scipy.ndimage import median_filter

    size, hop, context = 2048, 512, 8
    window = np.hanning(size + 1)[:-1].astype("f")
    padded = np.pad(x, ((size, size), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
    out = np.zeros_like(padded)
    for start in range(0, len(frames), 96):
        stop = min(len(frames), start + 96)
        lo = max(0, start - context)
        spec = fft.rfft(frames[lo:stop + context] * window, axis=-1)
        mag = np.abs(spec).mean(axis=1)
        region = slice(start - lo, stop - lo)
        steady = median_filter(mag, size=(2 * context + 1, 1))[region]
        burst = median_filter(mag[region], size=(1, 9))
        mask = burst**2 / (burst**2 + (1.5 * steady)**2 + 1e-10)
        filtered = fft.irfft(spec[region] * mask[:, None], axis=-1)
        for i, frame in enumerate(filtered, start):
            out[i*hop:i*hop+size] += (frame * (window / 1.5)).T
    return out[size:-size]


def drum_carry_mix(x, backing, t, incoming, lift_db):
    """Trade melodies during bar one, keeping only A's percussion in bar two."""
    from dynamics import curve

    if incoming:
        lift = min(1.65, 10 ** (lift_db / 20))
        gain = curve(t, [(-.05, 0), (0, .40), (.05, .58), (.23, 1.15),
                         (.47, lift), (.70, lift), (.98, 1)])
        return x * gain
    kit = percussion(backing)
    pitched = x - kit
    body = curve(t, [(-.08, 1), (.05, .94), (.19, .72), (.36, .30), (.50, 0)])
    pulse = curve(t, [(.1, 1), (.4, .95), (.70, .86), (.90, .72), (.99, 0)])
    return pitched * body + kit * pulse


def percussion_bed(backing, beat):
    """Introduce B's attacks under A's voice, then open the backing in the bass break."""
    from scipy.signal import butter, sosfiltfilt
    from dynamics import curve

    def lowpass(x, hz):
        return sosfiltfilt(butter(3, hz, fs=RATE, output="sos"), x, axis=0).astype("f")

    kit = percussion(backing)
    low = lowpass(kit, 135)
    high = kit - lowpass(kit, 2400)
    air = backing - kit
    air -= lowpass(air, 3900)
    stage = low * curve(beat, [(0, 0), (3.7, .14), (6.9, .51), (10, .64), (13, .57), (15, .35)])
    stage += (kit-low-high) * curve(beat, [(0, 0), (4, .16), (8, .33), (13, .43), (15, .54)])
    stage += high * curve(beat, [(0, 0), (3.85, .34), (8, .73), (13, .91)])
    stage += air * curve(beat, [(0, 0), (4, .1), (12, .27), (15, .38)])
    space = curve(beat, [(13, 0), (13.6, .36), (15.25, .66), (15.9, 1)])
    return stage + space * (backing - stage)


def quiet_intro_mix(x, backing, t, incoming, lift_db, *, beats):
    """Give the last two bars to B's quiet figure over A's percussion."""
    from dynamics import curve

    # Time relative to B's first full downbeat. Keep the one-beat pickup
    # at original gain and clear A's bass before B's pickup attack.
    beat = (t - 1) * beats
    if incoming:
        # Bring in only attacks early. Do not amplify the pitched intro
        # until the outgoing melody has left the mix.
        kit = percussion(backing)
        reveal = curve(beat, [(-8, 0), (-7.5, 1)])
        lift = 10 ** (min(lift_db, 10) / 20)
        hits = curve(beat, [(-beats, 0), (-10, 1), (-8, lift)])
        body = curve(beat, [(-8, lift), (-3, lift), (-1.4, 1)])
        return kit * hits * (1-reveal) + x * body * reveal

    kit = percussion(backing)
    pitch = x - kit
    body = curve(beat, [(-beats, 1), (-11, .96), (-9, .69), (-8, 0)])
    pulse = curve(beat, [(-beats, 1), (-10, 1), (-8, 1.4), (-4, 1.35), (-2, 1), (-1, 0)])
    return pitch * body + kit * pulse
