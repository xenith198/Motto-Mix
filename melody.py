"""Short-time pitch and line boundaries on the estimated foreground."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal import butter, resample_poly, sosfilt

from separation import RATE

STEPS = 8  # measurements per beat


def residual_levels(x, backing, times):
    """Measure stereo residual power on the same subdivisions as the pitch contour."""
    levels = np.empty((len(times) - 1, STEPS), dtype="f")
    for i, (start, stop) in enumerate(zip(times, times[1:])):
        samples = x[start:stop] - backing[start:stop]
        cuts = np.arange(STEPS + 1) * len(samples) // STEPS
        power = np.add.reduceat(np.square(samples).ravel(), 2 * cuts[:-1])
        levels[i] = 10 * np.log10(1e-10 + power / (2 * np.diff(cuts)))
    return levels


def contour(x, backing, times):
    """Estimate fundamental frequency via normalized autocorrelation.

    Report fractional MIDI pitch and periodicity. A periodic residual by
    itself is not a voice: line analysis also requires the vocal detector.
    """
    rate = RATE // 9
    residual = np.empty(len(x), dtype="f")
    for start in range(0, len(x), RATE):
        chunk = slice(start, start + RATE)
        residual[chunk] = (x[chunk] - backing[chunk]).mean(axis=1)
    wave = resample_poly(residual, 1, 9)
    del residual
    width = 256
    padded = np.pad(wave, width // 2)
    centers = times[:-1, None] + np.diff(times)[:, None] * ((np.arange(STEPS) + .5) / STEPS)
    points = np.rint(centers.ravel() / 9).astype(int)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)
    result = np.zeros((len(points), 2), dtype='f')
    lags = np.arange(5, 62)
    for start in range(0, len(points), 512):
        chunk = frames[points[start:start+512]]
        chunk -= chunk.mean(axis=1, keepdims=True)
        power = np.cumsum(chunk**2, axis=1)
        ac = irfft(abs(rfft(chunk, 512))**2, axis=1)[:, lags]
        denom = power[:, -1:] - power[:, lags-1] + power[:, -1-lags]
        corr = 2 * ac / np.maximum(denom, 1e-8)
        mid = corr[:, 1:-1]
        peaks = (mid > corr[:, :-2]) & (mid >= corr[:, 2:])
        scores = np.where(peaks, mid, 0.)
        # Prefer the shortest nearly equal period to avoid octave drops.
        index = 1 + np.argmax(scores >= .94 * scores.max(axis=1, keepdims=True), axis=1)
        rows = np.arange(len(chunk))
        prev, value, after = (corr[rows, index + k] for k in (-1, 0, 1))
        offset = .5 * (after - prev) / np.maximum(2 * value - prev - after, 1e-8)
        pitch = 69 + 12 * np.log2(rate / ((lags[index] + offset.clip(-.5, .5)) * 440))
        voiced = (scores.max(axis=1) >= .70) & (power[:, -1] > width * 1e-4)
        target = result[start:start+len(chunk)]
        target[voiced, 0] = pitch[voiced]
        target[voiced, 1] = value[voiced].clip(0, 1)
    return result.reshape(-1, STEPS, 2)


def backing_correlation(x, backing, times):
    """Cosine similarity of the separated residual and backing in the vocal band.

    Keep both channels and stream the filter state across beats. Shared energy
    alone cannot distinguish leaked backing from a voice left in both stems.
    """
    band = butter(2, (180, 4500), btype="bandpass", fs=RATE, output="sos")
    state = np.zeros((len(band), 2, 4))
    result = np.zeros(len(times) - 1, dtype="f")
    for i, (start, end) in enumerate(zip(times, times[1:])):
        bed = backing[start:end]
        block = np.column_stack((x[start:end] - bed, bed))
        filtered, state = sosfilt(band, block, axis=0, zi=state)
        u, v = filtered[:, :2], filtered[:, 2:]
        power = np.sum(u * u) * np.sum(v * v)
        if power > 1e-12:
            result[i] = np.sum(u * v) / np.sqrt(power)
    return result


def pickup_status(edge, start):
    """Classify a two-beat warning at the *start* of the incoming overlap."""
    lo = max(0, start - 2)
    if not start or np.max(edge.vocal[lo:start]) <= -26:
        return "clear"
    if edge.melody is None or start + 2 > len(edge.vocal):
        return "pickup"

    # Look at the raw contour before the level mask in singing(). Even a
    # quiet sustained note, or a change of note mid-phrase, may cross the cut.
    notes = edge.melody[start-1:start+1, :, 1] >= .72
    if notes[0, -4:].sum() >= 3 and notes[1, :4].sum() >= 3:
        return "pickup"
    v = edge.vocal[start-1:start+2]
    rel = v - edge.loud[start-1:start+2]
    if v[0] <= -34 and v[1] <= -30 and not notes[0, -4:].any():
        return "finished"

    # No quiet beat: require a weak foreground on both sides and no strong
    # return on the next beat. Do not clear an unpitched but loud syllable.
    if not np.all((v <= -33) | ((v <= -22) & (rel <= -14))):
        return "pickup"
    if edge.backing_corr is not None:
        if np.min(edge.backing_corr[start-1:start+1]) >= .36:
            return "residual"
    elif (v[0] <= -24 and rel[0] <= -15 and np.max(v[1:]) <= -32
          and not notes[0, -4:].any() and not notes[1, :4].any()):
        return "faint"
    return "pickup"


def singing(edge):
    """Keep confident pitch samples only inside active foreground beats."""
    if edge.melody is None:
        return None
    pitch, confidence = edge.melody.transpose(2, 0, 1)
    mask = (edge.vocal > -30) & (edge.vocal > edge.loud - 14)
    return np.where(mask[:, None] & (confidence >= .72), pitch, 0.).ravel()


def held_note(track, beat):
    """Require matching pitch immediately on both sides of a proposed cut."""
    if track is None:
        return False
    k = beat * STEPS
    if k < 4 or k + 4 > len(track):
        return False
    x = track[k-4:k+4]
    return bool(np.all(x > 0) and np.ptp(x) < 1.2)


def line(track, start, stop, *, last):
    """Isolate the first or last phrase, breaking on a half-beat rest.

    Return the boundary position in beats, local register and movement
    in semitones at the phrase edge. Ignore isolated detector hits.
    """
    if track is None:
        return None
    lo = max(0, start) * STEPS
    indexes = np.flatnonzero(track[lo:stop * STEPS]) + lo
    if len(indexes) < 5:
        return None
    parts = np.split(indexes, np.flatnonzero(np.diff(indexes) > STEPS // 2) + 1)
    for idx in (reversed(parts) if last else parts):
        if len(idx) < 5:
            continue
        active = idx[-2*STEPS:] if last else idx[:2*STEPS]
        notes = track[active].astype(float)
        # Fold isolated octave errors around the local register.
        deviation = notes - np.median(notes)
        notes -= np.where(abs(deviation) >= 10, 12 * np.round(deviation / 12), 0)
        n = max(2, len(active) // 3)
        rise = np.median(notes[-n:]) - np.median(notes[:n])
        pitch = np.median(notes[-n:] if last else notes[:n])
        boundary = (active[-1] + 1 if last else active[0]) / STEPS
        return float(boundary), float(pitch), float(rise)
    return None


def line_gaps(left, right, end, drop):
    """Compare two exposed lines on the shared beat clock. Abstain on missing leads."""
    if left is None or right is None:
        return None
    gap = end - left[0] + right[0] - drop
    leap = abs(left[1] - right[1])
    interval = min(leap % 12, 12 - leap % 12)
    motion = abs(np.clip(left[2], -5, 5) - np.clip(right[2], -5, 5))
    return np.array([gap, leap, interval, motion])


def line_cost(gaps):
    if gaps is None:
        return 0.
    gap, leap, interval, motion = gaps
    if gap < -.5:
        return None
    # After a long instrumental passage the two notes are no longer adjacent.
    close = np.clip(1 - max(0, gap) / 4, 0, 1)
    return float(close * (min(3, max(0, leap - 5) / 3)
                          + max(0, interval - 3) * .5 + max(0, motion - 3) * .4))
