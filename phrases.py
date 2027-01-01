"""Native-speed instrumental handoffs when neither half has a reliable beat grid."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from decision import Choice, Priority, chroma, rank_choices
from dynamics import curve
from separation import RATE

# Scan at 50 ms resolution. Confirm harmony only for sparse, isolated events.
FPS = 20
STEP = RATE // FPS
LEAD = 2 * FPS


def levels(x, backing):
    """RMS of the original and estimated foreground, with bounded scratch space."""
    n = len(x) // STEP
    power = np.empty((2, n))
    for i in range(0, n, 200):
        j = min(n, i + 200)
        region = slice(i * STEP, j * STEP)
        block = x[region].reshape(-1, STEP, 2)
        voice = block - backing[region].reshape(block.shape)
        power[:, i:j] = [np.mean(v * v, axis=(1, 2)) for v in (block, voice)]
    return 10 * np.log10(power + 1e-12)


def attacks(db, voice):
    """Find notes with a soft pickup and enough silence in the center for a clean entry."""
    for i in range(LEAD, len(db) - 3 * FPS):
        if db[i] < -36 or db[i - 1] >= -36:
            continue
        if db[i] - np.median(db[i - 8 : i]) < 6:
            continue
        if np.max(db[i - LEAD : i - 2]) > -36 or np.max(voice[i - LEAD : i + 2 * FPS]) > -37:
            continue
        if np.median(db[i : i + 3 * FPS]) > -20 or np.max(db[i : i + 3 * FPS]) < -32:
            continue
        yield i


def releases(db, voice):
    """Look for an established note decaying into a full second without new attacks."""
    for i in range(LEAD, len(db) - FPS):
        if not -39 < db[i] < -29 or np.max(voice[i - LEAD : i + FPS]) > -37:
            continue
        if np.max(db[i - LEAD : i]) < -30 or np.max(db[i : i + FPS]) > db[i] + 2:
            continue
        # Group into quarters of a second so vibrato does not look like a fresh note.
        envelope = np.median(db[i - LEAD : i + FPS].reshape(-1, 5), axis=1)
        if np.max(np.diff(envelope[1:])) > 1.5 or np.ptp(envelope) < 8:
            continue
        yield i


def instrumental_phrases(a, b, left, right, offset, *, first, priority: Priority):
    """Pair a sustained harmonic release with a quiet instrumental pickup."""
    db_b, voice_b = levels(b, right)
    entries = []
    for j in attacks(db_b, voice_b):
        pitch = chroma(b[j * STEP : (j + 10) * STEP])
        if pitch.max() > 0.75:
            entries.append((j, pitch))
    if not entries:
        return []
    db_a, voice_a = levels(a, left)
    choices = {}
    for i in releases(db_a, voice_a):
        before = chroma(a[(i - LEAD) * STEP : (i - LEAD + 10) * STEP])
        dying = chroma(a[(i - 10) * STEP : i * STEP])
        if dying.max() < 0.7 or before @ dying < 0.65:
            continue
        for j, pitch in entries:
            # The fading note and the first exposed note should agree or form a fifth.
            interval = int((pitch.argmax() - dying.argmax()) % 12)
            if interval not in (0, 5, 7):
                continue
            if abs(db_a[i] - db_b[j]) > 8:
                continue
            harmony = float(max(before @ pitch, dying @ pitch))
            clarity = float(min(dying.max(), pitch.max()))
            # Prefer a pickup that starts on a fresh attack over one mid-sustain.
            onset = i - LEAD
            rise = db_a[onset : onset + 3].max() - db_a[max(0, onset - 4) : onset + 1].min()
            score = 50 + 14 * clarity + 10 * harmony - abs(db_a[i] - db_b[j])
            score += float(np.clip(rise, 0, 10)) * 0.5
            # Nearby 50 ms offsets are refinements of one release, not separate phrases.
            if j not in choices:
                choices[j] = []
            candidates = choices[j]
            if candidates and i / FPS - (candidates[-1].switch - offset / RATE) < 1:
                if score <= candidates[-1].score:
                    continue
                candidates.pop()
            candidates.append(Choice(
                first=first, a_start=(offset + (i - LEAD) * STEP) / RATE,
                b_start=(j - LEAD) / FPS, beats=0, bpm_a=None, bpm_b=None,
                score=float(score), tone_gap=0.0, harmony=harmony, vocal_overlap=0.0,
                intro_lift_db=0.0, strategy="resonance", phrase_seconds=LEAD / FPS,
            ))
    selected = [c for group in choices.values() for c in group]
    return rank_choices(selected, priority, offset / RATE, len(a) / RATE)


def resonance_transition(a, b, choice):
    """Trade bass registers while the original decay continues under the next note."""
    start, entry = round(choice.a_start * RATE), round(choice.b_start * RATE)
    lead = round(choice.phrase_seconds * RATE)
    tail = round(0.8 * RATE)
    n = lead + tail
    xa, xb = a[start : start + n], b[entry : entry + n]
    if len(xa) != n or len(xb) != n:
        raise ValueError("Insufficient decay context")
    t = (np.arange(n) - lead) / RATE
    low = sosfiltfilt(butter(2, 155, fs=RATE, btype="lowpass", output="sos"), xa, axis=0)
    xa = xa - low.astype("f") * curve(t, [(-1.05, 0), (0.75, 0.90)])
    xa *= curve(t, [(0, 1), (t[-1], 0)])
    xb = xb * curve(t, [(t[0], 0), (t[0] + 0.15, 1)])
    return xa, xb, start, entry + n
