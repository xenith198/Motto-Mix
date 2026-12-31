"""On-device entry. Inputs are private temporary files from Android's document picker."""
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from breeze import separate_blocks
from motto_mix import MIN_TRACK_SECONDS, prepare
from planner import ChangeTrack
from separation import RATE


class InputError(Exception):
    pass


def cache_track(path, first, bridge):
    """Decode once. The audio thread can read published frames as the file grows."""
    from contextlib import ExitStack
    with ExitStack() as stack:
        try:
            source = stack.enter_context(sf.SoundFile(path))
        except (ValueError, OSError, RuntimeError):
            rate = bridge.decodeAudio(path, False, 0)
            if rate <= 0:
                raise InputError("请选择可解码的本地立体声文件")
            source = stack.enter_context(sf.SoundFile(path + ".pcm", samplerate=rate,
                channels=2, format="RAW", subtype="PCM_16", endian="LITTLE"))
        rate = source.samplerate
        if source.channels != 2 or not 8000 <= rate <= 192000:
            raise InputError("请使用双声道歌曲和常规采样率")
        count = len(source)
        if count < MIN_TRACK_SECONDS * rate:
            raise InputError(f"每首歌至少需要 {MIN_TRACK_SECONDS} 秒")
        d = math.gcd(rate, RATE)
        # Resample on an integer-second grid with overlapping source handles.
        # This keeps the two output channels and the analysis timeline in sync.
        handle = max(1, math.ceil(256 / (rate // d))) * (rate // d)
        pending = np.empty((0, 2), "f")
        done = written = 0
        with open(path + ".f32", "wb", buffering=0) as dst:
            while done < count:
                bridge.progress(0, 0)
                want = min(rate * 3 + handle - len(pending) + (handle if written else 0), count - done)
                if want <= 0:
                    break
                block = np.empty((want, 2), "f")
                filled = 0
                while filled < want:
                    step = 512 if count - done - filled <= rate * 5 else 16384
                    try:
                        chunk = source.read(out=block[filled:filled + step])
                    except RuntimeError:
                        if source.format != "FLAC" or count - done - filled > rate * 3:
                            raise
                        break
                    if not len(chunk):
                        break
                    filled += len(chunk)
                done += filled
                frames = np.concatenate((pending, block[:filled]))
                prefix = handle if written else 0
                end = done >= count or filled < want
                # A final partial group must not drop the overlapped samples.
                length = len(frames) - prefix if end else rate * 3
                if length <= 0:
                    break
                if rate == RATE:
                    data = frames[prefix:prefix+length]
                else:
                    out = resample_poly(frames, RATE // d, rate // d, axis=0)
                    begin = prefix * RATE // rate
                    data = out[begin:begin + math.ceil(length * RATE / rate)]
                data.astype("<f4", copy=False).tofile(dst)
                written += len(data)
                if first and written == len(data):
                    bridge.ready(int(round(count * RATE / rate)))
                if end:
                    break
                pending = frames[prefix+length-handle:].copy()
        if written < MIN_TRACK_SECONDS * RATE:
            raise InputError(f"可播放的音频不足 {MIN_TRACK_SECONDS} 秒")
        if first:
            bridge.completeA(int(written))
        return np.memmap(path + ".f32", mode="r", dtype="<f4", shape=(written, 2))


def separate(edge, bridge, part):
    bridge.reset()
    done = 0
    def infer(planes):
        nonlocal done
        if done % 12 == 0:
            bridge.progress(part, min(99, int(100 * done * 4096 / len(edge))))
        done += 1
        return np.frombuffer(bytes(bridge.infer(planes.tobytes())), "<f4").reshape(1, 8, 16, 1024)
    return separate_blocks(edge, infer).accompaniment


def export(path, audio):
    sf.write(path, audio, RATE, format="FLAC", subtype="PCM_24")
    if sf.info(path).frames != len(audio):
        raise IOError("Incomplete FLAC")


def mix(directory, bridge, breeze=False):
    root = Path(directory)
    bridge.progress(0, 0)
    try:
        first = cache_track(str(root / "a"), True, bridge)
        second = cache_track(str(root / "b"), False, bridge)
    except InputError as error:
        return json.dumps(dict(error=str(error)))

    def neural(edge, part):
        return separate(edge, bridge, part)

    route = prepare(
        first, second, root / "join.f32", on_cue=bridge.cue, progress=bridge.progress,
        separate=neural if breeze else None,
    )
    if isinstance(route, ChangeTrack):
        return json.dumps(dict(error=route.message))
    bridge.progress(6, 0)
    export(str(root / "preview.flac"), route.preview)
    plan = route.choice
    return json.dumps(dict(
        cue=route.cue, start=route.start, handoffFrame=route.handoff,
        joinFrames=route.join_frames, resume=route.resume, bFrames=len(second),
        seconds=route.join_frames / RATE, handoff=(route.handoff - route.start) / RATE,
        mode=plan.strategy, bpmA=plan.bpm_a, bpmB=plan.bpm_b, beats=plan.beats,
    ))
