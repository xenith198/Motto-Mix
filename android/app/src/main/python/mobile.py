"""On-device entry. Inputs are private temporary files from Android's document picker."""
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from breeze import separate_blocks
from mix_report import explain
from motto_mix import MIN_TRACK_SECONDS, prepare
from planner import ChangeTrack
from separation import RATE
from spatial_dsp import backing
from stem_cache import cached_backing, fingerprint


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
            if rate == -2:
                raise InputError("文件的音轨不是双声道")
            if rate <= 0:
                raise InputError("请选择可解码的本地立体声文件")
            source = stack.enter_context(sf.SoundFile(path + ".pcm", samplerate=rate,
                channels=2, format="RAW", subtype="PCM_16", endian="LITTLE"))
        rate = source.samplerate
        if source.channels != 2 or not 8000 <= rate <= 192000:
            raise InputError(f"当前为 {source.channels} 声道，采样率 {rate} Hz。需要双声道，采样率在 8000 到 192000 Hz 之间")
        count = len(source)
        if count < MIN_TRACK_SECONDS * rate:
            raise InputError(f"时长 {count/rate:.1f} 秒，每首至少需要 {MIN_TRACK_SECONDS} 秒")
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


def mix(directory, bridge, breeze=False, priority="end"):
    root = Path(directory)
    bridge.progress(0, 0)
    engine = "breeze-b21bff58-v1" if breeze else "spatial-v1"
    # These files belong only to the current playback timeline. Never restore a
    # prior cue, preview, rejection, decoded track or analysis across jobs.
    for name in ("a.f32", "b.f32", "join.f32", "preview.flac"):
        (root / name).unlink(missing_ok=True)
    role = "前曲"
    try:
        first = cache_track(str(root / "a"), True, bridge)
        role = "后曲"
        second = cache_track(str(root / "b"), False, bridge)
    except InputError as error:
        message = f"{role}读取失败，{error}"
        return json.dumps(dict(error=message, report=message +
            "\n\n文件未通过输入检查，尚未判断两首歌是否适配。请使用完整、未加密、至少 45 秒的双声道音频。"))
    if len(first) == len(second) and fingerprint(first, "pcm") == fingerprint(second, "pcm"):
        return json.dumps(dict(error="两首歌相同，请换一首", report="两份文件的内容相同。请重新选择另一首歌曲。"))

    bridge.progress(0, 0)
    hits = []

    def process(edge, part):
        def compute():
            bridge.progress(part, 0)
            if breeze:
                return separate(edge, bridge, part)
            return backing(edge, lambda value: bridge.progress(part, value))

        data, hit = cached_backing(root.parent / "mix-stems", edge, engine, compute, defer_miss=True)
        if hit:
            hits.append(part)
            bridge.progress(part, -1)
            return data

        def load_stem():
            audio = data()
            bridge.progress(part, 100)
            return audio

        return load_stem

    diagnostics = {}
    route = prepare(
        first, second, root / "join.f32", on_cue=bridge.cue, progress=bridge.progress,
        separate=process, priority=str(priority), stereo_voice=not breeze, diagnostics=diagnostics,
    )
    rejected = isinstance(route, ChangeTrack)
    summary, report = explain(diagnostics, route if rejected else route.choice,
                              len(first) / RATE, len(second) / RATE, breeze=breeze)
    if rejected:
        info = dict(error=summary if "请换" in summary else summary + "，请换一首歌", reason=route.reason)
    else:
        bridge.progress(6, 0)
        export(str(root / "preview.flac"), route.preview)
        plan = route.choice
        info = dict(
            cue=route.cue, start=route.start, handoffFrame=route.handoff,
            joinFrames=route.join_frames, resume=route.resume, bFrames=len(second),
            seconds=route.join_frames / RATE, handoff=(route.handoff - route.start) / RATE,
            priority=str(priority), phraseSeconds=plan.phrase_seconds,
            mode=plan.strategy, bpmA=plan.bpm_a, bpmB=plan.bpm_b, beats=plan.beats,
        )
    info["report"] = report
    return json.dumps(dict(info, cacheHits=hits))
