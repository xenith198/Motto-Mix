"""Local decoding for offline Motto-Mix."""

import warnings
from pathlib import Path

import av
import numpy as np

from separation import RATE


def decode(path: Path) -> np.ndarray:
    chunks = []
    with av.open(str(path)) as source:
        stream = source.streams.audio[0]
        if stream.codec_context.channels != 2:
            raise ValueError("Expected a stereo source")
        converter = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        for packet in source.demux(stream):
            try:
                decoded = packet.decode()
            except av.error.InvalidDataError:
                if (
                    stream.codec_context.name != "flac"
                    or packet.pos is None
                    or packet.pos + packet.size != path.stat().st_size
                    or not chunks
                ):
                    raise
                warnings.warn(f"{path.name}: skipped incomplete final FLAC packet", stacklevel=2)
                continue
            for frame in decoded:
                chunks.extend(f.to_ndarray().T for f in converter.resample(frame))
        chunks.extend(f.to_ndarray().T for f in converter.resample(None))
    return np.ascontiguousarray(np.concatenate(chunks))
