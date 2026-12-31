"""Cirro Breeze inference. Summed non-vocal spectra yield an aligned stereo backing."""

import numpy as np

from separation import BLOCK, Stems, session, validate

SIZE = 2048
HOP = 512
BINS = SIZE // 2
FRAMES = BLOCK // HOP
WIN = np.hanning(SIZE + 1)[:-1].astype("f")


class Breeze:
    name = "breeze"

    def __init__(self, model):
        self._session = model if hasattr(model, "get_inputs") else session(model)
        ins = {v.name: v for v in self._session.get_inputs()}
        outs = {v.name: v for v in self._session.get_outputs()}
        self._names = ["Identity"] + [f"Identity_{i}" for i in range(1, 29)]
        keys = [f"input_{i}" for i in range(2, 30)]
        if (
            set(ins) != {"input_1", *keys}
            or set(outs) != set(self._names)
            or ins["input_1"].shape != [1, FRAMES, 4, BINS]
            or outs["Identity"].shape != [1, FRAMES, 16, BINS]
            or any(v.type != "tensor(float)" for v in (*ins.values(), *outs.values()))
        ):
            raise ValueError("Expected the float32 Breeze mss-model")
        self._states = {}
        for key, out in zip(keys, self._names[1:], strict=True):
            shape = ins[key].shape
            if shape != outs[out].shape or any(not isinstance(d, int) or d < 1 for d in shape):
                raise ValueError(f"Incompatible Breeze state {key}")
            self._states[key] = shape

    def separate(self, pcm, sample_rate) -> Stems:
        x = validate(pcm, sample_rate)
        states = {k: np.zeros(dims, "f") for k, dims in self._states.items()}
        def infer(planes):
            nonlocal states
            result, *updated = self._session.run(self._names, {"input_1": planes, **states})
            states = dict(zip(self._states, updated, strict=True))
            return result

        return separate_blocks(x, infer)


def separate_blocks(x, infer):
    """Shared STFT for desktop ONNX Runtime and Android's stateful tensor bridge."""
    # Index complete PCM directly: 1024 samples of history, 512 of lookahead.
    # One extra group supplies the overlapping frames that close the last block.
    groups = (len(x) + BLOCK - 1) // BLOCK + 1
    length = groups * BLOCK + BINS + HOP
    padded = np.zeros((length, 2), "f")
    padded[BINS : BINS + len(x)] = x
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE, axis=0)[::HOP]
    audio = np.zeros_like(padded)
    weights = np.zeros(length, "f")
    planes = np.empty((1, FRAMES, 4, BINS), "f")
    spectrum = np.zeros((FRAMES, 2, BINS + 1), np.complex64)
    squared = WIN * WIN
    for group in range(groups):
        start = group * FRAMES
        coeff = np.fft.rfft(frames[start : start + FRAMES] * WIN, axis=-1)[..., :BINS]
        planes[0, :, ::2] = coeff.real
        planes[0, :, 1::2] = coeff.imag
        result = infer(planes)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite Breeze output")
        # Four planes per stem: left real/imaginary, right real/imaginary.
        # Stem 0 is excluded. Preserve the original mixture as backing + residual.
        mix = result[0].reshape(FRAMES, 4, 4, BINS)[:, 1:].sum(axis=1)
        spectrum[..., :BINS].real = mix[:, ::2]
        spectrum[..., :BINS].imag = mix[:, 1::2]
        wave = np.fft.irfft(spectrum, axis=-1) * WIN
        for i, frame in enumerate(wave):
            k = (start + i) * HOP
            audio[k : k + SIZE] += frame.T
            weights[k : k + SIZE] += squared
    valid = slice(BINS, BINS + len(x))
    backing = audio[valid] / weights[valid, None]
    if not np.isfinite(backing).all():
        raise ValueError("Non-finite Breeze reconstruction")
    return Stems(backing, x - backing)
