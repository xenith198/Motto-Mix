"""Clarity two-stem inference on local, full-resolution stereo PCM."""

import numpy as np

from separation import BLOCK, RATE, Stems, session, validate

__all__ = ["BLOCK", "RATE", "Clarity", "Stems"]

DELAY_BLOCKS = 4


class Clarity:
    """One session, independent state for each complete track or contiguous excerpt."""

    name = "clarity"

    def __init__(self, model):
        self._bind(model if hasattr(model, "get_inputs") else session(model))

    def _bind(self, session):
        inputs = {x.name: x for x in session.get_inputs()}
        outputs = {x.name: x for x in session.get_outputs()}
        shape = [1, 2, BLOCK]
        if (
            "audio" not in inputs
            or "target_1" not in outputs
            or inputs["audio"].shape != shape
            or outputs["target_1"].shape != shape
            or len(inputs) != 49
            or len(outputs) != 49
            or any(x.type != "tensor(float)" for x in (*inputs.values(), *outputs.values()))
        ):
            raise ValueError("Expected the float32 Clarity vi-nnet model")
        self._states = {k: v.shape for k, v in inputs.items() if k != "audio"}
        self._names = ["target_1"]
        for name, dims in self._states.items():
            target = name.replace("_in_state", "_out_state")
            if target not in outputs or outputs[target].shape != dims:
                raise ValueError(f"Incompatible recurrent state {name}")
            self._names.append(target)
        self._session = session

    def separate(self, pcm: np.ndarray, sample_rate: int) -> Stems:
        """Keep timeline and stereo layout. Input is normalized float PCM [frames, 2]."""
        x = validate(pcm, sample_rate)
        nblocks = (len(x) + BLOCK - 1) // BLOCK
        padded = np.zeros(((nblocks + DELAY_BLOCKS) * BLOCK, 2), dtype=np.float32)
        padded[: len(x)] = x
        backing = np.empty_like(x)
        states = {name: np.zeros(dims, np.float32) for name, dims in self._states.items()}
        for i, block in enumerate(padded.reshape(-1, BLOCK, 2)):
            audio = np.ascontiguousarray(block.T[None])
            # Request state outputs by name; their native order differs from inputs.
            target, *updated = self._session.run(self._names, {"audio": audio, **states})
            states = dict(zip(self._states, updated, strict=True))
            if not np.isfinite(target).all():
                raise ValueError("Non-finite Clarity output")
            if i >= DELAY_BLOCKS:
                start = (i - DELAY_BLOCKS) * BLOCK
                count = min(BLOCK, len(x) - start)
                backing[start : start + count] = target[0, :, :count].T
        return Stems(backing, x - backing)
