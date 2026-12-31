"""Shared stereo separation interface. Load only the selected local ONNX model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 44100
BLOCK = 4096
DEFAULT_MODEL = Path("local/mss-model.onnx")


@dataclass(frozen=True)
class Stems:
    accompaniment: np.ndarray
    vocal_estimate: np.ndarray


def validate(pcm, sample_rate):
    if (
        sample_rate != RATE
        or pcm.ndim != 2
        or pcm.shape[1] != 2
        or not len(pcm)
        or pcm.dtype.kind != "f"
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("Expected finite nonempty 44100 Hz stereo float PCM")
    return np.asarray(pcm, dtype=np.float32)


def session(model):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])


def load_separator(model=DEFAULT_MODEL):
    from breeze import Breeze
    from clarity import Clarity

    runtime = session(model)
    names = {n.name for n in runtime.get_inputs()}
    if "input_1" in names:
        return Breeze(runtime)
    if "audio" in names:
        return Clarity(runtime)
    raise ValueError("Expected Breeze mss-model or Clarity vi-nnet weights")
