import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from breeze import BINS, FRAMES, HOP, SIZE, WIN, Breeze
from separation import BLOCK, DEFAULT_MODEL, RATE, load_separator


class SpectrumSession:
    def __init__(self):
        self.iteration = 0

    def get_inputs(self):
        return [
            SimpleNamespace(
                name=f"input_{i}",
                type="tensor(float)",
                shape=[1, FRAMES, 4, BINS] if i == 1 else [1],
            )
            for i in range(1, 30)
        ]

    def get_outputs(self):
        return [
            SimpleNamespace(
                name=f"Identity_{i}" if i else "Identity",
                type="tensor(float)",
                shape=[1, FRAMES, 16, BINS] if not i else [1],
            )
            for i in range(29)
        ][::-1]

    def run(self, names, feeds):
        x = feeds["input_1"]
        out = {"Identity": np.concatenate([x * 9, x * 0.25, x * 0.5, x * 0.25], axis=2)}
        for k in range(1, 29):
            if feeds[f"input_{k + 1}"][0] != self.iteration * k:
                raise AssertionError("misordered state")
            out[f"Identity_{k}"] = np.array([(self.iteration + 1) * k], dtype="f")
        self.iteration += 1
        return [out[n] for n in names]


class BreezeTests(unittest.TestCase):
    def test_stereo_boundaries_and_tail(self):
        for n in [1, BLOCK, 3 * BLOCK + 311]:
            x = np.random.default_rng(n).uniform(-0.5, 0.5, (n, 2)).astype("f")
            fake = SpectrumSession()
            s = Breeze(fake).separate(x, RATE)
            self.assertEqual(fake.iteration, (n + BLOCK - 1) // BLOCK + 1)
            # This frontend intentionally omits the Nyquist bin. Compute its
            # contribution independently across all windows, including the last group.
            padded = np.pad(x, ((BINS, SIZE), (0, 0)))
            weight = np.zeros(len(padded))
            dropped = np.zeros_like(padded)
            alternating = WIN * (-1.0) ** np.arange(SIZE)
            for k in range(0, BINS + n, HOP):
                region = slice(k, k + SIZE)
                dropped[region] += alternating[:, None] * (alternating @ padded[region]) / SIZE
                weight[region] += WIN**2
            sl = slice(BINS, BINS + n)
            np.testing.assert_allclose(
                s.accompaniment, x - dropped[sl] / weight[sl, None], atol=4e-7
            )
            np.testing.assert_allclose(s.accompaniment + s.vocal_estimate, x, atol=1e-7)

    def test_selection_and_validation(self):
        with patch("separation.session", return_value=SpectrumSession()) as create:
            model = load_separator()
            create.assert_called_once_with(DEFAULT_MODEL)
        self.assertEqual(model.name, "breeze")
        with self.assertRaises(ValueError):
            model.separate(np.zeros((500, 2)), 48000)
        with self.assertRaises(ValueError):
            model.separate(np.zeros((500, 1)), RATE)
        with self.assertRaises(ValueError):
            model.separate(np.full((500, 2), np.nan), RATE)
        with (
            patch.object(SpectrumSession, "get_outputs", return_value=[]),
            self.assertRaises(ValueError),
        ):
            Breeze(SpectrumSession())
