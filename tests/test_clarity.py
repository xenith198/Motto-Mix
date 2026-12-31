from types import SimpleNamespace
import unittest

import numpy as np

from clarity import BLOCK, RATE, Clarity
from check_clarity import lag


class DelaySession:
    """Stub with four delayed blocks and intentionally reordered outputs."""

    def get_inputs(self):
        return [SimpleNamespace(name="audio", type="tensor(float)", shape=[1, 2, BLOCK])] + [
            SimpleNamespace(name=f"s{i}_in_state", type="tensor(float)",
                            shape=[1, 2, BLOCK] if i < 4 else [1]) for i in range(48)]

    def get_outputs(self):
        names = self.get_inputs()
        names[0].name = "target_1"
        for v in names[1:]:
            v.name = v.name.replace("_in_state", "_out_state")
        return names[::-1]

    def run(self, names, feed):
        out = {"target_1": feed["s3_in_state"] * .75, "s0_out_state": feed["audio"]}
        for i in range(1, 48):
            out[f"s{i}_out_state"] = feed[f"s{i-1 if i < 4 else i}_in_state"]
        return [out[k] for k in names]


class ClarityTests(unittest.TestCase):
    def setUp(self):
        self.model = Clarity.__new__(Clarity)
        self.model._bind(DelaySession())

    def test_delay_and_partial_tail(self):
        for frames in (1, BLOCK, BLOCK * 6 + 37):
            x = np.random.default_rng(frames).uniform(-1, 1, (frames, 2)).astype("f")
            stems = self.model.separate(x, RATE)
            np.testing.assert_array_equal(stems.accompaniment, .75*x)
            np.testing.assert_allclose(stems.vocal_estimate, .25*x, atol=1e-7)

    def test_invalid_inputs(self):
        for pcm, rate in [(np.ones((2, 2)), 48000), (np.zeros((0, 2)), RATE),
                          (np.ones((2, 1)), RATE), (np.full((1, 2), np.nan), RATE),
                          (np.ones((1, 2), dtype="int16"), RATE)]:
            with self.assertRaises(ValueError):
                self.model.separate(pcm, rate)

    def test_peak_offsets(self):
        a = np.zeros(100)
        a[50] = 1
        for d in (-32, 0, 23):
            self.assertEqual(lag(a, np.roll(a, d)), d)
