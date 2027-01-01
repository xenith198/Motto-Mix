import unittest
from unittest.mock import patch

import numpy as np

from test_mix import MIX

if MIX:
    from stretch import warp_pair
    from decision import mono_mix


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class PerformanceTests(unittest.TestCase):
    def test_mono_precision(self):
        x = np.random.default_rng(12).normal(size=(9001, 2)).astype("f")
        np.testing.assert_array_equal(mono_mix(x), x.mean(axis=1))

    def test_parallel_and_serial_order(self):
        a = np.zeros((90000, 2), "f")
        b = a + 1
        for cores in (1, 2):
            with patch("stretch.os.cpu_count", return_value=cores), patch(
                "stretch.warp", side_effect=lambda x, *_: x
            ):
                left, right = warp_pair((a, [90000], [91000]), (b, [90000], [91000]))
                self.assertIs(left, a)
                self.assertIs(right, b)
