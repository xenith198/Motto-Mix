import unittest

import numpy as np

from separation import RATE
from stereo import (
    beat_moments,
    contrast,
    frame_moments,
    image_metrics,
    moments,
    rows,
    strong_contraction,
)


class StereoTests(unittest.TestCase):
    def setUp(self):
        self.tone = 0.2 * np.sin(np.arange(RATE) * 2 * np.pi * 800 / RATE)

    def pair(self, right):
        return image_metrics(moments(np.column_stack([self.tone, right]), 1)[0])

    def test_center_and_antiphase(self):
        center = self.pair(self.tone)
        self.assertAlmostEqual(center["side_pct"][0], 0, places=4)
        self.assertAlmostEqual(center["correlation"][0], 1, places=5)
        anti = self.pair(-self.tone)
        self.assertAlmostEqual(anti["side_pct"][0], 100, places=4)
        self.assertLess(anti["correlation"][0], -0.999)
        self.assertLess(anti["mono_db"][0], -60)
        self.assertAlmostEqual(anti["balance_db"][0], 0)

    def test_balance_is_not_decorrelation(self):
        p = self.pair(self.tone * 2)
        self.assertAlmostEqual(p["balance_db"][0], 6.0206, places=4)
        self.assertAlmostEqual(p["side_pct"][0], 10, places=4)
        self.assertAlmostEqual(p["correlation"][0], 1, places=5)
        left = self.pair(self.tone * 0)
        self.assertAlmostEqual(left["side_pct"][0], 50)
        self.assertTrue(np.isnan(left["correlation"][0]))

    def test_low_center_high_side_and_silence(self):
        x = np.arange(RATE) / RATE
        lo = np.sin(2 * np.pi * 86 * x)
        hi = np.sin(2 * np.pi * 6600 * x)
        audio = np.column_stack([lo + hi, lo - hi])
        p = beat_moments(frame_moments(audio), [0, RATE // 2, RATE])
        m = image_metrics(p)
        self.assertTrue((m["side_pct"][:, 1] < 0.1).all())
        self.assertTrue((m["side_pct"][:, 4] > 99.9).all())
        z = next(rows(moments(np.zeros((RATE, 2)), 1)))
        self.assertIsNone(z["full_side_pct"])
        self.assertIsNone(z["bass_balance_db"])
        with self.assertRaises(ValueError):
            moments(audio[:300], 1)

    def test_direction_and_floor(self):
        a = np.tile([0.01, 0.01, 0.004], (8, 6, 1))
        b = np.tile([0.01, 0.01, 0.009], (8, 6, 1))
        self.assertTrue(strong_contraction(contrast(a, b)))
        self.assertFalse(strong_contraction(contrast(b, a)))
        self.assertFalse(strong_contraction(contrast(a, b * 1e-9)))
        b[:, 2] = a[:, 2]
        self.assertFalse(strong_contraction(contrast(a, b)))
