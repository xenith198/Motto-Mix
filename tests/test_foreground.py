import unittest
from unittest.mock import patch

import numpy as np

from test_mix import MIX, pair

if MIX:
    import foreground
    import stereo
    from train_foreground import fit


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class ForegroundTests(unittest.TestCase):
    def test_clear_a_false_center_only_before_a_confirmed_phrase(self):
        _, edge = pair()
        edge.vocal[:] = -19
        p = np.full(len(edge.beats), 0.1)
        p[32:44] = 0.8
        adjusted = foreground.refine(edge, p, incoming=True)
        self.assertTrue(np.all(adjusted.vocal[:32] <= -36))
        np.testing.assert_array_equal(adjusted.vocal[32:], edge.vocal[32:])
        np.testing.assert_array_equal(edge.vocal, -19)
        np.testing.assert_array_equal(foreground.refine(edge, p, incoming=False).vocal, edge.vocal)
        p[33:44] = 0.1
        np.testing.assert_array_equal(foreground.refine(edge, p, incoming=True).vocal, edge.vocal)

    def test_stop_at_an_earlier_line_and_preserve_a_pickup(self):
        _, edge = pair()
        edge.vocal[:] = -19
        p = np.full(len(edge.beats), 0.1)
        p[8:16] = p[32:44] = 0.8
        result = foreground.refine(edge, p, incoming=True)
        np.testing.assert_array_equal(result.vocal[8:16], -19)
        self.assertEqual(result.vocal[31], -36)
        p[31] = 0.95
        self.assertGreater(foreground.refine(edge, p, incoming=True).vocal[31], -24)

    def test_isolated_peak_does_not_create_a_singer(self):
        edge, _ = pair()
        p = np.zeros(len(edge.beats))
        p[12] = p[44:51] = 0.95
        adjusted = foreground.refine(edge, p, incoming=False)
        self.assertEqual(adjusted.vocal[12], -60)
        self.assertGreater(adjusted.vocal[48], -24)

    def test_observer_preserves_stereo_features_and_handles_silence(self):
        x = np.zeros((44100, 2), dtype="f")
        blocks = []
        spatial = stereo.frame_moments(
            x, observe=lambda spec, scale: blocks.append(foreground.observations(spec, scale)))
        np.testing.assert_array_equal(spatial, stereo.frame_moments(x))
        values = foreground.features(np.vstack(blocks))
        self.assertEqual(values.shape, (len(spatial), len(foreground.COEFFICIENTS) - 1))
        self.assertTrue(np.isfinite(values).all())

    def test_side_profile_matches_reversed_right_polarity(self):
        rng = np.random.default_rng(1)
        spec = np.fft.rfft(rng.standard_normal((12, 2, stereo.SIZE)))
        frames = foreground.observations(spec, 1e-6, include_side=True)
        np.testing.assert_array_equal(frames[:, 0], foreground.observations(spec, 1e-6))
        spec[:, 1] *= -1
        np.testing.assert_array_equal(frames[:, 1], foreground.observations(spec, 1e-6))

    def test_only_dominant_audible_side_can_add_vocal_protection(self):
        edge, _ = pair()
        frames = np.zeros((1000, 2, 48))
        frames[:300, 0, 1] = 0.02
        frames[:600, 0, 9] = 0.01
        frames[600:, 0, 9] = 1e-6
        with patch.object(foreground, "expit", side_effect=[np.zeros(1000), np.ones(1000)]):
            result = foreground.calibrate(edge, frames, incoming=True)
        self.assertEqual(result.vocal[10], -60)
        self.assertGreater(result.vocal[40], -24)
        self.assertEqual(result.vocal[70], -60)
        np.testing.assert_array_equal(edge.vocal, -60)

    def test_side_prediction_cannot_clear_an_existing_vocal(self):
        edge, _ = pair()
        edge.vocal[:] = -19
        frames = np.zeros((1000, 2, 48))
        frames[:, 0, 9] = 0.01
        side = np.zeros(1000)
        side[345:] = 0.8
        with patch.object(foreground, "expit", side_effect=[np.zeros(1000), side]):
            result = foreground.calibrate(edge, frames, incoming=True)
        np.testing.assert_array_equal(result.vocal, -19)

    def test_fit_keeps_the_intercept_in_raw_feature_units(self):
        x = np.array([[100, 1], [101, 1], [102, 1], [103, 1]], dtype=float)
        weights = fit(x, np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(x @ weights[:-1] + weights[-1] > 0, [False, False, True, True])
