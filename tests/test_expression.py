import unittest

import numpy as np

from test_mix import MIX, pair

if MIX:
    from expression import character, contrast_cost
    from train_matching import fit


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class ExpressionTests(unittest.TestCase):
    def test_profile_ignores_mastering_gain(self):
        edge, _ = pair()
        edge.bass_sustain = edge.loud - 8
        edge.stereo = np.full((84, 6, 3), .002)
        edge.stereo[:, 0] *= 20
        x = character(edge, slice(0, 8), -12)
        edge.loud += 10
        edge.stereo *= 10
        edge.bass_sustain += 10
        y = character(edge, slice(0, 8), -2)
        np.testing.assert_allclose(x, y)
        self.assertEqual(contrast_cost(x, y), 0)

    def test_intensity_jump_needs_arrangement_evidence(self):
        quiet = np.array([-12, -1, -22, -34, -26, .1, .1, .2, 2, -13])
        dance = np.array([-4, -8, -9, -14, -4, .5, 1.5, .6, 2, -1])
        self.assertIsNone(contrast_cost(quiet, dance))
        self.assertIsNone(contrast_cost(dance, quiet))
        self.assertEqual(contrast_cost(quiet, None), 0)
        self.assertIsNotNone(contrast_cost(quiet, quiet + [0,0,0,0,0,0,1,0,0,12]))

    def test_no_reward_for_a_larger_mismatch(self):
        w = fit(np.array([[1., -1.], [2., -3.], [2., -2.]]))
        self.assertGreater(w[0], 0)
        self.assertEqual(w[1], 0)
