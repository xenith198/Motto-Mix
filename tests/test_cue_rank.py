import unittest

import numpy as np

from test_mix import MIX, pair

if MIX:
    from cue_rank import adjustments, context, distance
    from decision import search
    from train_matching import cue_examples, fit


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class CueRankTests(unittest.TestCase):
    @staticmethod
    def tracks():
        a, b = pair()
        for e in (a, b):
            e.stereo = np.full((84, 6, 3), .001)
            e.stereo[:, 0] *= 10
            e.bass_sustain = e.loud - 8
            e.mix_pitches = e.pitches.copy()
        a.loud[36:40] = -32
        a.stereo[72:80, 2] *= .2
        return a, b

    def test_larger_arrangement_change_ranks_lower(self):
        a, b = self.tracks()
        right = context(b, None, 32, -12, outgoing=False)
        match = context(a, None, 36, -12, outgoing=True)
        different = context(a, None, 80, -12, outgoing=True)
        self.assertLess(distance(match, right), distance(different, right))
        self.assertIsNone(distance(match, None))
        self.assertIsNone(context(b, None, 80, -12, outgoing=False))

    def test_repeated_overlap_lengths_and_unknowns_are_neutral(self):
        self.assertEqual(adjustments([1., 1., None]), [0, 0, 0])
        x, y = adjustments([1., 9.])
        self.assertEqual(adjustments([1., 1., 9., None]), [x, x, y, 0])
        self.assertTrue(-6 <= y < 0 < x <= 6)

    def test_preferences_apply_before_position_and_never_add_candidates(self):
        a, b = self.tracks()
        def bonuses(priority):
            return {(c.a_start, c.b_start, c.beats): c.continuity_bonus
                    for c in search(a, b, priority=priority)}
        best = bonuses("best")
        self.assertEqual(best, bonuses("end"))
        self.assertLess(min(best.values()), 0)
        self.assertGreater(max(best.values()), 0)
        a.mix_pitches = b.mix_pitches = None
        self.assertEqual(best.keys(), bonuses("best").keys())

    def test_continuation_training_is_deterministic(self):
        a, b = self.tracks()
        x = cue_examples({"a": [a], "b": [b]})
        self.assertEqual(x.shape[1], 16)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(fit(x), fit(x[::-1]), atol=1e-7)
