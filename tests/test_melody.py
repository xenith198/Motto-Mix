import unittest

import numpy as np

from test_mix import MIX, pair
from planner import ChangeTrack
from separation import RATE

if MIX:
    from decision import search
    from melody import (STEPS, backing_correlation, contour, held_note, line, line_cost,
                        line_gaps, pickup_status, singing)


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class MelodyTests(unittest.TestCase):
    def test_detect_rising_voice_and_ignore_identical_backing(self):
        t = np.arange(RATE) / RATE
        signal = np.sin(2 * np.pi * (200*t + 30*t*t))
        x = np.column_stack([signal, signal]).astype('f')
        times = np.array([0, RATE//2, RATE])
        pitches = contour(x, x*0, times)
        expected = 69 + 12*np.log2((200 + 60*(np.arange(16)+.5)/16)/440)
        np.testing.assert_allclose(pitches[:, :, 0].ravel(), expected, atol=.1)
        np.testing.assert_array_equal(contour(x, x, times), 0)

    def test_shared_midrange_in_both_channels(self):
        t = np.arange(RATE) / RATE
        bed = np.sin(2 * np.pi * 320 * t)
        backing = np.column_stack([bed, -bed]).astype("f")
        times = np.array([0, RATE//2, RATE])
        np.testing.assert_allclose(backing_correlation(1.1*backing, backing, times), 1, atol=1e-5)
        np.testing.assert_array_equal(backing_correlation(backing, backing, times), 0)
        other = np.sin(2 * np.pi * 460 * t)[:, None]
        self.assertTrue(np.all(abs(backing_correlation(backing + other, backing, times)) < .01))

    def test_weak_shared_signal_needs_independent_support(self):
        _, b = pair()
        b.loud[:] = -8
        b.vocal[9:12] = -25, -29, -34
        b.backing_corr = np.full(84, .5)
        self.assertEqual(pickup_status(b, 10), "pickup")  # missing contour
        b.melody = np.zeros((84, STEPS, 2))
        self.assertEqual(pickup_status(b, 10), "residual")
        b.backing_corr[9] = .12
        self.assertEqual(pickup_status(b, 10), "pickup")
        b.backing_corr[9] = .5
        b.melody[9:11] = [62, .9]
        self.assertEqual(pickup_status(b, 10), "pickup")
        b.melody[10] = [66, .9]  # changing pitch can still be one phrase
        self.assertEqual(pickup_status(b, 10), "pickup")
        b.melody[:] = 0
        b.vocal[10] = -18  # unpitched, strong return
        self.assertEqual(pickup_status(b, 10), "pickup")
        b.vocal[10] = -29
        b.loud[9] = -21
        self.assertEqual(pickup_status(b, 10), "pickup")

    def test_rest_and_weak_stereo_hit(self):
        _, b = pair()
        b.melody = np.zeros((84, STEPS, 2))
        b.loud[:] = -8
        b.vocal[8] = -16
        self.assertEqual(pickup_status(b, 0), "clear")
        self.assertEqual(pickup_status(b, 10), "finished")
        b.vocal[10] = -19
        self.assertEqual(pickup_status(b, 10), "pickup")
        b.vocal[10] = -42
        b.vocal[9] = -25
        self.assertEqual(pickup_status(b, 10), "faint")
        b.melody[9,-1] = [64, .85]
        self.assertEqual(pickup_status(b, 10), "pickup")

    def test_detector_and_pitch_must_both_agree(self):
        a, _ = pair()
        a.melody = np.tile([64., .95], (84, STEPS, 1))
        self.assertFalse(held_note(singing(a), 4))
        a.vocal[3:5] = -18
        self.assertTrue(held_note(singing(a), 4))
        a.melody[:, :, 1] = .5
        self.assertFalse(held_note(singing(a), 4))

    def test_rest_separates_two_lines_and_ignores_short_hits(self):
        track = np.r_[60:68, [0]*4, 65:57:-1, [0]*4, 77, 78]
        first = line(track, 0, 4, last=False)
        last = line(track, 0, 4, last=True)
        self.assertEqual(first[0], 0)
        self.assertGreater(first[2], 0)
        self.assertLess(last[2], 0)
        self.assertEqual(last[0], 2.5)

    def test_phrase_timing_accounts_for_pickup(self):
        a, b = (79, 61, 3), (31, 71, -3)
        self.assertGreater(line_cost(line_gaps(a, b, 80, 32)), 0)
        self.assertIsNone(line_cost(line_gaps(a, b, 80, 33)))
        self.assertEqual(line_cost(line_gaps(a, b, 80, 28)), 0)
        self.assertEqual(line_cost(line_gaps(None, b, 80, 32)), 0)

    def test_avoid_cutting_sustained_note_at_exit(self):
        a, b = pair()
        a.melody = np.tile([62., .92], (84, STEPS, 1))
        a.vocal[79:81] = -25
        a.loud[80:] = -22
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        a.melody[80] = 0
        self.assertIsInstance(search(a, b), list)
