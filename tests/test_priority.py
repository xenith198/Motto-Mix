"""Selection policies share acceptance rules, including on music without a grid."""

from dataclasses import replace
import unittest

import numpy as np

from test_mix import MIX, pair
from planner import ChangeTrack
from separation import RATE

if MIX:
    from decision import search
    from phrases import instrumental_phrases
    from render import transition


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class PriorityTests(unittest.TestCase):
    def test_interior_phrases_survive_later_and_earlier_verses(self):
        a, b = pair()
        a.offset = 42
        a.loud[36:40] = -32
        a.vocal[44:60] = -16
        a.loud[80:] = -20
        b.loud[:32] = -12
        b.vocal[:16] = -16
        b.loud[32:64] = -28
        end = search(a, b)
        best = search(a, b, priority="best")
        self.assertEqual(end, search(a, b, priority="end"))
        self.assertEqual(end[0].switch, a.offset + a.beats[80])
        self.assertAlmostEqual(best[0].switch, a.offset + a.beats[36])
        self.assertAlmostEqual(best[0].b_start, b.beats[32])
        self.assertTrue(all(c.position_bonus == 0 for c in best))
        self.assertGreater(end[0].position_bonus, 0)
        def cues(options):
            return {(c.a_start, c.b_start, c.beats) for c in options}
        self.assertEqual(cues(best), cues(end))

    def test_later_singing_does_not_force_using_the_outro(self):
        a, b = pair()
        a.loud[32:36] = -30
        a.vocal[48:] = -17
        for priority in ("end", "best"):
            plan = search(a, b, priority=priority)[0]
            self.assertAlmostEqual(plan.switch, a.beats[32])
            a.vocal[31:34] = -15
            self.assertEqual(search(a, b, priority=priority), ChangeTrack("no_candidate"))
            a.vocal[31:34] = -60

    def test_best_compares_the_groove_after_the_quiet_intro(self):
        a, b = pair()
        a.loud[48:80] = -24
        a.attacks[48:80] = 0.1
        b.attacks[32:40] = 1.5
        # Stronger contrast at the quieter ending used to dominate the score.
        best = search(a, b, priority="best")
        self.assertAlmostEqual(best[0].switch, a.beats[48])
        self.assertTrue(any(c.switch == a.beats[80] for c in best))
        b.attacks[32:41] = 0.1  # Keep beat 32 as the only entry.
        b.attacks[32] = 1.5
        b.loud[32:40] = -24
        self.assertAlmostEqual(search(a, b, priority="best")[0].switch, a.beats[80])

    @staticmethod
    def drum_break():
        a, b = pair()
        a.loud[:] = -12
        a.bass_sustain = np.full(84, -15.0)
        a.bass_sustain[48:] = -30
        a.stereo = np.full((84, 6, 3), 0.01)
        a.stereo[48:, 4] = 0.001
        a.vocal[40:46] = -18
        a.vocal[46:48] = [-34, -22]
        a.vocal[48:] = -17
        b.vocal[31:36] = -18
        return a, b

    def test_drum_break_can_close_a_line_before_the_next_pickup(self):
        a, b = self.drum_break()
        plan = search(a, b, priority="best")[0]
        self.assertTrue(plan.release_before_pickup)
        self.assertAlmostEqual(plan.switch, a.beats[48])
        self.assertEqual(plan.strategy, "vocal")
        self.assertEqual(plan.vocal_overlap, 0)
        for field, index, value in (
            ("vocal", 46, -18), ("vocal", 47, -16),
            ("bass_sustain", slice(48, None), -15), ("stereo", slice(48, None), 0.01),
        ):
            a, b = self.drum_break()
            getattr(a, field)[index] = value
            self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        a, b = self.drum_break()
        b.vocal[29] = -18
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_planned_vocal_release_leaves_backing_on_the_last_beat(self):
        a, b = self.drum_break()
        plan = search(a, b, priority="best")[0]
        plan = replace(plan, beats=8, a_start=a.beats[40], b_start=b.beats[24])
        dry = np.zeros((26 * RATE, 2), dtype="f")
        dry[:, 0] = 0.1
        backing = dry.copy()
        dry[:, 1] = 0.15
        left, _, start, _ = transition(dry, dry, backing, backing, plan)
        end = round(plan.switch * RATE) - start
        last = left[end - RATE // 3:end - RATE // 6]
        np.testing.assert_allclose(last[:, 1], 0, atol=1e-6)
        self.assertGreater(np.mean(last[:, 0]), 0.01)
        self.assertGreater(left[end - 2 * RATE, 1], 0.1)

    def test_reject_unknown_priority(self):
        with self.assertRaises(ValueError):
            search(*pair(), priority="unknown")

    def test_instrumental_decay_in_the_middle_and_voice_veto(self):
        t = np.arange(12 * RATE) / RATE
        def note(frequency, envelope):
            signal = np.sin(2 * np.pi * frequency * t) * envelope
            return np.repeat(signal[:, None], 2, axis=1).astype("f")
        # Both events are internal. A new section follows the decay in A.
        a = note(196, np.where((t >= 2) & (t < 7), 0.11 * np.exp(-0.6 * (t - 2)), 0.08))
        b = note(294, np.where((t >= 2) & (t < 5), 0.001, 0.06))
        for priority in ("end", "best"):
            def find(left, right):
                return instrumental_phrases(a, b, left, right, 12 * RATE, first=0, priority=priority)
            choice = find(a, b)[0]
            self.assertEqual(choice.strategy, "resonance")
            self.assertIsNone(choice.timeline)
            self.assertTrue(14 <= choice.switch < 19)
            self.assertAlmostEqual(choice.b_start, 3)
            self.assertFalse(find(a, np.zeros_like(b)))
            self.assertFalse(find(np.zeros_like(a), b))
            full = np.vstack([np.zeros_like(a), a])
            xa, xb, start, resume = transition(full, b, a, b, choice)
            self.assertEqual(len(xa), len(xb))
            np.testing.assert_allclose(xa[0] + xb[0], full[start], atol=1e-6)
            np.testing.assert_allclose(xa[-1] + xb[-1], b[resume - 1], atol=1e-6)
