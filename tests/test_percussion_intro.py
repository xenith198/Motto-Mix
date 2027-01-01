import unittest
from dataclasses import replace

import numpy as np

from planner import ChangeTrack
from test_mix import MIX, pair

if MIX:
    from decision import Grid, search
    from melody import residual_levels
    from render import resolve_strategy, transition
    from separation import RATE


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class PercussionIntroTests(unittest.TestCase):
    def vocal_pair(self):
        a, b = pair()
        a.offset = 42.
        b.local_window = (48, 90)
        b.beats += 48
        for e in (a, b):
            e.bass_sustain = np.full(84, -20.)
            e.melody = np.zeros((84, 8, 2))
            e.stereo = np.full((84, 6, 3), .01)
        a.vocal[:72] = -17
        a.melody[:72] = [64, .95]
        a.loud[72:] = -35
        a.bass_sustain[64:72] = -43
        b.loud[:32] = -18
        b.vocal[:] = -21
        b.melody[32:36] = [62, .95]
        b.voice_levels = np.full((84, 8), -18.)
        b.voice_levels[31, 4:] = -29
        b.bass_sustain[29:32] = -36
        b.transients = np.zeros((84, 64))
        b.transients[:, :5] = .03
        return a, b

    def test_blocked_entry_rechecked_at_actual_vocal_start(self):
        a, b = self.vocal_pair()
        d = {}
        plans = search(a, b, diagnostics=d, priority="best")
        self.assertIsInstance(plans, list, d)
        c, = plans
        self.assertEqual(c.strategy, "percussion_intro")
        self.assertEqual(resolve_strategy(c, False), c.strategy)
        self.assertEqual((c.a_start, c.b_start), (a.offset+a.beats[56], b.beats[16]))
        self.assertEqual(d["percussion"], 1)
        self.assertGreater(d["rejected"]["pickup"], 0)
        self.assertEqual(d["tested"], sum(d["rejected"].values()) + d["eligible"])

    def test_missing_or_unsafe_evidence_rejects(self):
        for issue in ("stereo", "pitch", "gap", "late", "bass", "release", "tempo", "projected", "quiet"):
            a, b = self.vocal_pair()
            if issue == "stereo":
                b.voice_levels = None
            elif issue == "pitch":
                b.melody[31, 4:] = [62, .95]
            elif issue == "gap":
                b.voice_levels[31, -1] = -17
            elif issue == "late":
                b.melody[32:34] = 0
            elif issue == "bass":
                b.bass_sustain[31] = -18
            elif issue == "release":
                a.vocal[74] = -16
            elif issue == "tempo":
                b.pulse = Grid(119, .2, .6)
            elif issue == "projected":
                b.projected = True
            else:
                b.transients[:] = 0
            d = {}
            self.assertEqual(search(a, b, diagnostics=d), ChangeTrack("no_candidate"), issue)
            self.assertEqual(d["tested"], sum(d["rejected"].values()), issue)

    def test_residual_levels_use_both_channels_and_variable_beats(self):
        x = np.tile([.1, -.1], (161, 1)).astype("f")
        x[40:80] *= .1
        levels = residual_levels(x, np.zeros_like(x), np.array([0, 80, 161]))
        np.testing.assert_allclose(levels[0, 4:], -40, atol=.001)
        np.testing.assert_allclose(levels[1], -20, atol=.001)

    def test_no_early_vocal_and_dry_joins(self):
        plan = search(*self.vocal_pair())[0]
        c = replace(plan, a_start=3., b_start=1., bpm_b=120.1)
        source = np.random.default_rng(1).normal(0., .1, (13 * RATE, 2)).astype("f")
        silent = np.zeros_like(source)
        xa, xb, start, resume = transition(source, source, silent[2*RATE:], silent, c)
        np.testing.assert_array_equal(xa[:512], source[start:start+512])
        np.testing.assert_array_equal(xb[:round((.75 + c.timeline.boundaries_s[15]) * RATE)], 0)
        np.testing.assert_array_equal(xa[-512:], 0)
        np.testing.assert_array_equal(xb[-512:], source[resume-512:resume])
        with self.assertRaises(ValueError):
            transition(source, source, silent, silent[:RATE], c)
