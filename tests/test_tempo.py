import ctypes.util
import unittest

import numpy as np

from planner import propose
from test_mix import MIX, pair

if MIX:
    from decision import Grid, search
    from render import transition
    from separation import RATE


class TempoTests(unittest.TestCase):
    def test_native_endpoints_and_monotone_in_both_directions(self):
        for a, b in ((100, 110), (110, 100)):
            plan = propose(a, b, 12, flexibility=(.15,)*6 + (1.,)*6)
            steps = np.diff(plan.boundaries_s)
            self.assertAlmostEqual(plan.stretch_a[0], 1)
            self.assertAlmostEqual(plan.stretch_b[-1], 1)
            self.assertTrue(np.all(np.diff(steps) * (a-b) > 0))
            self.assertLess(abs(steps[5] - steps[0]), abs(steps[-1] - steps[6]))
            np.testing.assert_allclose(np.array(plan.stretch_a)*60/a,
                                       np.array(plan.stretch_b)*60/b)

    def test_invalid_weights(self):
        for weights in ((1.,), (0.,)*8, (float('nan'),)*8):
            with self.assertRaises(ValueError):
                propose(100, 110, 8, flexibility=weights)


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class PhraseDurationTests(unittest.TestCase):
    def test_nonstandard_lengths_follow_the_available_intro(self):
        for n in (12, 20, 24, 28):
            a, b = pair()
            b.loud[:] = -12
            b.loud[:n] = -23
            c = search(a, b)[0]
            self.assertEqual(c.beats, n)
            self.assertEqual(c.b_start, b.beats[0])
        self.assertEqual({c.beats for c in search(*pair())}, {8, 16, 32})

    @unittest.skipUnless(ctypes.util.find_library("rubberband"), "requires Rubber Band")
    def test_unequal_speed_render_and_resume(self):
        a, b = pair()
        b.pulse = Grid(112, .2, .6)
        b.beats = np.arange(84)*b.pulse.period + .2
        b.loud[12:32] = -12
        a.vocal[68:74] = -17
        c = search(a, b)[0]
        self.assertEqual(c.beats, 12)
        self.assertLess(c.tempo_flexibility[0], c.tempo_flexibility[-1])
        x = np.full((42*RATE, 2), .07, "f")
        y = x[:10*RATE] * .3
        left, right, start, resume = transition(x, y, x, y, c)
        switch = round(c.a_start*RATE) + round(c.timeline.boundaries_s[-1]*RATE) - start
        self.assertEqual(resume - (len(right)-switch), round(c.b_start*RATE) +
                         round(c.beats*60*RATE/c.bpm_b))
        self.assertEqual(left.shape, right.shape)
        np.testing.assert_array_equal(right[switch:], y[resume-(len(right)-switch):resume])
