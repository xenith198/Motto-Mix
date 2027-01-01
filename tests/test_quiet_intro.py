import unittest

import numpy as np

from planner import ChangeTrack
from test_mix import MIX, pair

if MIX:
    from decision import Grid, search
    from render import resolve_strategy
    from sweep import quiet_intro_mix
    from test_harmony import triad


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class QuietIntroTests(unittest.TestCase):
    def example(self):
        a, b = pair()
        a.offset = 42.
        a.pulse = Grid(121, .2, .6)
        for e in (a, b):
            e.stereo = np.ones((84, 6, 3)) * .01
            e.bass_sustain = np.full(84, -18.)
            e.transients = np.zeros((84, 64))
            e.transients[:, 1] = .04
            e.pitches = triad(0, 84)
            e.melody = np.zeros((84, 8, 2))
        a.attacks[48:80] = [.9, 1.5, .7, 1.5] * 8
        b.bass_sustain[:31] = -43
        b.attacks[:32] = .25
        b.attacks[32] = 1.5
        b.loud[:31] = -31
        b.loud[31] = -16
        b.vocal[31:40] = -20
        b.pitches[:31] = .86 * np.eye(12)[2] + .14
        for e in (a, b):
            e.mix_pitches = e.pitches.copy()
        return a, b

    def test_recover_dry_pickup_in_both_priorities(self):
        a, b = self.example()
        for priority in ("best", "end"):
            d = {}
            plans = search(a, b, diagnostics=d, priority=priority)
            self.assertIsInstance(plans, list, d)
            c, = plans
            self.assertEqual((c.a_start, c.b_start, c.beats), (a.offset+a.beats[48], b.beats[0], 32))
            self.assertEqual(resolve_strategy(c, True), "quiet_intro")
            self.assertEqual(d["tested"], sum(d["rejected"].values()) + d["eligible"])
            self.assertEqual(d["quiet_intro"], 1)

    def test_refuse_unsafe_rest_or_unrelated_arrival(self):
        for reason in ("clash", "flat", "vocal", "gap", "bass", "pickup", "drums", "speed", "loud"):
            a, b = self.example()
            if reason == "clash":
                b.mix_pitches[32:40] = triad(1, 8)
            elif reason == "flat":
                b.mix_pitches[32:40] = .2
            elif reason == "vocal":
                a.vocal[73:77] = -18
            elif reason == "gap":
                a.vocal[71] = -23
            elif reason == "bass":
                b.bass_sustain[14] = -17
            elif reason == "pickup":
                b.vocal[20] = -18
            elif reason == "drums":
                a.transients[:] = 0
            elif reason == "speed":
                a.pulse = Grid(126., .2, .6)
            else:
                b.loud[:31] = -21
            self.assertEqual(search(a, b), ChangeTrack("no_candidate"), reason)

    def test_no_overlapping_pitched_bodies_and_unattenuated_pickup(self):
        for n in (16, 32):
            t = np.linspace(-.05, 1.05, 65536)
            x = np.ones((len(t), 2), "f")
            bed = np.zeros_like(x)
            a = quiet_intro_mix(x, bed, t, False, 9, beats=n)
            b = quiet_intro_mix(x, bed, t, True, 9, beats=n)
            np.testing.assert_allclose(a[t <= 0], 1, atol=1e-6)
            np.testing.assert_allclose(a[t >= 1-8/n], 0, atol=1e-6)
            np.testing.assert_allclose(b[t < 1-8/n], 0, atol=1e-6)
            np.testing.assert_allclose(b[t >= 1-1/n], 1, atol=1e-6)
