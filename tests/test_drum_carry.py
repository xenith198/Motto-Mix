import unittest

import numpy as np

from test_mix import MIX, pair
from planner import ChangeTrack

if MIX:
    from decision import FPS, Grid, near_tempo_limit, refine_grid, search
    from separation import RATE
    from sweep import drum_carry_mix, percussion


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class TempoBoundaryTests(unittest.TestCase):
    def test_refit_uses_actual_pulse_without_rounding_up(self):
        time = np.arange(int(140 * FPS)) / FPS
        for target in [74.98, 74.99, 75.00]:
            period = 60 / target
            phase = (time - .334 + period/2) % period - period/2
            hits = np.exp(-((phase / .012) ** 2))
            grid = refine_grid(time, np.stack((hits, hits)), 74.99)
            self.assertEqual(grid.bpm, target)
            self.assertAlmostEqual(grid.phase, .334, delta=.004)

    def test_limit_is_still_inclusive_and_symmetric(self):
        a, b = pair()
        b.pulse = Grid(84., .35, .6)
        for speed in (74.99, 75, 75.01):
            a.pulse = Grid(speed, .33, .6)
            self.assertTrue(near_tempo_limit(a, b))
            self.assertTrue(near_tempo_limit(b, a))
            self.assertEqual(search(a, b) == ChangeTrack("style_mismatch"), speed < 75)
        a.pulse = Grid(105., .33, .6)
        self.assertFalse(near_tempo_limit(a, b))
        self.assertFalse(near_tempo_limit(a, None))


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class DrumCarryTests(unittest.TestCase):
    def instrumental_pair(self):
        a, b = pair()
        for edge in (a, b):
            edge.stereo = np.ones((84, 6, 3)) * .01
            edge.bass_sustain = np.full(84, -18.)
            edge.mix_pitches = edge.pitches.copy()
        a.loud[:] = -12
        a.vocal[:40] = -16
        a.attacks[48:56] = [.7, 1.6, .8, 1.5] * 2
        b.loud[:32] = -20
        b.attacks[:32] = .2
        b.attacks[32] = 1.4
        b.bass_sustain[:32] = -42
        return a, b

    def test_level_outro_without_a_volume_drop(self):
        a, b = self.instrumental_pair()
        diag = {}
        options = search(a, b, diagnostics=diag)
        self.assertIsInstance(options, list)
        self.assertTrue(all(c.strategy == 'drum_carry' and c.beats == 8 for c in options))
        self.assertEqual(options[0].b_start, b.beats[24])
        self.assertEqual(diag["tested"], len(options) + sum(diag["rejected"].values()))
        self.assertEqual(search(a, b), options)

    def test_block_leads_percussive_intro_or_different_pitches(self):
        for problem in ('singing', 'return', 'drums', 'pitch', 'bass'):
            a, b = self.instrumental_pair()
            if problem == 'singing':
                b.vocal[26] = -16
            elif problem == 'return':
                a.vocal[60:] = -16
            elif problem == 'drums':
                b.attacks[24:32] = 1.5
            elif problem == 'bass':
                b.bass_sustain[24:32] = -19
            else:
                b.pitches[:] = b.mix_pitches[:] = np.eye(12)[1]
            self.assertEqual(search(a, b), ChangeTrack('no_candidate'), problem)

    def test_stereo_transients_and_exact_endpoints(self):
        t = np.arange(2 * RATE) / RATE
        tone = np.sin(2 * np.pi * 440 * t)
        tone[RATE] += 1
        x = np.stack((tone, -tone), axis=1).astype("f")
        hits = percussion(x)
        self.assertLess(np.std(hits[5000:20000]), .02)
        self.assertGreater(abs(hits[RATE, 0]), .5)
        np.testing.assert_allclose(hits[:, 0], -hits[:, 1], atol=1e-6)
        u = t * .7 - .2
        a = drum_carry_mix(x, x, u, False, 4)
        b = drum_carry_mix(x, x, u, True, 4)
        np.testing.assert_allclose(a[u < -.1], x[u < -.1], atol=1e-6)
        np.testing.assert_allclose(a[u > 1], 0, atol=1e-6)
        np.testing.assert_allclose(b[u > 1], x[u > 1], atol=1e-6)
        np.testing.assert_allclose(b[u < -.1], 0, atol=1e-6)
