import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from planner import ChangeTrack
from test_mix import MIX, pair

if MIX:
    import motto_mix
    from decision import FPS, Grid, half_time_grid, half_time_side
    with patch.object(sys, "path", [str(Path(__file__).parents[1] / "android/app/src/main/python"), *sys.path]):
        from mix_report import explain


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class HalfTimeTests(unittest.TestCase):
    def test_only_revisit_plausible_two_to_one_pairs(self):
        a, b = pair()
        a.pulse = Grid(154.01, .174, .42)
        b.pulse = Grid(84, .354, .57)
        self.assertEqual(half_time_side(a, b), 2)
        self.assertEqual(half_time_side(b, a), 3)
        self.assertIsNone(half_time_side(None, a))
        a.projected = True
        self.assertIsNone(half_time_side(a, b))
        a.projected = False
        for speed in (84, 120, 140, 148):
            a.pulse = Grid(speed, .12, .4)
            self.assertIsNone(half_time_side(a, b))

    def test_recover_phase_from_the_recording(self):
        t = np.arange(int(40 * FPS)) / FPS
        phase = (t - .62 + .4) % .8 - .4
        hits = np.exp(-((phase / .012) ** 2))
        pulse = half_time_grid(t, np.stack((hits, hits)), 150)
        self.assertEqual(pulse.bpm, 75)
        self.assertAlmostEqual(pulse.phase, .62, delta=.01)
        self.assertIsNone(half_time_grid(t, np.zeros((2, len(t))), 150))
        hits[-len(t)//3:] = 0
        self.assertIsNone(half_time_grid(t, np.stack((hits, hits)), 150))

    def test_weak_alternate_is_not_accepted_on_tempo_alone(self):
        with patch("decision.tempo_scores", return_value=[.5, .23]):
            self.assertIsNone(half_time_grid(np.arange(10), np.zeros((2, 10)), 154))

    def test_cached_alternative_both_directions_and_unchanged_native_edges(self):
        x = np.zeros((1024, 2), "f")
        for side in (2, 3):
            edges = dict(zip((2, 3), pair()))
            fast = edges[side]
            fast.pulse = Grid(154.01, .174, .42)
            edges[5-side].pulse = Grid(84, .2, .57)
            alternate = pair()[side-2]
            alternate.pulse = Grid(77.005, .76, .42)
            for edge in (*edges.values(), alternate):
                edge.beats = edge.pulse.phase + np.arange(84) * edge.pulse.period
            q = {}
            cache = Mock(return_value=alternate)
            loaders = {part: Mock(return_value=x[:512]) for part in edges}
            with patch.object(motto_mix, "MIN_TRACK_SECONDS", 0):
                ranked = motto_mix.analyze(
                    x, x, separate=lambda _, part: loaders[part],
                    cache_analysis=lambda part, _: edges[part], cache_half_time=cache,
                    diagnostics=q,
                )
            cache.assert_called_once()
            self.assertEqual(cache.call_args.args[0], side)
            for loader in loaders.values():
                loader.assert_called_once_with()
            self.assertEqual(fast.pulse.bpm, 154.01)
            c = ranked[0][0]
            self.assertEqual((c.bpm_a, c.bpm_b)[side-2], 77.005)
            self.assertLessEqual(max(c.timeline.stretch_a + c.timeline.stretch_b), 1.12)
            self.assertGreaterEqual(min(c.timeline.stretch_a + c.timeline.stretch_b), 1/1.12)
            _, report = explain(q, c, 200, 210)
            self.assertIn("77.005 BPM", report)
            self.assertIn("154.01 BPM", report)
            self.assertIn("9.08%", report)

    def test_failed_verification_keeps_rejection_and_deferred_stems(self):
        a, b = pair()
        a.pulse, b.pulse = Grid(154, .1, .4), Grid(84, .2, .5)
        x = np.zeros((1024, 2), "f")
        q = {}
        loader = Mock()
        with patch.object(motto_mix, "MIN_TRACK_SECONDS", 0), patch.object(
            motto_mix, "onset", return_value=(np.arange(50), np.zeros((2, 50)))
        ):
            result = motto_mix.analyze(
                x, x, separate=lambda *_: loader, diagnostics=q,
                cache_analysis=lambda part, _: a if part == 2 else b,
            )
        loader.assert_not_called()
        self.assertEqual(result, ChangeTrack("style_mismatch"))
        self.assertFalse(q["half_time"])
        self.assertIn("保留原测速度", explain(q, result, 200, 210)[1])
