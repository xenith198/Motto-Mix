"""A late steady passage can be evaluated, but cannot override other checks."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from planner import ChangeTrack
from test_mix import MIX, pair

if MIX:
    import motto_mix
    from decision import FPS, Grid, grid, local_grid, search
    with patch.object(sys, "path", [str(Path(__file__).parents[1] / "android/app/src/main/python"), *sys.path]):
        from mix_report import explain


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class LocalGridTests(unittest.TestCase):
    def test_stable_run_after_free_intro_but_not_one_isolated_window(self):
        t = np.arange(int(113 * FPS)) / FPS
        clicks = np.exp(-(((t - .12 + .25) % .5 - .25) / .012) ** 2)
        hits = clicks * (t >= 48)
        flux = np.stack((hits, hits))
        self.assertIsNone(grid(t, flux))
        start, stop, pulse = local_grid(t, flux)
        self.assertEqual((start, stop), (48, 112))
        self.assertAlmostEqual(pulse.bpm, 120, delta=.04)
        flux[:, t < 80] = 0
        self.assertIsNone(local_grid(t, flux))
        self.assertIsNone(local_grid(t, flux * 0))

    def test_disagreeing_phase_rejects_same_bpm(self):
        t = np.arange(int(49 * FPS)) / FPS
        with patch("decision.grid", side_effect=[Grid(120, .1, .5), Grid(120, .3, .5)]):
            self.assertIsNone(local_grid(t, np.ones((2, len(t)))))

    def test_local_times_on_original_track_and_cache(self):
        a, b = pair()
        b.backing_flux = np.array([.1, .2]), np.ones((2, 2))
        data = np.broadcast_to(np.zeros((1, 2), "f"), (128 * 44100, 2))
        details = {}
        # An embedding player can still choose to cache a local grid independently.
        entries = {}

        def local(part, compute):
            self.assertEqual(part, 3)
            if part not in entries:
                entries[part] = compute()
            return entries[part]

        with patch.object(motto_mix, "onset", return_value=(np.arange(64), np.ones((2, 64)))), \
             patch.object(motto_mix, "local_grid", return_value=(16, 64, b.pulse)) as scan, \
             patch.object(motto_mix, "frame_moments"), patch.object(motto_mix, "describe", return_value=b):
            for priority in ("best", "end"):
                plans = motto_mix.analyze(
                    data, data, priority=priority, separate=lambda x, _: x,
                    cache_analysis=lambda part, _: a if part == 2 else None,
                    cache_local=local, diagnostics=details,
                )
                self.assertEqual(details["local_window"], (16, 64))
                self.assertTrue(all(plan.b_start >= 18 for plan, *_ in plans))
                self.assertEqual(plans[0][2].shape, (64 * 44100, 2))
                self.assertIn("0:16.0 至 1:04.0", explain(details, plans[0][0], 128, 128)[1])
            scan.assert_called_once()
            np.testing.assert_allclose(b.backing_flux[0], [16.1, 16.2])

    def test_local_window_still_requires_safe_entry_and_compatible_tempo(self):
        a, b = pair()
        b.local_window = (0, 48)
        b.loud[8:] = -12
        q = {}
        self.assertEqual(search(a, b, diagnostics=q), ChangeTrack("no_candidate"))
        self.assertEqual(q["no_length"], 1)
        b.pulse = Grid(91, .1, .4)
        self.assertEqual(search(a, b), ChangeTrack("style_mismatch"))

    def test_account_for_pairs_before_testing_windows(self):
        a, b = pair()
        q = {}
        with patch("decision.contrast_cost", return_value=None):
            result = search(a, b, diagnostics=q)
        self.assertEqual(q["tested"], 0)
        self.assertEqual(q["intense"], q["entries"] * q["exits"])
        title, report = explain(q, result, 168, 168)
        self.assertIn("编曲落差", title)
        self.assertIn("尚未检查", report)
        with patch("decision.exit_contrast", side_effect=lambda edge, k: 5.0 if k == 81 else 0.0):
            result = search(a, b, diagnostics=q)
        self.assertEqual(q["alignment"], 1)
        self.assertEqual(q["intense"], 0)
        self.assertIn("1 对在重拍对齐后", explain(q, result, 168, 168)[1])
