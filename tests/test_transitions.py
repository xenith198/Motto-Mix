from itertools import pairwise
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from planner import ChangeTrack, plan_transition, propose


class TransitionTests(unittest.TestCase):
    def test_plan(self):
        p = propose(120, 100, 32)
        self.assertAlmostEqual(p.boundaries_s[-1], 17.6)
        for i, (start, end) in enumerate(pairwise(p.boundaries_s)):
            self.assertAlmostEqual(end - start, p.stretch_a[i] * 0.5)
            self.assertAlmostEqual(end - start, p.stretch_b[i] * 0.6)
        self.assertEqual(propose(120, 120, 32).stretch_a, (1.0,) * 32)
        for args in [(0, 100, 8), (100, float('nan'), 4), (120, 120, 0)]:
            with self.assertRaises(ValueError):
                propose(*args)

    def test_same_bpm_cannot_override_style_or_track_support(self):
        with patch("planner.propose", side_effect=AssertionError("unexpected beat matching")):
            for status, reason in (("distant", "style_mismatch"),
                                   ("unsupported", "unsupported_track"),
                                   ("unknown", "unknown_compatibility")):
                with self.subTest(status=status):
                    result = plan_transition(120, 120, compatibility=status, reliable_beats=True)
                    self.assertEqual(result, ChangeTrack(reason))

    def test_bpm_only_requests_another_track(self):
        self.assertEqual(plan_transition(95, 95), ChangeTrack("unknown_compatibility"))

    def test_unreliable_or_missing_grid(self):
        for a, b, reliable in [(120, 120, False), (None, 100, True),
                               (120, float("nan"), True), (0, 120, True)]:
            result = plan_transition(a, b, compatibility="compatible", reliable_beats=reliable)
            self.assertEqual(result, ChangeTrack("unreliable_beats"))

    def test_only_eligible_pair_gets_beat_plans(self):
        params = dict(compatibility="compatible", reliable_beats=True)
        self.assertEqual(plan_transition(120, 100, **params),
                         tuple(propose(120, 100, n) for n in (16, 32, 64)))
        self.assertEqual(plan_transition(120, 100, beats=(), **params),
                         ChangeTrack("no_candidate"))

    def test_cli_requests_new_track_without_planning(self):
        cli = Path(__file__).parents[1] / "planner.py"
        result = subprocess.run(
            [sys.executable, str(cli), "120", "120", "--compatibility", "distant",
             "--reliable-beats"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("请换一首歌", result.stderr)
        self.assertEqual(result.stdout, "")
