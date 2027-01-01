from collections import Counter
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_mix import MIX, pair
from planner import ChangeTrack

if MIX:
    from decision import Grid, search
    with patch.object(sys, "path", [str(Path(__file__).parents[1] / "android/app/src/main/python"), *sys.path]):
        from mix_report import explain


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class ReportTests(unittest.TestCase):
    def test_input_stage_stops_before_harmony(self):
        a, b = pair()
        b.pulse = Grid(85, .2, .6)
        details = {}
        result = search(a, b, diagnostics=details)
        self.assertEqual(result, ChangeTrack("style_mismatch"))
        _, report = explain(details, result, 181, 216)
        self.assertIn("超过 12%", report)
        self.assertIn("1:30.5", report)
        self.assertNotIn("候选筛选", report)
        result = search(None, b, diagnostics=details)
        summary, report = explain(details, result, 181, 216)
        self.assertIn("前曲", summary)
        self.assertNotIn("拍速差", report)

    def test_each_window_has_one_outcome(self):
        a, b = pair()
        a.vocal[:] = -18
        a.vocal[80:] = -55
        b.vocal[:] = -18
        details = {}
        result = search(a, b, diagnostics=details)
        self.assertEqual(result, ChangeTrack("no_candidate"))
        self.assertGreater(details["tested"], 0)
        self.assertEqual(details["tested"], sum(details["rejected"].values()))
        _, report = explain(details, result, 200, 168)
        self.assertIn("人声", report)

    def test_report_distinguishes_repeated_windows_from_suspected_bleed(self):
        data = dict(entries=1, exits=4, tested=4, eligible=0, intense=0,
                    rejected=Counter(pickup=3, clash=1), starts=Counter(pickup=1, residual=1),
                    pickup_example=(40.67, -10.5, -9.1))
        summary, body = explain(data, ChangeTrack("no_candidate"), 180, 200, breeze=True)
        self.assertIn("可能", summary)
        self.assertIn("检查了 2 处", body)
        self.assertIn("伴奏残留", body)
        self.assertIn("0:40.7", body)
        self.assertIn("-10.5 dB", body)
        self.assertNotIn("开启 Breeze", body)

    def test_search_keeps_other_checks_after_a_rest(self):
        import numpy as np
        a, b = pair()
        b.melody = np.zeros((84, 8, 2))
        b.vocal[14] = -24
        details = {}
        choices = search(a, b, diagnostics=details)
        self.assertGreater(details["starts"]["finished"], 0)
        self.assertEqual(details["tested"], len(choices) + sum(details["rejected"].values()))
        self.assertIn("留出一拍", explain(details, choices[0], 200, 168)[1])

    def test_success_preserves_ranking(self):
        a, b = pair()
        details = {}
        choices = search(a, b, diagnostics=details)
        self.assertEqual(choices, search(a, b))
        self.assertEqual(details["eligible"], len(choices))
        self.assertEqual(details["tested"], len(choices) + sum(details["rejected"].values()))
        _, report = explain(details, choices[0], 200, 168)
        self.assertIn("32 拍", report)
        self.assertIn("0:24.2", report)
