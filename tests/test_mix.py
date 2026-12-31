import ctypes.util
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from clarity import RATE
from planner import ChangeTrack

MIX = all(importlib.util.find_spec(m) for m in ("soundfile", "pyloudnorm", "mutagen", "scipy"))
if MIX:
    from automix import choose, main, save
    from decision import FPS, Edge, Grid, grid, search
    from render import render, transition
    from stretch import warp
    from sweep import filter_move, sweep_mix
    from trackio import decode


def pair():
    def edge():
        n = 84
        return Edge(
            Grid(120, 0.2, 0.6),
            np.arange(n) * 0.5 + 0.2,
            np.full(n, -12.0),
            np.full(n, -60.0),
            np.tile(np.eye(12)[0], (n, 1)),
            np.ones(n),
            0,
            0.0,
            np.zeros(7),
            np.ones(4),
        )

    a, b = edge(), edge()
    a.loud[80:] = -55
    b.loud[:32] = -28
    return a, b


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class MixTests(unittest.TestCase):
    def test_quiet_ending_does_not_count_as_skipped_music(self):
        from decision import quiet_tail

        a, b = pair()
        a.loud[60:] = -34
        a.attacks[60:] = 0.25
        a.projected = True
        self.assertEqual(quiet_tail(a), 60)
        self.assertAlmostEqual(search(a, b)[0].switch, a.beats[60])
        a.vocal[77] = -25
        self.assertEqual(search(a, b), ChangeTrack("unreliable_beats"))
        a.vocal[77] = -60
        a.attacks[60:] = 1
        self.assertEqual(search(a, b), ChangeTrack("unreliable_beats"))

    def test_quiet_lead_gets_space_only_against_instrumental_pickup(self):
        a, b = pair()
        a.loud[:80] = -23
        a.vocal[:80] = -25
        b.loud[:32] = -17
        c = search(a, b)[0]
        self.assertEqual(c.strategy, "vocal")
        self.assertEqual(c.vocal_space_db, 5)
        b.loud[:32] = -28
        self.assertEqual(search(a, b)[0].vocal_space_db, 0)

    def test_vocal_release_over_changing_backing(self):
        from render import automation

        t = np.linspace(0, 1, 1001)
        x = np.ones((len(t), 2), dtype="f")
        voice = automation(x, x * 0, t, False, 0, space_db=5)
        np.testing.assert_allclose(voice[930], 1)
        np.testing.assert_allclose(voice[-1], 0)
        pickup = automation(x, x, t, True, 0, space_db=5)
        regular = automation(x, x, t, True, 0)
        self.assertLess(pickup[700, 0], regular[700, 0])
        np.testing.assert_allclose(pickup[-1], regular[-1])

    def test_grid_phase(self):
        times = np.arange(int(42 * FPS)) / FPS
        self.assertIsNone(grid(times, np.zeros((2, len(times)))))
        period = 60 / 115
        distance = (times - 0.12 + period / 2) % period - period / 2
        hits = np.exp(-np.square(distance / 0.009))
        pulse = grid(times, np.stack((hits, hits)))
        self.assertAlmostEqual(pulse.bpm, 115, delta=0.08)
        self.assertAlmostEqual(pulse.phase, 0.12, delta=0.01)

    def test_sustained_bass_entry_requires_two_bars_and_matching_pulses(self):
        a, b = pair()
        b.loud[:] = -12
        b.bass_attacks = np.ones(len(b.beats))
        b.bass_attacks[[8, 16]] = 3
        b.bass_sustain = np.full(len(b.beats), -20.0)
        b.bass_sustain[16:20] = -14
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.bass_sustain[20:24] = -14
        c = search(a, b)[0]
        self.assertEqual(c.beats, 16)
        self.assertAlmostEqual(c.b_start, b.beats[0])
        b.bass_attacks[8] = 1
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.bass_attacks[8] = 3
        b.pulse = Grid(125, 0.2, 0.6)
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_bass_phrase_preserves_existing_entry_and_vocal_checks(self):
        a, b = pair()
        b.loud[:] = -12
        b.bass_attacks = np.ones(len(b.beats))
        b.bass_attacks[[8, 16]] = 3
        b.bass_sustain = np.full(len(b.beats), -20.0)
        b.bass_sustain[16:24] = -14
        a.vocal[64:80] = b.vocal[:16] = -15
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        a.vocal[:] = b.vocal[:] = -60
        b.loud[28:32] = -18
        self.assertTrue(all(c.b_start + c.beats * 0.5 == b.beats[32] for c in search(a, b)))

    @staticmethod
    def quiet_intro():
        a, b = pair()
        a.loud[76:80] = [-16, -15, -17, -26]
        b.loud[:] = -12
        a.transients = np.full((84, 64), 0.01)
        b.transients = np.full((84, 64), 0.0006)
        a.bass_sustain = np.full(84, -14.0)
        a.bass_sustain[76:] = -60
        b.bass_sustain = np.full(84, -21.0)
        b.bass_sustain[16:24] = -15
        b.bass_attacks = np.ones(84)
        b.bass_attacks[[0, 8, 16]] = 3
        return a, b

    def test_spatial_drop_can_veto_a_sparse_tail_bridge(self):
        a, b = self.quiet_intro()
        a.stereo = np.tile([0.01, 0.01, 0.004], (84, 6, 1))
        b.stereo = np.tile([0.01, 0.01, 0.009], (84, 6, 1))
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.stereo = a.stereo
        plan = search(a, b)[0]
        self.assertEqual(plan.strategy, "outro_bridge")
        self.assertEqual(plan.stereo["body"]["side_pct"], [30, 30])

    def test_quiet_intro_waits_for_closing_bar(self):
        a, b = self.quiet_intro()
        c = search(a, b)[0]
        self.assertEqual(c.strategy, "outro_bridge")
        self.assertAlmostEqual(c.switch, a.beats[80])
        b.transients[:] = a.transients
        self.assertNotEqual(search(a, b)[0].strategy, "outro_bridge")

    def test_unsafe_closing_bar_does_not_force_overlap(self):
        a, b = self.quiet_intro()
        for signal in (a.vocal, a.bass_sustain, a.loud):
            with self.subTest():
                prev = signal[79]
                signal[79] = -18
                self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
                signal[79] = prev

    def test_outro_preserves_first_attack_and_quiet_decay(self):
        c = search(*self.quiet_intro())[0]
        a = np.full((RATE * 42, 2), 0.01, "f")
        b = np.zeros((RATE * 3, 2), "f")
        entry = round(c.b_start * RATE)
        b[entry : entry + 100] = 0.4
        left, right, start, after = transition(a, b, a, b, c)
        cut = round(c.switch * RATE) - start
        np.testing.assert_array_equal(right[:cut], 0)
        np.testing.assert_array_equal(right[cut:], b[entry:after])
        np.testing.assert_allclose(left[0], a[start], atol=1e-7)
        self.assertGreater(left[cut, 0], 0)
        self.assertAlmostEqual(left[-1, 0], 0)

    def test_prefer_full_phrase(self):
        a, b = pair()
        best = search(a, b)[0]
        self.assertEqual(best.beats, 32)
        self.assertAlmostEqual(best.a_start, 24.2)
        self.assertAlmostEqual(best.b_start, 0.2)
        self.assertAlmostEqual(best.switch, 40.2)

    def test_first_vocal_after_one_beat_break(self):
        a, b = pair()
        b.loud[:] = -12
        b.loud[31] = -23
        b.vocal[32:36] = -18
        best = search(a, b)[0]
        self.assertEqual(best.beats, 32)
        self.assertAlmostEqual(best.b_start, 0.2)
        b.vocal[33:36] = -60
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.vocal[33:36] = -18
        b.loud[31] = -12
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_decay_does_not_move_exit_into_reverb_tail(self):
        a, b = pair()
        a.loud[72:76] = -20
        a.loud[76:80] = -35
        choices = search(a, b)
        for c in choices:
            self.assertAlmostEqual(c.switch, a.beats[72])

    def test_reject_mismatch_or_missing_grid(self):
        a, b = pair()
        self.assertEqual(search(a, None), ChangeTrack("unreliable_beats"))
        b.tone[::2] = 24
        self.assertEqual(search(a, b), ChangeTrack("style_mismatch"))
        b.tone[:] = 0
        b.pulse = Grid(85, 0.1, 0.6)
        self.assertEqual(search(a, b), ChangeTrack("style_mismatch"))

    def test_reject_incompatible_pitch_and_vocal_overlap(self):
        a, b = pair()
        a.pitches[:] = np.eye(12)[3]
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        a, b = pair()
        a.vocal[:80] = -15
        b.vocal[:] = -16
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        a, b = pair()
        a.vocal[81:] = -15
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_short_tracks_do_not_run_inference(self):
        self.assertIsInstance(choose([np.zeros((20, 2))] * 2, None), ChangeTrack)

    def test_flac_round_trip_and_no_overwrite(self):
        x = np.random.default_rng(9).uniform(-0.5, 0.5, (15000, 2)).astype("f")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.flac"
            save(path, x, "test")
            np.testing.assert_allclose(decode(path), x, atol=1.2e-7)
            with self.assertRaises(FileExistsError):
                save(path, x, "test")

    @unittest.skipUnless(ctypes.util.find_library("rubberband"), "requires Rubber Band")
    def test_stretch_preserves_stereo_and_frame_count(self):
        x = np.zeros((RATE, 2), "f")
        x[10000:12000] = 0.1
        y = warp(x, [RATE // 2, RATE], [RATE // 2 + 200, RATE + 333])
        self.assertEqual(y.shape, (RATE + 333, 2))
        self.assertTrue(np.max(abs(y)) > 0.01)
        np.testing.assert_allclose(y[:, 0], y[:, 1], atol=1e-5)

    def test_original_audio_on_both_sides_of_join(self):
        a, b = pair()
        c = search(a, b)[0]
        x = np.full((RATE * 45, 2), 0.05, "f")
        y = x * 0.3
        left, right, start, after = transition(x, y, x, y, c)
        np.testing.assert_allclose(left[0] + right[0], x[start], atol=1e-6)
        np.testing.assert_allclose(left[-1] + right[-1], y[after - 1], atol=1e-6)

    def test_narrow_sweep_keeps_dry_endpoints_and_low_band(self):
        t = np.arange(RATE) / RATE
        for incoming in (False, True):
            x = np.sin(2 * np.pi * t[:, None] * [5000 if incoming else 85, 13500]).astype("f")
            y = sweep_mix(x, 0.65 * x, np.full(len(x), float(incoming)), incoming, 6, narrow=True)
            np.testing.assert_allclose(y, x, atol=6e-7)
            y = filter_move(x, np.full(len(x), 0.6), incoming, narrow=True)
            ratio = y[2048:-2048].std(axis=0) / x.std(axis=0)
            self.assertGreater(ratio[0], 0.8 if incoming else 0.98)
            self.assertLess(ratio[1], 0.13)

    def test_sweep_preserves_dry_stereo_endpoints(self):
        x = np.random.default_rng(83).uniform(-0.5, 0.5, (7013, 2)).astype("f")
        for incoming in (False, True):
            t = np.full(len(x), float(incoming))
            y = sweep_mix(x, x * 0.7, t, incoming, 9)
            np.testing.assert_allclose(y, x, atol=3e-7)
            silent = sweep_mix(x, x * 0.7, 1 - t, incoming, 9)
            np.testing.assert_array_equal(silent, 0)

    def test_sweep_retains_outgoing_bass_and_incoming_highs(self):
        time = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * time[:, None] * [100, 8000]).astype("f")
        for incoming in (False, True):
            y = filter_move(x, np.full(len(x), 0.75), incoming)
            ratio = y[2048:-2048].std(axis=0) / x.std(axis=0)
            self.assertGreater(ratio[int(incoming)], 0.98)
            self.assertLess(ratio[1 - int(incoming)], 0.05)

    def test_short_context_is_clamped_to_available_audio(self):
        c = search(*pair())[0]
        x = np.random.default_rng(30).normal(0, 0.05, (RATE * 42, 2)).astype("f")
        y = x[: 17 * RATE]
        clip, stats = render(x, y, x, y, c)
        self.assertEqual(len(clip), round(22.8 * RATE))
        self.assertEqual(stats["clip_switch_s"], 22)
        self.assertFalse(stats["narrow_sweep"])
        self.assertAlmostEqual(stats["clip_start_s"], 18.2)
        self.assertLessEqual(stats["true_peak_dbtp"], -1.3 + 1e-5)

    def test_cli_rejected_pair_never_writes_audio(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "output"
            with (
                patch("sys.argv", ["automix.py", "a", "b", "--sweep", "--out", str(out)]),
                patch("automix.decode", return_value=np.zeros((20, 2))),
                patch("automix.load_separator", return_value=SimpleNamespace(name="breeze")),
                patch("automix.render") as renderer,
                self.assertRaisesRegex(SystemExit, "换一首歌"),
            ):
                main()
            renderer.assert_not_called()
            self.assertFalse(out.exists())

    def test_cli_exports_only_transition_and_report(self):
        c = search(*pair())[0]
        x = np.random.default_rng(31).normal(0, 0.05, (RATE * 45, 2)).astype("f")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "output"
            with (
                patch(
                    "sys.argv",
                    ["automix.py", "a", "b", "--sweep", "--narrow-sweep", "--out", str(out)],
                ),
                patch("automix.decode", return_value=x),
                patch("automix.load_separator", return_value=SimpleNamespace(name="breeze")),
                patch("automix.choose", return_value=[(c, x, x)]),
            ):
                main()
            self.assertEqual({f.name for f in out.iterdir()}, {"preview.flac", "report.json"})
            report = json.loads((out / "report.json").read_text())
            timings = report["timings_s"]
            self.assertTrue(all(s >= 0 for s in timings.values()))
            self.assertAlmostEqual(
                sum(v for k, v in timings.items() if k != "total"), timings["total"]
            )
            self.assertTrue(report["sweep"])
            self.assertTrue(report["narrow_sweep"])
            self.assertEqual(report["strategy"], "sweep")
            self.assertEqual(report["ranked"][0]["strategy"], "balanced")
            self.assertEqual(len(report["energy_gain_db"]), c.beats)
            self.assertEqual(report["sections_b"][0]["kind"], "quiet")
            self.assertEqual(report["duration_s"], 32)
            self.assertEqual(report["clip_switch_s"], 22)
            self.assertEqual(len(decode(out / "preview.flac")), 32 * RATE)
