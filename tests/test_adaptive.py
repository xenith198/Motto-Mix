"""Synthetic controls for cue selection, timbre and stereo energy."""

import unittest
from unittest.mock import patch

import numpy as np
from test_mix import MIX, pair

from clarity import RATE
from planner import ChangeTrack

if MIX:
    from decision import FPS, accent_shift, grid, search
    from dynamics import (
        balance,
        corrections,
        duck_backing,
        pickup_bound,
        voice_activity,
    )
    from musical import chords, key, sections, tonality
    from pickup import Pickup, plan_pickup, shape_pickup
    from render import resolve_strategy
    from sweep import sweep_mix


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class ArrangementTests(unittest.TestCase):
    def test_bass_only_breaks_near_ties(self):
        times = np.arange(int(42 * FPS)) / FPS

        def clicks(bpm):
            phase = (times - 0.1 + 30 / bpm) % (60 / bpm) - 30 / bpm
            return np.exp(-((phase / 0.009) ** 2))

        low = clicks(96)
        signal = np.stack([low + clicks(128), low])
        # Simulate broadband autocorrelation peaks at competing metric levels.
        scores = np.zeros(9301)
        scores[12800 - 7200] = 0.7
        for secondary, expected in ((0.69, 96), (0.55, 128)):
            scores[9600 - 7200] = secondary
            bass = np.zeros_like(scores)
            bass[9600 - 7200] = 0.4
            with patch("decision.tempo_scores", side_effect=[scores, bass]):
                self.assertAlmostEqual(grid(times, signal).bpm, expected, delta=0.08)

    def test_bass_entry_needs_a_sustained_lift(self):
        a, b = pair()
        b.attacks[32] = 0.3
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.bass_attacks = np.ones(len(b.beats))
        b.bass_attacks[32] = 2
        self.assertEqual(search(a, b)[0].beats, 32)
        b.loud[:32] = -16
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_pickup_projection_keeps_raw_vocal_veto(self):
        bound = pickup_bound(16, 8)
        self.assertEqual(bound[0], 0)
        self.assertEqual(bound[-1], 4)
        self.assertTrue(np.all(np.diff(bound) >= 0))
        a, b = pair()
        a.vocal[48:80] = -24
        b.vocal[:32] = -22
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_repeated_early_attacks_and_vocal_guard(self):
        a = np.zeros((16, 96))
        b = np.zeros_like(a)
        a[1::4, 0] = 2
        b[::4, 84] = 2  # 62.5 ms ahead at 120 BPM.
        vocal = np.full(16, -60.0)
        plan = plan_pickup(a, b, 0.5, vocal)
        self.assertEqual(plan, Pickup(8, (0.875, 4.875, 8.875, 12.875)))
        vocal[2] = -16
        self.assertEqual(plan_pickup(a, b, 0.5, vocal).hold_beats, 0)
        vocal[2] = -60
        vocal[8] = -30
        self.assertEqual(plan_pickup(a, b, 0.5, vocal).hold_beats, 0)
        self.assertIsNone(plan_pickup(a + b, b, 0.5, vocal))
        b[8:] = 0
        self.assertIsNone(plan_pickup(a, b, 0.5, vocal))

    def test_short_pickup_leaves_later_lead_untouched(self):
        beat = np.array([0.0, 4.875, 8.0, 10.0, 12.875, 15.0, 16.0])
        backing = np.full((len(beat), 2), 0.3, dtype="f")
        mix = backing + 0.2
        processed, stem = shape_pickup(mix, backing, beat, 0.5, Pickup(8, (4.875, 12.875)))
        np.testing.assert_array_equal(processed[:3], 0)
        np.testing.assert_allclose(processed[3:] - stem[3:], 0.2, atol=1e-6)
        np.testing.assert_allclose(stem[4], 0.12 * backing[4], atol=1e-6)
        np.testing.assert_allclose(processed[-2:], mix[-2:])

    def test_structural_boundary_in_original_time(self):
        _, b = pair()
        b.offset = 24
        b.vocal[32:] = -17
        intro, lead = sections(b)
        self.assertEqual((intro.kind, lead.kind), ("quiet", "vocal"))
        self.assertAlmostEqual(lead.start_s, 40.2)
        self.assertAlmostEqual(intro.end_s, lead.start_s)
        self.assertGreater(lead.boundary, 0.7)

    def test_vocal_can_follow_an_already_loud_build(self):
        a, b = pair()
        b.loud[16:] = -12
        b.vocal[32:] = -18
        choices = search(a, b)
        self.assertTrue(any(c.beats == 32 for c in choices))
        b.vocal[34:] = -60
        self.assertFalse(any(c.beats == 32 for c in search(a, b)))

    def test_alternating_accents_require_both_eight_beat_windows(self):
        a, b = pair()
        x = np.zeros((84, 64))
        x[::2, 8:12] = 1
        a.transients = x
        b.transients = x.copy()
        self.assertEqual(accent_shift(a, b, 80, 32), 0)
        b.transients = np.roll(x, 1, axis=0)
        self.assertEqual(accent_shift(a, b, 80, 32), 1)
        plan = search(a, b)[0]
        self.assertEqual(plan.accent_shift_beats, 1)
        self.assertAlmostEqual(plan.switch, a.beats[81])
        a.vocal[81] = -15
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.transients[16:24] = a.transients[16:24]
        self.assertEqual(accent_shift(a, b, 80, 32), 0)
        self.assertEqual(accent_shift(a, b, 80, 8), 0)

    def test_singing_over_build_selects_vocal_sweep(self):
        a, b = pair()
        a.vocal[48:80] = -17
        b.loud[16:32] = -16
        b.vocal[32:] = -18
        self.assertEqual(search(a, b)[0].strategy, "vocal_sweep")
        b.loud[:16] = -16
        self.assertEqual(search(a, b)[0].strategy, "vocal")

    def test_soft_line_sweep_needs_audible_expansion_in_both_bands(self):
        a, b = pair()
        a.loud[:80] = -23
        a.vocal[:80] = -25
        b.loud[:32] = -17
        a.stereo = np.tile([0.01, 0.01, 0.008], (84, 6, 1))
        b.stereo = np.tile([0.01, 0.01, 0.003], (84, 6, 1))
        plan = search(a, b)[0]
        self.assertEqual(plan.strategy, "vocal_sweep")
        self.assertEqual(plan.vocal_space_db, 5)
        b.stereo[:, 3] = a.stereo[:, 3]
        self.assertEqual(search(a, b)[0].strategy, "vocal")
        b.stereo[:, 3] = [1e-9, 1e-9, 0]
        self.assertEqual(search(a, b)[0].strategy, "vocal")

    def test_dark_intro_opens_midrange_early_without_early_bass(self):
        t = np.arange(RATE // 2) / RATE
        x = np.sin(2 * np.pi * t[:, None] * [100, 1800]).astype("f")
        when = np.full(len(t), 0.6)
        opts = dict(vocal_sweep=True, space_db=5)
        regular = sweep_mix(x, x, when, True, 0, **opts)
        early = sweep_mix(x, x, when, True, 0, dark_intro=True, **opts)
        self.assertGreater(early[2048:-2048, 1].std(), 2 * regular[2048:-2048, 1].std())
        self.assertLess(early[2048:-2048, 0].std(), 0.001)
        for incoming in (True, False):
            end = np.full(len(t), float(incoming))
            dry = sweep_mix(x, x * 0.5, end, incoming, 0, dark_intro=True, **opts)
            np.testing.assert_allclose(dry, x, atol=1e-5)

    def test_major_minor_rotation_and_uncertainty(self):
        major = np.array([6, 2, 3.5, 2, 4.5, 4, 2.5, 5, 2.5, 3.5, 2.3, 3])
        minor = np.array([6, 2.5, 3.5, 5.5, 2.6, 3.5, 2.5, 4.8, 4, 2.7, 3.4, 3.2])
        for i in range(12):
            self.assertEqual(key(np.roll(major, i)[None, :]), i)
            self.assertEqual(key(np.roll(minor, i)[None, :]), 12 + i)
        for x in (np.zeros((8, 12)), np.ones((8, 12)), np.eye(12)[:1].repeat(8, axis=0)):
            self.assertIsNone(key(x))
            self.assertEqual(chords(x), [None] * 4)
            self.assertEqual(tonality(x, x).adjustment, 0)

    def test_sustained_clashing_chords_even_with_common_pitch(self):
        a, b = pair()
        a.pitches[:] = 0
        b.pitches[:] = 0
        a.pitches[:, [0, 4, 7]] = 1 / np.sqrt(3)
        b.pitches[:, [1, 4, 8]] = 1 / np.sqrt(3)
        self.assertGreater(a.pitches[0] @ b.pitches[0], 0.18)
        self.assertEqual(tonality(a.pitches, b.pitches).conflicting_beats, len(a.pitches))
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))
        b.pitches[:] = a.pitches
        plan = search(a, b)[0]
        self.assertEqual(plan.tonality.compared_beats, 32)
        self.assertEqual(plan.tonality.conflicting_beats, 0)

    def test_strategies_respect_vocal_and_pickup(self):
        a, b = pair()
        self.assertEqual(search(a, b)[0].strategy, "balanced")
        b.loud[:32] = -16
        self.assertEqual(search(a, b)[0].strategy, "sweep")
        a.vocal[52:70] = -15
        plan = search(a, b)[0]
        self.assertEqual(resolve_strategy(plan, None), "vocal")
        self.assertEqual(resolve_strategy(plan, True), "sweep")
        self.assertEqual(resolve_strategy(plan, False), "balanced")


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class DynamicsTests(unittest.TestCase):
    def test_vocal_sweep_softens_presence_without_losing_bass(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * t[:, None] * [80, 2200]).astype("f")
        backing = x.copy()
        backing[:, 1] = 0
        when = np.full(RATE, 0.8)
        regular = sweep_mix(x, backing, when, False, 0)
        softened = sweep_mix(x, backing, when, False, 0, vocal_sweep=True)
        core = slice(2048, -2048)
        ratio = softened[core].std(axis=0) / regular[core].std(axis=0)
        self.assertGreater(ratio[0], 0.99)
        self.assertLess(ratio[1], 0.5)
        incoming = sweep_mix(x, x, when, True, 9, vocal_sweep=True)
        np.testing.assert_allclose(incoming, sweep_mix(x, x, when, True, 0), atol=1e-6)

    def test_ducking_preserves_bass_and_endpoints(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * t[:, None] * [80, 1200]).astype("f")
        active = voice_activity(x, np.zeros_like(x), 8)
        silent = voice_activity(x, x, 8)
        np.testing.assert_array_equal(duck_backing(x, t, silent), x)
        y = duck_backing(x, t, active)
        region = slice(21000, 23000)
        ratio = y[region].std(axis=0) / x[region].std(axis=0)
        self.assertGreater(ratio[0], 0.99)
        self.assertAlmostEqual(20 * np.log10(ratio[1]), -2, delta=0.08)
        np.testing.assert_allclose(y[[0, -1]], x[[0, -1]], atol=1e-6)

    def test_flat_mix_and_single_dips_need_no_correction(self):
        source = np.full(16, -16.0)
        mix = source + 1
        mix[7] -= 16
        np.testing.assert_array_equal(corrections(source, source, mix), 0)
        mix[:] = -23
        source[7] = -32
        result = corrections(source, source, mix)
        self.assertEqual(result[7], 0)
        self.assertEqual(result[0], 0)
        self.assertTrue(np.all(result[-2:] == 0))
        self.assertLessEqual(abs(result).max(), 1.5 + 1e-9)

    def test_balance_is_bounded_and_linked_across_channels(self):
        edges = np.arange(17) * 100
        x = np.tile([0.1, -0.04], (1600, 1))
        for gain in (0.5, 2.0):
            y = x * gain
            initial = y.copy()
            corrections_db = balance(y, edges, (x, edges), (x, edges), 1)
            self.assertLess(abs(y[800, 0] - x[800, 0]), abs(initial[800, 0] - x[800, 0]))
            self.assertLessEqual(max(map(abs, corrections_db)), 1.50001)
            np.testing.assert_allclose(y[:, 0], -2.5 * y[:, 1])
            np.testing.assert_array_equal(y[[0, -1]], initial[[0, -1]])
