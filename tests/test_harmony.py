"""Regression coverage for the source-only harmony checks and phrase handoff."""
import unittest

import numpy as np

from planner import ChangeTrack
from test_mix import MIX, pair

if MIX:
    from decision import search, texture_mismatch
    from musical import fifths, stereo_pitches, tonality
    from render import resolve_strategy
    from separation import RATE
    from sweep import instrumental_handoff, rhythm_bridge_mix


def triad(root, beats=32):
    x = np.zeros((beats, 12))
    x[:, (np.array([0, 4, 7]) + root) % 12] = 1 / np.sqrt(3)
    return x


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class HarmonyTests(unittest.TestCase):
    def test_relative_and_neighbor_keys(self):
        self.assertEqual(fifths(0, 12 + 9), 0)
        self.assertEqual(fifths(0, 7), 1)
        self.assertEqual(fifths(5, 0), 1)
        self.assertEqual(fifths(0, 6), 6)
        self.assertIsNone(fifths(None, 2))

    def test_wide_note_survives_channel_cancellation(self):
        t = np.arange(2 * RATE) / RATE
        left = np.sin(2 * np.pi * 440 * t).astype("f")
        x = np.column_stack((left, -left))
        times = np.arange(5) * (RATE // 2)
        profile = stereo_pitches(x, times, RATE)
        np.testing.assert_array_equal(profile.argmax(1), [9] * 4)
        np.testing.assert_array_equal(stereo_pitches(x * 0, times, RATE), 0)

    def test_unsupported_or_flat_chroma_cannot_win_either_priority(self):
        a, b = pair()
        for background in (0, 1):
            b.mix_pitches = np.full_like(b.pitches, background)
            for priority in ("best", "end"):
                self.assertEqual(search(a, b, priority=priority), ChangeTrack("no_candidate"))

    def test_sparse_conflict_is_not_diluted_by_unknown_chords(self):
        x = np.tile(np.eye(12)[0], (32, 1))
        y = x.copy()
        x[:2] = triad(0, 2)
        y[:2] = triad(1, 2)
        for a, b in [(x, y), (y, x)]:
            t = tonality(a, b)
            self.assertEqual((t.compared_beats, t.conflicting_beats), (2, 2))
            self.assertLessEqual(t.adjustment, -10)
            self.assertFalse(t.can_layer(32))
        # The full mix and backing can disagree. Neither can erase a collision.
        for a, b, c, d in [(x, y, x, x), (x, x, x, y)]:
            t = tonality(a, b, mix_a=c, mix_b=d)
            self.assertEqual((t.compared_beats, t.conflicting_beats), (2, 2))
            self.assertFalse(t.can_layer(32))

    def test_exposed_semitone_clash_with_no_identifiable_triads(self):
        a = np.tile(np.eye(12)[0], (32, 1))
        b = a.copy()
        b[2:4] = np.eye(12)[1]
        evidence = tonality(a, b)
        self.assertEqual(evidence.compared_beats, 0)
        self.assertEqual(evidence.exposed_clash_beats, 2)
        self.assertGreater(evidence.agreement, 0.9)
        self.assertFalse(evidence.can_layer(32))

    def test_weak_final_bar_or_distant_arrival_vetoes_a_close_average(self):
        a = triad(0)
        b = a.copy()
        b[-4:] = 1
        t = tonality(a, b)
        self.assertGreater(t.agreement, 0.9)
        self.assertEqual(t.weakest_bar, 0)
        self.assertFalse(t.can_layer(32))
        self.assertFalse(tonality(a, a, arrival=triad(6, 8)).can_layer(32))
        self.assertTrue(tonality(a, a, arrival=a[:8]).can_layer(32))

    def test_reject_interleaved_syllables_with_no_simultaneous_peaks(self):
        a, b = pair()
        a.vocal[72:80:2] = -15
        b.vocal[25:32:2] = -15
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_style_requires_both_bass_and_upper_band_change(self):
        a, b = pair()
        for e in (a, b):
            e.stereo = np.full((84, 6, 3), 1e-4)
            e.stereo[:, 0] = 0.1
            e.bass_sustain = e.loud - 14
        b.stereo[:, 3:5] *= 4
        self.assertFalse(texture_mismatch(a, b))
        b.bass_sustain += 6
        for x, y in ((a, b), (b, a)):
            for priority in ("best", "end"):
                self.assertEqual(search(x, y, priority=priority), ChangeTrack("style_mismatch"))
        b.stereo[:, 3:5] /= 4
        self.assertFalse(texture_mismatch(a, b))
        b.bass_sustain -= 6
        # An overall mastering gain must leave the balance unchanged.
        b.stereo *= 10
        b.loud += 10
        b.bass_sustain += 10
        self.assertFalse(texture_mismatch(a, b))

    def test_tail_cannot_supply_an_exit_even_with_a_second_level_drop(self):
        a, b = pair()
        a.loud[60:80] = -33
        a.attacks[60:] = 0.2
        for priority in ("end", "best"):
            choices = search(a, b, priority=priority)
            self.assertTrue(all(c.switch <= a.beats[60] for c in choices))

    def test_final_line_allows_one_bar_of_instrumental_release(self):
        a, b = pair()
        a.loud[60:80] = -33
        a.attacks[60:] = 0.2
        a.vocal[52:60] = -18
        a.pitches[60:] = 0
        b.loud[:32] = -21
        b.vocal[32:40] = -18

        def releases():
            options = search(a, b)
            if isinstance(options, ChangeTrack):
                self.assertEqual(options.reason, "no_candidate")
                return []
            return [c for c in options if c.switch > a.beats[60]]

        options = releases()
        self.assertTrue(options)
        for c in options:
            self.assertEqual(c.strategy, "vocal")
            self.assertAlmostEqual(c.switch, a.beats[64])
            self.assertLessEqual(c.a_start, a.beats[48])
            self.assertEqual(c.tonality.supported_beats, c.beats - 4)
        b.vocal[27] = -18
        self.assertFalse(releases())
        b.vocal[27] = -60
        b.loud[24:28] = -42
        self.assertFalse(releases())

    def test_final_bar_confirms_a_changing_phrase_with_ambiguous_tonic(self):
        a = np.vstack([triad(5, 8), triad(0, 4)])
        b = a.copy()
        b[:8, 9] += 2.5
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        t = tonality(a, b)
        self.assertIsNone(t.fifths_distance)
        self.assertFalse(t.can_layer(12))
        self.assertTrue(t.can_resolve(a, b))
        self.assertFalse(tonality(a, b, arrival=triad(6, 8)).can_resolve(a, b))

    def test_final_bar_cannot_override_a_live_chord_conflict(self):
        a, b = triad(0, 12), triad(0, 12)
        b[2:4] = triad(1, 2)
        self.assertFalse(tonality(a, b).can_resolve(a, b))

    def test_abrupt_drum_loss_rules_out_short_overlaps(self):
        a, b = pair()
        a.stereo = np.full((84, 6, 3), 0.001)
        b.stereo = a.stereo.copy()
        a.attacks[72:80] = 1.6
        b.stereo[32:40, 4] = 1e-6
        b.attacks[33:40] = 0.2
        self.assertNotIn(8, {c.beats for c in search(a, b)})
        self.assertIn(32, {c.beats for c in search(a, b)})

    def test_rhythm_bridge_needs_a_vocal_rest_and_cannot_be_overridden(self):
        a, b = pair()
        a.mix_pitches = triad(0, 84)
        b.mix_pitches = triad(0, 84)
        b.mix_pitches[24:28] = 1
        result = search(a, b)
        self.assertTrue(all(p.beats <= 16 for p in result))
        self.assertTrue(all(p.strategy == "rhythm_bridge" for p in result))
        for flag in (True, False, None):
            self.assertEqual(resolve_strategy(result[0], flag), "rhythm_bridge")
        a.vocal[79] = -19
        self.assertEqual(search(a, b), ChangeTrack("no_candidate"))

    def test_instrumental_handoff_transfers_the_treble_first(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * t[:, None] * [90, 7000]).astype("f")
        y = instrumental_handoff(x, x, t, True, 0)
        middle = y[19000:22000].std(0)
        self.assertGreater(middle[1], 0.20)
        self.assertLess(middle[0], 0.01)
        np.testing.assert_allclose(y[-500:], x[-500:], atol=1e-6)

    def test_bridge_suppresses_early_sustained_pitch_and_restores_dry_downbeat(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * t[:, None] * [220, 440]).astype("f")
        y = rhythm_bridge_mix(x, x, t, True, 0)
        self.assertLess(y[:RATE // 2].std(), 0.001)
        np.testing.assert_allclose(y[-500:], x[-500:], atol=1e-6)
        z = rhythm_bridge_mix(x, x, t, False, 0)
        np.testing.assert_allclose(z[:500], x[:500], atol=1e-6)
        np.testing.assert_allclose(z[-500:], 0, atol=1e-6)
