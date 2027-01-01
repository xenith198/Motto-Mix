import unittest
from dataclasses import replace

import numpy as np

from separation import RATE
from test_mix import MIX

if MIX:
    from decision import Choice
    from render import automation, bass_pickup_depth, transition, vocal_pickup
    from sweep import filter_move, soften_exit


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class VocalPickupTests(unittest.TestCase):
    def setUp(self):
        self.plan = Choice(0, 1, 0.5, 8, 120, 120, 80, 1, 0.65, 0, 5, "vocal")
        t = np.arange(6 * RATE) / RATE
        self.bass = np.sin(2 * np.pi * t[:, None] * [76, 76]).astype("f")
        self.vocal = np.sin(2 * np.pi * t[:, None] * [920, 920]).astype("f") * 0.16
        self.intro = self.bass[:4 * RATE] * 0.05
        self.drop = self.bass[:RATE] * 0.19

    def test_only_quiet_bass_pickups_with_room_for_a_release(self):
        active = np.ones(32)
        rest = np.zeros(32)
        def depth(plan=self.plan, intro=self.intro, after=self.drop, singer=rest):
            return bass_pickup_depth(plan, intro, after, self.drop, active, singer)
        self.assertEqual(depth(), 1)
        self.assertEqual(depth(plan=replace(self.plan, vocal_space_db=4)), 0)
        self.assertEqual(depth(plan=replace(self.plan, intro_lift_db=1)), 0)
        self.assertEqual(depth(intro=self.vocal[:4 * RATE]), 0)
        self.assertEqual(depth(intro=self.bass[:4 * RATE] * 0.17), 0)
        self.assertEqual(depth(after=self.drop + self.vocal[:RATE]), 0)
        self.assertEqual(depth(after=self.drop[:-1]), 0)
        self.assertEqual(depth(singer=active), 0)

    def test_trade_bass_while_preserving_the_singer(self):
        t = np.arange(4 * RATE) / (4 * RATE)
        core = slice(3 * RATE, int(3.4 * RATE))
        voice = self.vocal[:len(t)]
        stem = self.intro.copy()
        stem.setflags(write=False)
        def bus(source, incoming):
            return vocal_pickup(source, stem, t, incoming, 5, other_voice=np.zeros(32))
        outgoing = bus(stem, False)
        np.testing.assert_allclose((bus(stem + voice, False) - outgoing)[core], voice[core], atol=1e-6)
        self.assertLess(outgoing[core].std(), 0.1 * stem[core].std())
        self.assertGreater(bus(stem, True)[core].std(), stem[core].std())

    def test_gentle_sweep_preserves_body_and_limits_treble_cut(self):
        t = np.arange(RATE) / RATE
        signal = np.sin(2 * np.pi * t[:, None] * [920, 6500]).astype("f")
        filtered = filter_move(signal, t, False, gentle=True)
        np.testing.assert_allclose(filtered[:RATE // 5], signal[:RATE // 5], atol=1e-6)
        np.testing.assert_allclose(filtered[2048:-2048, 0], signal[2048:-2048, 0], atol=1e-6)
        ratios = []
        for pos in (0.48, 0.72, 0.92):
            core = slice(round(pos * RATE), round((pos + 0.03) * RATE))
            ratios.append(filtered[core, 1].std() / signal[core, 1].std())
        self.assertTrue(1 > ratios[0] > ratios[1] > ratios[2] >= 0.6)

    def test_gentle_sweep_only_changes_outgoing_vocal_path(self):
        t = np.arange(RATE) / RATE
        voice = np.sin(2 * np.pi * 6000 * t[:, None]).astype("f").repeat(2, axis=1)
        silent = np.zeros_like(voice)
        for incoming in (False, True):
            dry = automation(voice, silent, t, incoming, 0)
            vocal = automation(voice, silent, t, incoming, 0, other_voice=np.zeros(32))
            if incoming:
                np.testing.assert_array_equal(vocal, dry)
            else:
                core = slice(round(0.75 * RATE), round(0.80 * RATE))
                ratio = vocal[core].std() / dry[core].std()
                self.assertTrue(0.6 <= ratio <= 0.75)

    def test_exit_shelf_tracks_beats_and_preserves_the_voice_body(self):
        t = np.arange(4 * RATE) / RATE
        original = np.sin(2 * np.pi * t[:, None] * [920, 8500]).astype("f")
        ratios = []
        for beats in (8, 16, 32):
            # Unequal intervals exercise the shared tempo ramp.
            nodes = np.rint(RATE * (0.2 + 3.5 * np.linspace(0, 1, beats + 1)**1.1)).astype(int)
            audio = original.copy()
            soften_exit(audio, nodes)
            first = nodes[beats * 3 // 8]
            np.testing.assert_array_equal(audio[:first], original[:first])
            np.testing.assert_array_equal(audio[nodes[-1]:], original[nodes[-1]:])
            np.testing.assert_allclose(audio[:-RATE // 2, 0], original[:-RATE // 2, 0], atol=2e-6)
            late = slice(nodes[-1] - RATE // 3, nodes[-1] - RATE // 6)
            ratios.append(audio[late, 1].std() / original[late, 1].std())
        self.assertEqual(ratios[0], 1)
        self.assertTrue(0.25 < ratios[1] < 0.5)
        self.assertTrue(0.08 < ratios[2] < 0.22)

    def test_soft_solo_and_incoming_master_do_not_receive_the_shelf(self):
        from unittest.mock import patch

        plan = replace(self.plan, beats=16, bpm_a=165, bpm_b=165, a_start=0.1, b_start=0.1)
        stem = self.bass * 0.01
        source = stem + self.vocal
        with patch("sweep.soften_exit", wraps=soften_exit) as shelf:
            transition(source, stem, stem, stem, replace(plan, vocal_space_db=4))
            shelf.assert_not_called()
            _, incoming, before, after = transition(source, stem, stem, stem, plan)
            shelf.assert_called_once()
        with patch("sweep.soften_exit"):
            _, dry, start, resume = transition(source, stem, stem, stem, plan)
        np.testing.assert_array_equal(incoming, dry)
        self.assertEqual((before, after), (start, resume))

    def test_release_does_not_change_the_clock_or_repeat_a_downbeat(self):
        a = 0.05 * self.bass + 0.45 * self.vocal
        b = 0.05 * self.bass
        b[9 * RATE // 2:] *= 3.8
        xa, xb, start, resume = transition(a + self.vocal, b, a, b, self.plan)
        switch = round(self.plan.switch * RATE) - start
        self.assertEqual(resume - (len(xa) - switch), 9 * RATE // 2)
        self.assertEqual(len(xa), len(xb))
        self.assertGreater(xa[switch:switch + RATE // 4].std(), 1e-4)
        np.testing.assert_allclose(xa[0] + xb[0], (a + self.vocal)[start], atol=1e-6)
        np.testing.assert_allclose(xa[-1] + xb[-1], b[resume - 1], atol=1e-6)
        np.testing.assert_array_equal(xb[-1024:], b[resume - 1024:resume])
