import unittest

import numpy as np

from test_mix import MIX
from separation import RATE

if MIX:
    from dynamics import duck_backing, vocal_mask


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class SpaceTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(2 * RATE) / RATE
        self.zero = np.zeros((len(self.t), 2), dtype='f')

    def tone(self, hz, side=False):
        x = .18 * np.sin(2*np.pi*hz*self.t)
        return np.column_stack((x, -x if side else x)).astype('f')

    def test_mask_follows_voice_and_protects_noncompeting_bands(self):
        source = self.tone(1100)
        mask = vocal_mask(source, self.zero, 4)
        for hz in (90, 400, 1100, 3300, 7200):
            x = self.tone(hz)
            x.setflags(write=False)
            y = duck_backing(x, self.t/2, mask)
            core = slice(RATE-2048, RATE+2048)
            delta = 20*np.log10(y[core].std()/x[core].std())
            self.assertAlmostEqual(delta, -3 if hz == 1100 else 0, delta=.06)
            np.testing.assert_allclose(x[[0,-1]], y[[0,-1]], atol=1e-6)

    def test_center_and_side_are_independent(self):
        for side in (True, False):
            voice = self.tone(900, side)
            mask = vocal_mask(voice, self.zero, 4)
            self.assertGreater(mask[:, 1, int(side)].min(), .95)
            opposite = self.tone(900, not side)
            np.testing.assert_allclose(duck_backing(opposite, self.t/2, mask),
                                       opposite, atol=1e-6)

    def test_only_active_windows_reduce_the_backing(self):
        voice = self.tone(920)
        mask = vocal_mask(voice, voice, 4)
        np.testing.assert_array_equal(duck_backing(voice, self.t/2, mask), voice)
        lead = voice.copy()
        lead[:RATE] = 0
        mask = vocal_mask(lead, self.zero, 4)
        y = duck_backing(voice, self.t-.5, mask)
        dry = (self.t < .6) | (self.t >= 1.5)
        np.testing.assert_allclose(y[dry], voice[dry], atol=1e-6)
