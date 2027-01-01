"""Android reuses only separated waveforms, even across identical jobs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from test_mix import MIX, pair
from planner import ChangeTrack

if MIX:
    import motto_mix
    import soundfile as sf
    with patch.object(sys, "path", [str(Path(__file__).parents[1] / "android/app/src/main/python"), *sys.path]):
        import mobile


@unittest.skipUnless(MIX, "install requirements-mix.txt")
class TrackCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def load(self, inputs=(1, 2), priority="end", breeze=True, job="live", accept=False):
        live = self.root / job
        live.mkdir(exist_ok=True)
        for name, value in zip(("a", "b"), inputs):
            # Distinct halves also exercise switching a song from outgoing to incoming.
            audio = np.full((1024, 2), value / 8, dtype="f")
            audio[512:] *= -1
            sf.write(live / name, audio, 44100, format="WAV")
        self.bridge = Mock()
        outcome = motto_mix.search(*pair()) if accept else ChangeTrack("no_candidate")

        def render(a, b, left, right, plan, **kwargs):
            Path(kwargs["stream_path"]).write_bytes(bytes(128))
            return a[:16], dict(clip_start_s=0, clip_switch_s=0, resume_frame=16)

        with (
            patch.object(mobile, "MIN_TRACK_SECONDS", 0),
            patch.object(motto_mix, "MIN_TRACK_SECONDS", 0),
            patch.object(mobile, "cache_track", wraps=mobile.cache_track) as self.decode,
            patch.object(mobile, "separate", side_effect=lambda audio, *_: audio) as self.infer,
            patch.object(mobile, "backing", side_effect=lambda audio, *_: audio) as self.dsp,
            patch.object(motto_mix, "frame_moments") as self.spatial,
            patch.object(motto_mix, "describe", side_effect=pair()) as self.recognize,
            patch.object(motto_mix, "search", return_value=outcome) as self.search,
            patch.object(motto_mix, "render", side_effect=render) as self.render,
        ):
            info = json.loads(mobile.mix(str(live), self.bridge, breeze, priority))
        self.bridge.ready.assert_called_once_with(1024)
        self.bridge.completeA.assert_called_once_with(1024)
        self.assertNotIn("pairHit", info)
        self.assertNotIn("analysisHits", info)
        return info

    def assert_fresh(self):
        self.assertEqual(self.decode.call_count, 2)
        self.assertEqual(self.spatial.call_count, 2)
        self.assertEqual(self.recognize.call_count, 2)
        self.search.assert_called_once()

    def test_rejected_pair_rechecked_on_every_run_and_priority(self):
        self.assertEqual(self.load()["cacheHits"], [])
        self.assertEqual(self.infer.call_count, 2)
        for priority in ("end", "best"):
            self.assertEqual(self.load(priority=priority, job="live-next")["cacheHits"], [2, 3])
            self.assert_fresh()
            self.infer.assert_not_called()
            for part in (2, 3):
                self.assertIn(call(part, -1), self.bridge.progress.call_args_list)
        self.assertEqual({p.name for p in self.root.glob("mix-*")}, {"mix-stems"})

    def test_old_rejection_cannot_hide_success_or_reverse(self):
        self.assertIn("error", self.load())
        for _ in range(2):
            self.assertIn("cue", self.load(accept=True))
            self.assert_fresh()
            self.infer.assert_not_called()
            self.render.assert_called_once()
            self.bridge.cue.assert_called_once()
            self.assertTrue((self.root / "live/preview.flac").exists())
        self.assertIn("error", self.load())
        self.assert_fresh()
        self.bridge.cue.assert_not_called()
        for name in ("join.f32", "preview.flac"):
            self.assertFalse((self.root / "live" / name).exists())

    def test_changing_tracks_order_and_separator(self):
        self.load()
        self.assertEqual(self.load((1, 3))["cacheHits"], [2])
        self.assert_fresh()
        self.assertEqual(self.infer.call_count, 1)
        self.assertEqual(self.load((3, 1))["cacheHits"], [])
        self.assert_fresh()
        self.assertEqual(self.infer.call_count, 2)
        self.assertEqual(self.load(breeze=False)["cacheHits"], [])
        self.assertEqual(self.dsp.call_count, 2)
        self.assertEqual(self.load(breeze=False)["cacheHits"], [2, 3])
        self.dsp.assert_not_called()
        self.assert_fresh()
        self.assertEqual(self.load()["cacheHits"], [2, 3])

    def test_missing_stems_recomputed(self):
        self.load()
        for p in (self.root / "mix-stems").glob("*.stem"):
            p.unlink()
        self.assertEqual(self.load()["cacheHits"], [])
        self.assertEqual(self.infer.call_count, 2)
        self.assert_fresh()

    def test_duplicate_audio_still_rejected_before_separation(self):
        self.assertIn("相同", self.load((1, 1))["error"])
        self.infer.assert_not_called()
        self.search.assert_not_called()

    def test_accepted_plan_materializes_each_lazy_backing_once(self):
        a, b = pair()
        x = np.zeros((1024, 2), "f")
        loaders = {part: Mock(return_value=x[:512]) for part in (2, 3)}
        with patch.object(motto_mix, "MIN_TRACK_SECONDS", 0):
            plans = motto_mix.analyze(x, x, separate=lambda _, part: loaders[part],
                                      cache_analysis=lambda part, _: a if part == 2 else b)
        self.assertGreater(len(plans), 1)
        for loader in loaders.values():
            loader.assert_called_once_with()
        self.assertIs(plans[0][1], plans[1][1])
