import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

source = Path(__file__).parents[1] / "android/app/src/main/python/stem_cache.py"
spec = importlib.util.spec_from_file_location("stem_cache", source)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class StemCacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.edge = np.arange(800, dtype="f").reshape(-1, 2)
        self.run_separator = Mock(return_value=self.edge * 0.5)

    def get(self, engine="breeze", edge=None, **kwargs):
        return cache.cached_backing(
            self.root, self.edge if edge is None else edge, engine, self.run_separator, **kwargs
        )

    def test_reuse_is_by_samples_and_engine(self):
        backing, hit = self.get()
        self.assertFalse(hit)
        again, hit = self.get(edge=self.edge.copy())
        self.assertTrue(hit)
        self.assertFalse(again.flags.writeable)
        np.testing.assert_array_equal(backing, again)
        self.run_separator.assert_called_once()
        self.assertFalse(self.get("spatial")[1])
        changed = self.edge.copy()
        changed[-1, 1] = -1
        self.assertFalse(self.get(edge=changed)[1])
        self.assertTrue(self.get()[1])

    def test_cache_is_optional_and_bounded(self):
        limit = self.edge.nbytes + cache.HEADER
        self.assertFalse(self.get(limit=limit - 1)[1])
        self.assertFalse(self.get(limit=limit)[1])
        self.assertFalse(self.get("spatial", limit=limit)[1])
        self.assertEqual(len(list(self.root.glob("*.stem"))), 1)
        self.assertFalse(self.get(limit=limit)[1])
        self.root = next(self.root.glob("*.stem"))
        self.assertFalse(self.get()[1])

    def test_incomplete_and_corrupt_entries_recompute(self):
        self.get()
        file = next(self.root.glob("*.stem"))
        for broken in (bytes(file.stat().st_size), b"partial"):
            file.write_bytes(broken)
            self.assertFalse(self.get()[1])
            self.assertTrue(self.get()[1])

    def test_cancelled_inference_does_not_publish(self):
        self.run_separator.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.get()
        self.assertFalse(list(self.root.iterdir()))
