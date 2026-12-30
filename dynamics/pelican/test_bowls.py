"""Regression checks for split selection and cropped replay alignment."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pelican import bowl_inputs


class BowlTest(unittest.TestCase):
    @patch.object(bowl_inputs, "REAL", {"good": 1})
    def test_split_not_directory_order(self):
        train = dict(data_source="good", index=5, length=305, split="train",
                     parquet="/dataset/good/data/chunk-000/episode_000005.parquet")
        rows = [dict(train, split="validation"), dict(train, data_source="other"), train]
        self.assertEqual(bowl_inputs.select(rows), [dict(source="good", index=5, frames=305)])
        with self.assertRaises(ValueError):
            bowl_inputs.select(rows + [train])

    def test_cropped_replay(self):
        from pelican.prepare_bowls import replay
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "meta").mkdir()
            (root / "meta/episodes.jsonl").write_text(json.dumps(dict(length=3, start=67, end_exclusive=70)))
            dims = list(range(14))
            meta = dict(schema="rsi.state.v1", fps=30, count=4, command_indices=dims,
                        fields=dict(q=dict(initial=[0.0] * 14, dynamic=dims)), joints=dims)
            (root / "state.json").write_text(json.dumps(meta))
            q = np.arange(56).reshape(4, 14)
            np.savez(root / "dynamic.npz", q=q)
            ids = np.arange(67, 70)
            result = replay(root, q[:3], ids)
            np.testing.assert_array_equal(result[0], [0, 14, 28])
            with self.assertRaises(AssertionError):
                replay(root, q[1:], ids)
            with self.assertRaises(ValueError):
                replay(root, q[:3], ids + 1)

    def test_short_segment_is_audited(self):
        from pelican.prepare_bowls import convert
        with tempfile.TemporaryDirectory() as temp:
            result = convert((("example", 7, 5, None, None), None, Path(temp)))
            self.assertEqual(result["skipped"], "short")
            self.assertFalse(list(Path(temp).iterdir()))
