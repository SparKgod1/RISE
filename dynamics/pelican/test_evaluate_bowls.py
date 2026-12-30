"""CPU checks with synthetic records and pixels. No Cosmos model required."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pelican import evaluate_bowls as ev


class PairedClipsTest(unittest.TestCase):
    def test_cross_source_sibling_and_unidentified_recordings(self):
        def item(stamp):
            return {"source_segment": {"source_key": f"bow3/{stamp}"}, "length": 550}

        catalog = {("a", 1): item("20261123123001"), ("b", 4): item("20261123123001"),
                   ("b", 5): item("20261123123002"), ("c", 1): item("20261123123002")}
        self.assertEqual(list(ev.real_candidates(catalog, {("a", 1)}, 1)),
                         [(("b", 5), "20261123123002", 550)])
        with self.assertRaises(ValueError):
            list(ev.real_candidates(catalog, {("a", 1)}, 2))
        with self.assertRaises(ValueError):
            ev.recording({"source_directory": "missing"})

    def test_sim_groups_and_content_checks(self):
        train = {"mode": "simbc", "path": "simbc/group_00005/ep", "files": {}}
        snapshot = {"clips": [train]}
        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "group_00004/episode_0000").mkdir(parents=True)
            clip = root / "group_00006/episode_0000"
            (clip / "meta").mkdir(parents=True)
            (clip / "meta/episodes.jsonl").write_text('{"length": 201}')
            for f in ["dynamic.npz", "data/0/e.parquet", *(f"videos/0/{i}/e.mp4" for i in range(3))]:
                (clip / f).parent.mkdir(exist_ok=True, parents=True)
                (clip / f).write_bytes(f.encode())
            self.assertEqual(list(ev.sim_candidates(root, snapshot, 1)), [(6, clip, 201)])
            train["files"]["video"] = hashlib.sha256(b"videos/0/2/e.mp4").hexdigest()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(ev.sim_candidates(root, snapshot, 1))

    def test_window_and_rgb_anchor(self):
        actions = np.zeros((50, 28))
        actions[49, 0] = 2
        self.assertEqual(ev.frame_ids(actions, 4).tolist(), list(range(1, 50, 4)))
        with self.assertRaises(ValueError):
            ev.frame_ids(actions[:48], 4)
        video = ev.condition(np.full((480, 640, 3), 80, dtype=np.uint8))
        self.assertEqual(video[0].min(), 80)
        self.assertFalse(video[1:].any())

    def test_future_metrics_are_separate_per_view(self):
        truth = np.zeros((13, 480, 640, 3), dtype=np.uint8)
        predicted = truth.copy()
        predicted[0] = 255
        predicted[1:, 320:, 320:] = 10
        scores = ev.metrics(truth, predicted)
        self.assertEqual(scores["cam_high"]["mae"], 0)
        self.assertEqual(scores["cam_left_wrist"]["mae"], 0)
        self.assertEqual(scores["cam_right_wrist"]["mae"], 10)
        self.assertAlmostEqual(scores["cam_right_wrist"]["psnr_db"], 28.1308, places=4)


if __name__ == "__main__":
    unittest.main()
