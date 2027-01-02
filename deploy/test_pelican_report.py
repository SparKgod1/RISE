"""Tests for equal-view, equal-clip and recording-weighted summaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from deploy.pelican_report import VIEWS, render, summarize


def sample(domain, source, errors):
    result = {}
    for key, offset in (("Pretrained", 1), ("Step 10,000 EMA", 0), ("Repeat anchor", 2)):
        result[key] = {v: {"mae": error + offset, "mse": (error + offset)**2, "psnr_db": 20}
                       for v, error in zip(VIEWS, errors, strict=True)}
    return dict(domain=domain, source=source, scores=result, steps=[10000], seed=0, fps=7.5,
                frame_ids=list(range(0, 49, 4)), video="clip.mp4", uuid=domain + source)


class ReportTest(unittest.TestCase):
    def test_weighting(self):
        rows = [sample("real", "a", [1, 2, 3]), sample("real", "a", [2, 4, 6]),
                sample("real", "b", [9, 9, 9]), sample("sim", "c", [1, 3, 5])]
        report = {(r["domain"], r["view"], r["model"]): r for r in summarize(rows)}
        real = report["real", "all", "Step 10,000 EMA"]
        self.assertEqual(real["mae"], 5)
        self.assertEqual(real["recording_mae"], 6)
        self.assertEqual(real["wins_vs_Repeat anchor"], 3)
        self.assertEqual(report["sim", "cam_left_wrist", "Pretrained"]["mae"], 4)

    def test_offline_report(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            render(root, [sample("real", "a", [1, 2, 3]), sample("sim", "b", [3, 4, 5])])
            html = (root / "index.html").read_text()
            self.assertIn("clip.mp4", html)
            self.assertNotIn("/*REPORT_DATA*/", html)
            self.assertEqual(len((root / "per_view.csv").read_text().splitlines()), 19)
