"""Run with python3 -B -m unittest discover -s dynamics/pelican."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from g2 import to_pelican
import train


class G2Test(unittest.TestCase):
    def test_joint_order_and_open_direction(self):
        state = np.arange(16, dtype=np.float32)[None, :]
        state[0, 14:] = [-0.785, 0]
        x = to_pelican(state)
        self.assertEqual(x.shape, (1, 28))
        np.testing.assert_array_equal(x[:, :7], state[:, :7])
        np.testing.assert_array_equal(x[:, 14:21], state[:, 7:14])
        np.testing.assert_array_equal(x[:, [7, 21]], [[1, 0]])
        self.assertFalse(x[:, 8:14].any() or x[:, 22:].any())

    def test_wrong_layout_or_units(self):
        for bad in (np.zeros((2, 14)), np.ones((2, 16)), np.full((2, 16), np.nan)):
            with self.assertRaises(ValueError):
                to_pelican(bad)


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="world  model ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = self.root / "episodes.jsonl"
        (self.root / "train.py").touch()
        self.args = ["--models-dir", str(self.root), "--data", str(self.data)]
        for key in ("rgb", "skeleton"):
            (self.root / key).write_bytes(b"stub")
        video = {"rgb": str(self.root / "rgb"), "action_video": str(self.root / "skeleton")}
        np.save(self.root / "a.npy", np.zeros((93, 28)))
        self.row = dict(video, action=str(self.root / "a.npy"), frame_nums=93, lang="stack bowls",
                        views={key: video for key in train.WRISTS})
        self.data.write_text(json.dumps(self.row) + "\n")

    def test_missing_wrist_on_second_line(self):
        with self.data.open("a") as stream:
            stream.write(json.dumps(dict(self.row, views={})) + "\n")
        with self.assertRaisesRegex(ValueError, ":2:"):
            train.validate_manifest(self.data, True)
        self.assertEqual(train.validate_manifest(self.data, False), 2)

    def test_reject_bad_actions(self):
        for x in (np.zeros((92, 28)), np.zeros((93, 16)), np.full((93, 28), np.inf)):
            np.save(self.root / "a.npy", x)
            with self.assertRaisesRegex(ValueError, "expected finite"):
                train.validate_manifest(self.data, True)

    def test_cannot_use_rgb_as_skeleton(self):
        self.data.write_text(json.dumps(dict(self.row, action_video=self.row["rgb"])))
        with self.assertRaisesRegex(ValueError, "RGB"):
            train.validate_manifest(self.data, True)

    @patch("train.subprocess.call", return_value=17)
    def test_dispatch_and_exit_code(self, call):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(train.main(self.args + ["--steps", "8", "--nproc", "2"]), 17)
            cmd = call.call_args.args[0]
            self.assertEqual(cmd[1:], [str(self.root / "train.py"), "pelican-mv", "--nproc", "2",
                                       "--data", str(self.data), "--steps", "8"])
            train.main(self.args + ["--dry-run", "--single-view"])
            self.assertEqual(call.call_args.args[0][2], "pelican")
            self.assertNotIn("--steps", call.call_args.args[0])

    @patch("train.subprocess.call")
    def test_no_implicit_training(self, call):
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            for options in ([], ["--steps", "0"], ["--steps", "2", "--dry-run"],
                            ["--steps", "2", "--output", str(self.root / "out")]):
                with self.assertRaises(SystemExit):
                    train.main(self.args + options)
        call.assert_not_called()
