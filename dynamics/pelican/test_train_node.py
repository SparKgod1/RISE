"""Filesystem and CLI checks for in-container Pelican training. Never start a trainer."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train_node


class NodeTest(unittest.TestCase):
    def test_checkpoint_components(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            latest = root / "pelican_sim/finetune/g2-mv/checkpoints/iter_000000004"
            latest.mkdir(parents=True)
            (latest.parent / "latest_checkpoint.txt").write_text(latest.name + "\n")
            with self.assertRaises(ValueError):
                train_node.check_checkpoint(root, 5)
            for part in ("model", "optim", "scheduler", "trainer"):
                folder = latest / part
                folder.mkdir()
                (folder / ".metadata").write_bytes(b"header")
                with self.assertRaises(ValueError):
                    train_node.check_checkpoint(root, 4)
                (folder / "__0_0.distcp").write_bytes(b"shard")
            self.assertEqual(train_node.check_checkpoint(root, 4), latest)

    def test_no_implicit_training_or_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            args = ["train_node.py", "--data", "/data/episodes.jsonl", "--ema", "/ema.pt",
                    "--vae", "/vae", "--reason", "/reason", "--output", temp]
            for options in ([], ["--steps", "0"], ["--dry-run"], ["--steps", "4"]):
                with patch("sys.argv", args + options), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        train_node.main()
                    self.assertEqual(cm.exception.code, 2)
            self.assertEqual(list(Path(temp).iterdir()), [])
