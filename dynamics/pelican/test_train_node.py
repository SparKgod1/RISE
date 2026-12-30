"""Filesystem and CLI checks for in-container Pelican training. Never start a trainer."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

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

    def test_existing_dcp_is_only_used_for_initialization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            init = root / "init/iter_000000000"
            for file in ("pel/finetune.sh", "pel/scripts/convert_pt_to_dcp.py", "vae",
                         "reason/tokenizer.json", "reason/model.safetensors.index.json",
                         "init/iter_000000000/model/.metadata"):
                path = root / file
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text('{"weight_map": {}}')
            args = ["train_node.py", "--pelican", str(root / "pel"), "--data", str(root / "data/list"),
                    "--init-dcp", str(init), "--vae", str(root / "vae"), "--reason", str(root / "reason"),
                    "--output", str(root / "output"), "--steps", "4"]
            with patch("sys.argv", args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train_node.main()  # Missing shards.
                self.assertFalse((root / "output").exists())
                (init / "model/__0_0.distcp").write_bytes(b"test")
                torch = Mock()
                torch.cuda.device_count.return_value = 8
                with patch("builtins.print"), patch.dict("sys.modules", torch=torch), \
                        patch.object(train_node, "validate_manifest", return_value=15), \
                        patch.object(train_node, "convert_ema") as convert, \
                        patch.object(train_node.subprocess, "Popen") as launch, \
                        patch.object(train_node, "check_checkpoint") as check:
                    launch.return_value.__enter__.return_value.wait.return_value = 0
                    train_node.main()
                    convert.assert_not_called()
                    self.assertEqual(launch.call_args.kwargs["env"]["INIT_CKPT"], str(init))
                    check.assert_called_once_with(root / "output", 4)
