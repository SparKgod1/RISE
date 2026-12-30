"""Small, CPU-only checks for the Pelican dashboard."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deploy.pelican_loss import parse, poll


class LossTest(unittest.TestCase):
    early = "[12-30 15:40:59|INFO|iter_speed.py:57] Iteration 1: Hit counter: 1/10 | Loss: 0.0903 | Time: 87.63s"
    late = "[12-30 16:05:14|INFO|iter_speed.py:86] 1000 : iter_speed 2.76 seconds per iteration | Loss: 0.0202"

    def test_formats(self):
        self.assertEqual(parse(self.early), dict(step=1, time="12-30 15:40:59", loss=.0903, seconds=87.63))
        self.assertEqual(parse(self.late), dict(step=1000, time="12-30 16:05:14", loss=.0202, seconds=2.76))
        self.assertIsNone(parse(self.late.replace("0.0202", "nan"))["loss"])
        self.assertIsNone(parse("[INFO] no training metrics"))

    @patch("deploy.pelican_loss.read")
    def test_split_record_and_checkpoint(self, read):
        parts = [self.early + "\n" + self.late[:34], self.late[34:] + "\n"]
        read.side_effect = [
            dict(content=parts[0], bytesRead=len(parts[0]), nextOffset=len(parts[0]), eof=False, mtimeNs=1),
            dict(content=parts[1], bytesRead=len(parts[1]), nextOffset=sum(map(len, parts)), eof=True, mtimeNs=2),
            dict(content="iter_000001000\n"),
        ]
        state = {}
        with patch("deploy.pelican_loss.time.sleep", side_effect=AssertionError):
            poll(SimpleNamespace(run=Path("run"), total=1000, interval=1000), state)
        self.assertEqual([p["step"] for p in state["points"]], [1, 1000])
        self.assertEqual(read.call_args_list[1].args[-1], len(parts[0]))
        self.assertEqual(state["saved"], 1000)


if __name__ == "__main__":
    unittest.main()
