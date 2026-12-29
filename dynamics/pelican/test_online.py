"""CPU tests for causal motion, AR boundaries, layout and the private inference socket."""

from pathlib import Path
import sys
import tempfile
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pelican.online import pose_sequence, split_views, windows
from pelican.transport import Client, Server


class OnlineTest(unittest.TestCase):
    def test_only_anchor_and_commands(self):
        q = np.zeros(16)
        q[14:] = [-0.6, -0.5]
        u = np.zeros((50, 16))
        u[:, 3] = np.arange(1, 51)
        u[:, 14:] = [-1, 0.2]
        poses = pose_sequence(q, u, 2)
        np.testing.assert_array_equal(poses[:, 3], np.arange(0, 51, 2))
        np.testing.assert_allclose(poses[0], q)
        np.testing.assert_allclose(poses[-1, 14:], [-0.785, 0])
        np.testing.assert_allclose(u[0, 14:], [-1, 0.2])
        changed = u.copy()
        changed[10:] = 0
        np.testing.assert_array_equal(poses[:6], pose_sequence(q, changed, 2)[:6])

    def test_reject_misaligned(self):
        for targets, stride in ((np.zeros((49, 16)), 2), (np.zeros((50, 14)), 2),
                                (np.full((50, 16), np.nan), 2), (np.zeros((0, 16)), 1)):
            with self.assertRaises(ValueError):
                pose_sequence(np.zeros(16), targets, stride)

    def test_native_window_alignment(self):
        for n in (1, 12, 13, 24, 25, 50):
            kept = []
            for ids, valid in windows(n + 1):
                self.assertEqual(len(ids), 13)
                self.assertEqual(ids[0], len(kept))
                kept.extend(ids[1:valid + 1])
                np.testing.assert_array_equal(ids[valid:], ids[valid])
            self.assertEqual(kept, list(range(1, n + 1)))
        self.assertEqual([valid for _, valid in windows(26)], [12, 12, 1])

    def test_layout(self):
        rgb = np.zeros((2, 480, 640, 3), np.uint8)
        rgb[:, :320] = 21
        rgb[:, 320:, :320] = 61
        rgb[:, 320:, 320:] = 81
        for view, code in zip(split_views(rgb), (21, 61, 81), strict=True):
            np.testing.assert_array_equal(view, code)
        with self.assertRaises(ValueError):
            split_views(rgb[:, :, :300])

    def test_private_transport(self):
        class Echo:
            def predict(self, views, poses, prompt, stride):
                if prompt != "stack" or stride != 2 or poses.shape != (2, 16):
                    raise ValueError("invalid request")
                return views[0][None]

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.sock"
            with Server(path, Echo()) as server:
                thread = threading.Thread(target=server.handle_request, daemon=True)
                thread.start()
                img = np.ones((480, 640, 3), np.uint8)
                result = Client(path, timeout=5).predict([img] * 3, np.zeros((2, 16)), "stack", 2)
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
                np.testing.assert_array_equal(result, img[None])


if __name__ == "__main__":
    unittest.main()
