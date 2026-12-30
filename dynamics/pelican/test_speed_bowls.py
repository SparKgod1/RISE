"""CPU-only checks for G2 throughput comparisons."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pelican import speed_bowls as speed


class BenchmarkTest(unittest.TestCase):
    def test_excludes_warmup_and_save_but_not_slow_updates(self):
        times = [100] * speed.WARM + [1] * (speed.MEASURE - 1) + [41, 90]
        lines = [f"Iteration {i}: Hit counter: {i}/200 | Loss: 0.123 | Time: {t}s"
                 for i, t in enumerate(times, 1)]
        log = "\n".join(lines)
        result = speed.summarize(log)
        self.assertEqual(result["mean_s"], 2.0)
        self.assertEqual(result["windows_per_s"], 4.0)
        for invalid in (log + "\n" + lines[-1], log.replace("0.123", "nan"),
                        log + "\ntotal failures: 1", "\n".join(lines[:-1])):
            with self.assertRaises(ValueError):
                speed.summarize(invalid)

    def test_profile_invariants(self):
        args = SimpleNamespace(scratch=Path("/scratch"), vae="/v", reason="/q", extra_python="/p")
        for profile in speed.PROFILES:
            for trial in (True, False):
                env = speed.environment(args, profile, "/data", "/init", "/new", trial)
                self.assertEqual(env["NPROC"], "8")
                self.assertEqual(env["MV_NUM_FRAMES"], "13")
                self.assertEqual(env["MV_STRIDES"], "1,2,4")
                self.assertEqual(env["MAX_ITER"], "49" if trial else "10000")
                self.assertEqual(env["SAVE_ITER"], "49" if trial else "1000")
                self.assertEqual(env["INIT_CKPT"], "/init")
                self.assertIn("model.config.fsdp_shard_size=8", env["EXTRA_ARGS"])
                self.assertEqual("sac_config.mode=none" in env["EXTRA_ARGS"], not profile.recompute)

    def test_cache_rewrites_only_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            source, local = Path(temp) / "shared", Path(temp) / "node"
            source.mkdir()
            np.save(source / "action.npy", np.zeros((15, 28)))
            def camera(name):
                streams = {}
                for kind in ("rgb", "action_video"):
                    p = source / (name + kind)
                    p.write_bytes(name.encode())
                    streams[kind] = str(p)
                return streams
            row = dict(**camera("high"), action=str(source / "action.npy"), lang="bowl", frame_nums=15,
                       views={k: camera(k) for k in ("cam_left_wrist", "cam_right_wrist")})
            manifest = source / "episodes.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            cached = speed.stage_data(manifest, local)
            self.assertEqual(json.loads(manifest.read_text()), row)
            self.assertEqual(json.loads(cached.read_text().replace(str(local), str(source))), row)
            with self.assertRaises(FileExistsError):
                speed.stage_data(manifest, local)
