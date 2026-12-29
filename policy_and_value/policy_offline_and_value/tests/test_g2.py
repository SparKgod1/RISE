"""CPU-only G2 data and policy I/O checks. Never instantiate a trainable model."""

import dataclasses
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from openpi_value import transforms
from openpi_value.policies import custom_agilex_policy, policy_config
from openpi_value.shared import g2, normalize
from openpi_value.training import config, data_loader
from scripts.compute_g2_norm_stats import compute, statistics


def stats_for(values):
    return normalize.NormStats(**{k: np.array(v) for k, v in statistics(values).items()})


def example_stats():
    steps = np.arange(50, dtype=np.float32)[:, None] / 100
    joints = np.arange(16, dtype=np.float32) / 20
    return {"state": stats_for(joints + steps), "actions": stats_for(joints - steps)}


def cameras():
    return {name: np.zeros((3, 8, 8), dtype=np.float32) for name in custom_agilex_policy.CustomAgilexInputs.EXPECTED_CAMERAS}


class G2Test(unittest.TestCase):
    def test_stationary_and_rare_motion(self):
        x = np.zeros((200, 16), dtype=np.float32)
        x[:, 14:] = -0.785
        x[-1, 14] = 0
        stats = g2.prepare_stats({k: stats_for(x) for k in g2.COLUMNS})
        normalized = transforms.Normalize(stats, use_quantiles=True)({"actions": x})["actions"]
        self.assertLess(np.abs(normalized[:, 15]).max(), 0.001)
        self.assertAlmostEqual(normalized[-1, 14], 1, places=4)
        self.assertLessEqual(np.abs(normalized).max(), 1.001)

    def test_bad_inputs_and_assets(self):
        for x in (np.zeros(14), np.zeros(28), np.zeros(32), np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                g2.joint16(x, "state")
        for invalid in (None, {}, {"state": example_stats()["state"]},
                        {k: stats_for(np.zeros((3, 32))) for k in g2.COLUMNS}):
            with self.assertRaises(ValueError):
                g2.prepare_stats(invalid)
        with self.assertRaises(ValueError):
            custom_agilex_policy.CustomAgilexOutputs(16)({"actions": np.zeros((50, 14))})

    def test_legacy(self):
        cfg = config.get_config("Policy_offline_release")
        self.assertFalse(cfg.data.base_config and cfg.data.base_config.is_g2)
        self.assertEqual(cfg.data.default_prompt, "fold the box.")
        self.assertNotIn("prompt", cfg.data.repack_transforms.inputs[0].structure)
        self.assertTrue(config.get_config("value_release").data.use_delta_joint_actions)
        data = custom_agilex_policy.CustomAgilexInputs(32)({"images": cameras(), "state": np.zeros(14)})
        self.assertEqual(data["state"].shape, (32,))
        out = custom_agilex_policy.CustomAgilexOutputs()({"actions": np.zeros((50, 32))})
        self.assertEqual(out["actions"].shape, (50, 14))

    @mock.patch("openpi_value.models.tokenizer.PaligemmaTokenizer")
    def test_policy_and_value(self, tokenizer):
        tokenizer.return_value.tokenize.return_value = (np.zeros(200), np.ones(200))
        for name in ("G2_Pi05_style_training", "G2_Policy_offline_release",
                     "G2_value_release", "G2_vis_value_release_joint_T"):
            with self.subTest(name=name):
                c = config.get_config(name)
                self.assertFalse(c.data.use_delta_joint_actions)
                self.assertEqual((c.model.action_horizon, c.model.action_dim), (50, 32))
                with mock.patch.object(type(c.data), "_load_norm_stats", return_value=example_stats()):
                    dc = c.data.create(c.assets_dirs, c.model)
                self.assertTrue(dc.use_quantile_norm)
                self.assertEqual(dc.asset_id, g2.ASSET_ID)
                state = np.arange(16, dtype=np.float32) / 20 + 0.1
                actions = np.tile(state - 0.4, (50, 1))
                raw = {"observation.state": state, "action": actions, "prompt": "stack bowls",
                       "action_advantage": np.array(-0.8), "frame_index": 0, "frame_index_progress": 0,
                       "episode_index": 1, "episode_length": 200, "is_failure_data": False}
                for cam, img in cameras().items():
                    raw["observation.images." + cam] = img
                    raw["fut_1_observation.images." + cam] = img + 1
                d = data_loader.transform_dataset([raw], dc)[0]
                self.assertEqual(d["state"].shape, (32,))
                self.assertEqual(d["actions"].shape, (50, 32))
                self.assertEqual(d["actions"].dtype, np.float32)
                np.testing.assert_array_equal(d["state"][16:], 0)
                np.testing.assert_array_equal(d["actions"][:, 16:], 0)
                self.assertEqual(tokenizer.return_value.tokenize.call_args.args[0], raw["prompt"])
                if c.model.with_value_head:
                    self.assertEqual(c.n_future, 1)
                    self.assertEqual(c.model.loss_action_weight, 0)
                    self.assertEqual(len(d["image"]), 6)
                    self.assertFalse(d["is_failure_data"])
                    self.assertIsNone(tokenizer.return_value.tokenize.call_args.args[1])
                else:
                    self.assertEqual(len(d["image"]), 3)
                    np.testing.assert_array_equal(tokenizer.return_value.tokenize.call_args.args[1], d["state"][:16])
                if name == "G2_Policy_offline_release":
                    self.assertLess(d["action_advantage_original"], 0)
                restored = transforms.Unnormalize(dc.norm_stats, use_quantiles=True)(d)
                decoded = transforms.compose(dc.data_transforms.outputs)(restored)["actions"]
                self.assertEqual(decoded.shape, (50, 16))
                np.testing.assert_allclose(restored["state"][:16], state, atol=1e-6)
                np.testing.assert_allclose(decoded, actions, atol=1e-6)

    @mock.patch("openpi_value.models.tokenizer.PaligemmaTokenizer")
    def test_checkpoint_inference(self, tokenizer):
        # Exercise actual inference transforms with a fixed sample, without loading a model.
        tokenizer.return_value.tokenize.return_value = (np.zeros(200, np.int32), np.ones(200, bool))
        cfg = config.get_config("G2_Policy_offline_release")
        fake = mock.Mock(cfg_scale=2.0, set_advantage=1.0)
        fake.to.return_value = fake
        fake.sample_actions.return_value = torch.zeros((1, 50, 32))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(type(cfg.model), "load_pytorch", return_value=fake):
            path = Path(tmp)
            (path / "model.safetensors").touch()
            stats = example_stats()
            normalize.save(path / "assets" / g2.ASSET_ID, stats)
            policy = policy_config.create_trained_policy(cfg, path, default_prompt="stack bowls", pytorch_device="cpu")
            out = policy.infer({"state": np.arange(16, dtype=np.float32) / 20, "images": cameras()})
            self.assertEqual(out["actions"].shape, (50, 16))
            np.testing.assert_allclose(out["actions"][0], stats["actions"].mean, atol=1e-6)
            calls = tokenizer.return_value.tokenize.call_args_list
            self.assertEqual(len(calls), 2)
            np.testing.assert_array_equal(calls[0].args[1], calls[1].args[1])
            self.assertEqual(calls[0].args[1].shape, (16,))


@unittest.skipUnless(os.getenv("RISE_G2_TEST_SAMPLE"), "requires a local joint16 snapshot and cached tokenizer")
class RealSampleTest(unittest.TestCase):
    def test_real_batches_and_terminal_padding(self):
        stats = compute(Path(os.environ["RISE_G2_DATASET"]))
        for name in ("G2_Policy_offline_release", "G2_value_release",
                     "G2_Pi05_style_training", "G2_vis_value_release_joint_T"):
            cfg = dataclasses.replace(config.get_config(name), batch_size=1, num_workers=0)
            loader = data_loader.create_data_loader(cfg, framework="pytorch", num_batches=1)
            dc = loader.data_config()
            obs, actions = next(iter(loader))
            self.assertEqual(tuple(actions.shape), (1, 50, 32))
            self.assertEqual(tuple(obs.state.shape), (1, 32))
            self.assertEqual(len(obs.images), 6 if cfg.model.with_value_head else 3)
            self.assertTrue(torch.all(actions[:, :, 16:] == 0))
            self.assertTrue(torch.all(obs.state[:, 16:] == 0))
            for key, fields in stats.items():
                for field, values in fields.items():
                    np.testing.assert_allclose(getattr(dc.norm_stats[key], field), values, atol=1e-6)
            if name == "G2_value_release":
                raw = data_loader.create_torch_dataset(dc, 50, cfg.model, config=cfg)
                last = raw[len(raw) - 1]
                normalized = data_loader.transform_dataset([last], dc)[0]
                restored = transforms.Unnormalize(dc.norm_stats, use_quantiles=True)(normalized)
                np.testing.assert_allclose(restored["actions"][:, :16], last["action"], atol=1e-6)
                np.testing.assert_allclose(restored["state"][:16], last["observation.state"], atol=1e-6)
                np.testing.assert_array_equal(last["action"][0], last["action"][-1])
                for camera in cameras():
                    key = "observation.images." + camera
                    np.testing.assert_array_equal(last[key], last["fut_1_" + key])


if __name__ == "__main__":
    unittest.main()
