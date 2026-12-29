"""CPU regression tests. Set RISE_G2_TEST_SAMPLE=1 for the real G2 environment."""

import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from openpi_value.shared.normalize import NormStats
from pelican.online import NAMES
from rlinf.models.embodiment.modules.pelican_rollout import advantages, rollout


class ColorVideo:
    def predict(self, views, poses, prompt, stride):
        self.poses = poses
        frames = np.empty((len(poses) - 1, 480, 640, 3), np.uint8)
        frames[:, :320] = (255, 0, 0)
        frames[:, 320:, :320] = (0, 255, 0)
        frames[:, 320:, 320:] = (0, 0, 255)
        return frames


class SequentialValue:
    def __init__(self):
        self.count = 0

    def predict_reward(self, inputs, prompts):
        start = self.count
        self.count += len(prompts)
        return np.arange(start, self.count) / 100


class PelicanRolloutTest(unittest.TestCase):
    def setUp(self):
        ones = np.ones(16, np.float32)
        stats = NormStats(mean=ones * 0, std=ones, q01=-ones, q99=ones)
        self.data = SimpleNamespace(is_g2=True, use_quantile_norm=True, norm_stats={"state": stats})
        self.obs = SimpleNamespace(
            state=torch.zeros(1, 32),
            image_original={key: torch.zeros(1, 3, 20, 32) for key in NAMES},
            images={key: torch.zeros(1, 3, 224, 224) for key in NAMES},
        )
        self.commands = torch.zeros(1, 50, 16)
        self.commands[0, :, 0] = torch.arange(50) / 100
        self.commands[0, -1, 14:] = torch.tensor([-1., 0.3])

    def test_timestamps_grippers_and_views(self):
        client = ColorVideo()
        result = rollout(client, SequentialValue(), self.obs, self.commands, self.data, "task")
        np.testing.assert_allclose(client.poses[1:, 0], np.arange(1, 50, 2) / 100)
        np.testing.assert_allclose(client.poses[-1, 14:], [-0.785, 0])
        np.testing.assert_allclose(result["next_state"][0, 14:], [-0.785, 0], atol=2e-6)
        self.assertEqual(result["pelican_values"].shape, (1, 26))
        self.assertEqual(result["rm_value"][:, ::2].count_nonzero(), 0)
        torch.testing.assert_close(result["rm_value"][0, 1::2], torch.arange(1, 26) / 100)
        self.assertAlmostEqual(result["conditional_advantage"].item(), 0.65, places=5)
        for channel, name in enumerate(("top", "left", "right")):
            rgb = result[f"next_{name}_pad"][0]
            torch.testing.assert_close(rgb[:, 112, 112], 2 * torch.eye(3)[channel] - 1)
            self.assertTrue((rgb[:, 0] == -1).all())

    def test_terminal_and_window_rewards(self):
        result = rollout(ColorVideo(), SequentialValue(), self.obs, self.commands,
                         self.data, "task", chunk_reward=True)
        self.assertEqual(result["rm_value"].count_nonzero(), 1)
        self.assertEqual(result["rm_value"][0, -1], 0.25)
        self.assertEqual(result["conditional_advantage"].item(), 1.)
        scores = torch.arange(7.).reshape(1, -1)
        self.assertEqual(advantages(scores, mode="v2", chunk_reward=False).item(), 3.5)

    def test_reject_invalid_inputs_and_scores(self):
        with self.assertRaises(ValueError):
            rollout(ColorVideo(), SequentialValue(), self.obs, self.commands[..., :14], self.data, "task")
        with self.assertRaises(ValueError):
            advantages(torch.tensor([[0., float("nan")]]), mode="v1", chunk_reward=False)
        with self.assertRaises(ValueError):
            rollout(ColorVideo(), SequentialValue(), self.obs, self.commands, self.data, "task", stride=4)

    @unittest.skipUnless(os.getenv("RISE_G2_TEST_SAMPLE") == "1", "requires a local G2 snapshot")
    def test_environment_advances_only_at_chunk_boundary(self):
        env = make_env()
        obs = env.step()[0]["lerobot_obs"]
        before = obs.state.clone()
        image = obs.images[NAMES[0]].clone()
        result = rollout(ColorVideo(), SequentialValue(), obs, self.commands, env.data_config, env.policy_prompt)
        for step in range(50):
            new, reward, *_ = env.step(self.commands[:, step], step, result, auto_reset=False)
            torch.testing.assert_close(reward, result["rm_value"][:, step])
            if step < 49:
                self.assertIs(new["lerobot_obs"], obs)
        following = new["lerobot_obs"]
        torch.testing.assert_close(obs.state, before)
        torch.testing.assert_close(obs.images[NAMES[0]], image)
        torch.testing.assert_close(following.state[:, :16], result["next_state"])
        self.assertEqual(following.state[:, 16:].count_nonzero(), 0)
        self.assertFalse(torch.equal(obs.tokenized_prompt, following.tokenized_prompt))
        torch.testing.assert_close(following.images[NAMES[0]], result["next_top_pad"])

    @unittest.skipUnless(os.getenv("RISE_G2_TEST_SOCKET"), "requires a running --cpu-probe service")
    @torch.inference_mode()
    def test_cpu_cycle_through_environment(self):
        from omegaconf import OmegaConf
        from infer_g2_pelican import probe_actor

        if torch.cuda.is_available():
            self.fail("Hide CUDA devices for this CPU-only integration check")
        torch.manual_seed(1)
        folder = Path(__file__).resolve().parent / "config"
        cfg = OmegaConf.merge(OmegaConf.load(folder / "rl_release.yaml"), OmegaConf.load(folder / "g2/pelican.yaml"))
        cfg.actor.model.openpi.reward_model_ckpt = None
        actor = probe_actor(cfg.actor.model, os.environ["RISE_G2_TEST_SOCKET"]).eval()
        env = make_env()
        from rlinf.data.io_struct import EnvOutput

        inputs = EnvOutput(simulator_type="roborl", obs=env.step()[0]).to_dict()["obs"]
        # Changing replay labels must leave the policy's sampled actions unchanged.
        torch.manual_seed(42)
        no_labels = dict(inputs, lerobot_gt_actions=torch.zeros_like(inputs["lerobot_gt_actions"]))
        reference, _ = actor.predict_action_batch(no_labels, mode="eval", need_infer=True)
        torch.manual_seed(42)
        actions, result = actor.predict_action_batch(inputs, mode="eval", need_infer=True, need_wm=True)
        np.testing.assert_allclose(actions, reference)
        self.assertEqual(result["pelican_values"].shape, (1, 26))
        following, rewards, *_ = env.chunk_step([(actions, result)])
        torch.testing.assert_close(rewards, result["rm_value"])
        torch.testing.assert_close(following["lerobot_obs"].state[:, :16], result["next_state"])
        for key, name in zip(NAMES, ("top", "left", "right"), strict=True):
            torch.testing.assert_close(following["lerobot_obs"].images[key], result[f"next_{name}_pad"])
        next_inputs = EnvOutput(simulator_type="roborl", obs=following).to_dict()["obs"]
        next_actions, _ = actor.predict_action_batch(next_inputs, mode="eval", need_infer=True)
        self.assertEqual(next_actions.shape, (1, 50, 16))
        self.assertTrue(np.isfinite(next_actions).all())


def make_env():
    # Load this single environment without starting or importing a Ray cluster.
    module = Path(__file__).resolve().parents[2] / "rlinf/envs/roborl/roborl_env_lerobot.py"
    env_class = runpy.run_path(str(module))["RoborlEnv"]
    cfg = SimpleNamespace(
        policy_config_name="G2_Policy_offline_release", seed=1, num_group=1, num_envs=1, group_size=1,
        ignore_terminations=False, auto_reset=False, wm_action_interval=2, chunk_size=50,
        use_rel_reward=False, train_mode="IL", offline_rl=True, reward_coef=1.,
        max_episode_steps=250, with_advantage_condition=True,
    )
    return env_class(cfg, 0, 1)


if __name__ == "__main__":
    unittest.main()
