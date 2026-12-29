"""G2 adapters for the single-task RISE rollout environment."""

import json
from pathlib import Path

import numpy as np
import torch

from openpi_value import transforms
from openpi_value.shared import g2


def task_prompt(repo_id):
    """The online actor and reward model share a single text prompt."""
    root = Path(repo_id)
    tasks = (root / "meta/tasks.jsonl").read_text().splitlines()
    if len(tasks) != 1:
        raise ValueError("G2 online rollouts require a single task per snapshot")
    return json.loads(tasks[0])["task"].split("@")[-1].strip()


def check_stats(data_config, checkpoint_stats):
    """The actor decodes with the checkpoint but the environment reads from the dataset."""
    stats = g2.prepare_stats(checkpoint_stats)
    if data_config.norm_stats is None:
        raise ValueError("Set RISE_G2_ASSETS to the actor's training statistics")
    for key in g2.COLUMNS:
        for field in ("q01", "q99"):
            if not np.array_equal(getattr(data_config.norm_stats[key], field), getattr(stats[key], field)):
                raise ValueError(f"G2 checkpoint and environment disagree on {key}.{field}")
    return stats


def target_as_state(decoded_actions, data_config):
    """Approximate the next pose with the last absolute target of the emitted chunk."""
    target = decoded_actions[:, -1].detach().cpu().numpy()
    state = g2.joint16(target, "last target")
    normalized = transforms.Normalize(data_config.norm_stats, use_quantiles=True)({"state": state})
    return torch.from_numpy(normalized["state"])


def tokenize_states(data_config, prompt, states, advantages=None):
    """Reuse normalized replay states, excluding the model padding from the text."""
    tokenize = next(t for t in data_config.model_transforms.inputs if isinstance(t, transforms.TokenizePrompt))
    if advantages is not None:
        advantages = advantages.detach().cpu().reshape(len(states))
    samples = []
    for i, state in enumerate(states[:, : g2.DIM].detach().cpu().numpy()):
        sample = {"prompt": prompt, "state": g2.joint16(state, "rollout state")}
        if advantages is not None:
            sample["action_advantage"] = advantages[i]
        samples.append(tokenize(sample))
    return {
        key: torch.as_tensor(np.stack([s[key] for s in samples]), device=states.device)
        if samples[0][key] is not None else None
        for key in ("tokenized_prompt", "tokenized_prompt_mask", "action_advantage")
    }


def replay_inputs(data_config, prompt, obs):
    """The offline RL replay buffer already contains model-space images and state."""
    state = obs["observation/state"]
    images = {
        "base_0_rgb": obs["observation/image_top_head"],
        "left_wrist_0_rgb": obs["observation/image_hand_left"],
        "right_wrist_0_rgb": obs["observation/image_hand_right"],
    }
    return {
        "image": images,
        "image_mask": {k: torch.ones(len(state), device=state.device, dtype=torch.bool) for k in images},
        "state": state,
        **tokenize_states(data_config, prompt, state, obs.get("action_advantage")),
    }
