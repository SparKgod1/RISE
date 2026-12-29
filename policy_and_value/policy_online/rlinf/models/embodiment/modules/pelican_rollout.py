"""Bridge a G2 action chunk to the isolated Pelican worker and RISE visual Value."""

from collections import deque

import torch
import torch.nn.functional as F
from openpi_client import image_tools
from openpi_value import transforms
from openpi_value.shared import g2
from pelican.online import NAMES, pose_sequence, split_views


def advantages(scores, *, mode, chunk_reward):
    """Scores include V(current), followed by exactly one score per prediction."""
    if scores.ndim != 2 or scores.shape[1] < 2 or not torch.isfinite(scores).all():
        raise ValueError("invalid Value scores")
    delta = scores[:, 1:] - scores[:, :1]
    if chunk_reward:
        return delta[:, -1:]
    if mode == "v1":
        return delta.mean(dim=1, keepdim=True)
    if mode == "v2":
        n = min(3, delta.shape[1])
        return scores[:, -n:].mean(1, keepdim=True) - scores[:, :n + 1].mean(1, keepdim=True)
    raise ValueError(f"unsupported RISE reward mode {mode}")


def score(value, prompt, images, state, batch_size):
    values = []
    for start in range(0, len(state), batch_size):
        batch = slice(start, start + batch_size)
        inputs = {"images": {k: x[batch] for k, x in images.items()}, "image_masks": {}, "state": state[batch]}
        values.extend(value.predict_reward(inputs, [prompt] * len(state[batch])))
    if len(values) != len(state):
        raise ValueError("Value output count does not match video timestamps")
    return torch.tensor(values, dtype=torch.float32)


@torch.inference_mode()
def rollout(client, value, obs, actions, data, prompt, *, stride=2, mode="v1", chunk_reward=False,
            scale=5.0, value_batch_size=4):
    """Inputs are OpenPI observations and *decoded* absolute commands in radians."""
    if not data.is_g2 or not data.use_quantile_norm:
        raise ValueError("Pelican requires a G2 Policy with joint16 quantile stats")
    if actions.ndim != 3 or actions.shape[0] != len(obs.state) or actions.shape[-1] != g2.DIM:
        raise ValueError("expected one decoded [T,16] action chunk per observation")
    if not len(actions) or value_batch_size < 1:
        raise ValueError("empty rollout batch")
    state_stats = {"state": data.norm_stats["state"]}
    physical = transforms.Unnormalize(state_stats, use_quantiles=True)(
        {"state": obs.state[:, :g2.DIM].float().cpu().numpy()}
    )["state"]
    normalize = transforms.Normalize(state_stats, use_quantiles=True)
    scores, final_states = [], []
    ends = {k: [] for k in ("top", "left", "right", "top_pad", "left_pad", "right_pad")}
    for i, command in enumerate(actions):
        poses = pose_sequence(physical[i], command.detach().cpu().numpy(), stride)
        views = []
        for key in NAMES:
            view = obs.image_original[key][i].float().cpu()
            if view.ndim != 3 or view.shape[0] != 3 or not torch.isfinite(view).all():
                raise ValueError(f"invalid current G2 image: {key}")
            views.append(((view.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy())

        frames = client.predict(views, poses, prompt, stride)
        if len(frames) != len(poses) - 1:
            raise ValueError("Pelican returned an unexpected frame count")
        images = {}
        for name, key, cell in zip(("top", "left", "right"), NAMES, split_views(frames), strict=True):
            h, w = views[len(images)].shape[:2]
            # Undo the mv_fill aspect change before applying the same black
            # letterbox as the offline Policy and Value input pipeline.
            raw = F.interpolate(torch.from_numpy(cell).permute(0, 3, 1, 2).float(),
                                size=(h, w), mode="bilinear", align_corners=False).round().byte()
            padded = image_tools.resize_with_pad(raw.permute(0, 2, 3, 1).numpy(), 224, 224)
            padded = torch.from_numpy(padded).permute(0, 3, 1, 2).float() / 127.5 - 1
            images[key] = torch.cat([obs.images[key][i:i + 1].float().cpu(), padded])
            ends[name].append(raw[-1].float() / 127.5 - 1)
            ends[name + "_pad"].append(padded[-1].clone())

        normalized = normalize({"state": poses})["state"]
        states = torch.from_numpy(transforms.pad_to_dim(normalized, obs.state.shape[-1]))
        scores.append(score(value, prompt, images, states, value_batch_size))
        final_states.append(states[-1, :g2.DIM])

    scores = torch.stack(scores)
    advantage = advantages(scores, mode=mode, chunk_reward=chunk_reward)
    result = {"next_" + key: torch.stack(values) for key, values in ends.items()}
    # No reward before the corresponding frame has been generated. Each frame
    # contributes once, at the end of its control interval.
    rewards = torch.zeros(len(actions), actions.shape[1])
    if chunk_reward:
        rewards[:, -1] = advantage[:, 0]
    else:
        rewards[:, stride - 1::stride] = scores[:, 1:] - scores[:, :1]
    result.update(
        rm_value=rewards, pelican_values=scores, next_state=torch.stack(final_states),
        conditional_advantage=(advantage * scale).clamp(-1, 1), history_obs=deque(),
    )
    return result


def advance(obs, result, data, prompt, with_advantage_condition=True):
    """Make the next policy input at a chunk boundary without mutating replay."""
    from dataclasses import replace
    from openpi_value.policies import g2_rollout

    state = torch.zeros_like(obs.state)
    state[:, :g2.DIM] = result["next_state"].to(state)
    images, originals = {}, {}
    for key, name in zip(NAMES, ("top", "left", "right"), strict=True):
        images[key] = result[f"next_{name}_pad"].to(obs.images[key])
        originals[key] = result[f"next_{name}"].to(obs.image_original[key])
    tokens = g2_rollout.tokenize_states(
        data, prompt, state, torch.ones(len(state)) if with_advantage_condition else None,
    )
    return replace(obs, state=state, images=images, image_original=originals,
                   noise=None, inferred_action=None, action_advantage_original=None, **tokens)
