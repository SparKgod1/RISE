"""Run one closed G2 inference cycle, without Ray, a training loop or robot I/O."""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import cv2
import jax
import numpy as np
from omegaconf import OmegaConf
import pyarrow.parquet as pq
import torch

from openpi_value import transforms
from openpi_value.models.model import Observation
from openpi_value.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi_value.policies import g2_rollout
from openpi_value.shared import g2
from openpi_value.training import config
from pelican.transport import Client
from rlinf.models import get_model
from rlinf.models.embodiment.modules.pelican_rollout import advance
from rlinf.models.embodiment.modules.reward_model import RewardModel
from rlinf.models.embodiment.openpi_action_model import OpenPi0Config, OpenPi0ForRLActionPrediction


def current_observation(data, episode, prompt):
    """Only request the first joint state and the three first RGB frames. No labels."""
    root = Path(data.repo_id)
    info = json.loads((root / "meta/info.json").read_text())
    g2.validate_info(info)
    if info["fps"] != 30 or not 0 <= episode < info["total_episodes"]:
        raise ValueError("Expected a valid episode in a 30 Hz G2 snapshot")
    index = dict(episode_index=episode, episode_chunk=episode // info["chunks_size"])
    table = pq.ParquetFile(root / info["data_path"].format(**index))
    row = next(table.iter_batches(batch_size=1, columns=["observation.state"])).to_pylist()[0]
    images = {}
    for name in ("top_head", "hand_left", "hand_right"):
        path = root / info["video_path"].format(video_key=f"observation.images.{name}", **index)
        reader = cv2.VideoCapture(str(path))
        try:
            ok, bgr = reader.read()
            if not ok:
                raise ValueError(f"No initial frame: {path}")
            images[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            reader.release()
    prepare = transforms.compose([
        *data.data_transforms.inputs, transforms.Normalize(data.norm_stats, use_quantiles=True),
        *data.model_transforms.inputs,
    ])
    sample = prepare(dict(images=images, state=np.asarray(row["observation.state"], np.float32),
                          prompt=prompt, action_advantage=torch.tensor(1.0)))
    return Observation.from_dict(jax.tree.map(lambda x: torch.as_tensor(np.asarray(x).copy())[None], sample))


def probe_actor(cfg, socket):
    """Small random OpenPI networks, with the production RLinf action and scoring paths."""
    tiny = dict(paligemma_variant="dummy", action_expert_variant="dummy", value_TD_learning=False,
                dtype="float32", apply_blur_visual_aug=False, apply_shape_visual_aug=False)
    opt = cfg.openpi
    c = config.get_config(opt.config_name)
    data = c.data.create(c.assets_dirs, c.model)
    prompt = g2_rollout.task_prompt(data.repo_id)
    policy_cfg = OpenPi0Config(**vars(c.model), default_prompt=prompt)
    policy_cfg.__dict__.update(dict(opt), **tiny, num_steps=2, num_steps_get_action=2, state_noise_snr=None)
    value_cfg = dataclasses.replace(config.get_config(opt.reward_model_config).model, **tiny)
    value = RewardModel(opt.reward_model_config, None, model=PI0Pytorch(value_cfg).eval())
    actor = OpenPi0ForRLActionPrediction(
        policy_cfg, pelican_client=Client(socket, probe=True), reward_model=value,
    )
    actor.setup_wrappers(g2_data=data, output_transforms=[
        *data.model_transforms.outputs, transforms.Unnormalize(data.norm_stats, use_quantiles=True),
        *data.data_transforms.outputs,
    ])
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default=os.environ.get("RISE_PELICAN_SOCKET"))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--cpu-probe", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not args.socket:
        parser.error("Set RISE_PELICAN_SOCKET or pass --socket")
    os.environ["RISE_PELICAN_SOCKET"] = args.socket
    folder = Path(__file__).resolve().parent / "config"
    cfg = OmegaConf.merge(OmegaConf.load(folder / "rl_release.yaml"), OmegaConf.load(folder / "g2/pelican.yaml"))
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    if args.cpu_probe:
        if torch.cuda.is_available():
            parser.error("Hide CUDA devices for --cpu-probe")
        cfg.actor.model.openpi.reward_model_ckpt = None
        actor = probe_actor(cfg.actor.model, args.socket)
    else:
        if not torch.cuda.is_available():
            parser.error("Full inference requires CUDA. Use --cpu-probe for the small CPU check.")
        actor = get_model(cfg.rollout.model_dir, cfg.actor.model)
    actor.eval()
    data, prompt = actor._g2_data, actor.config.default_prompt
    if data.norm_stats is None:
        raise ValueError("Set RISE_G2_ASSETS to the G2 normalization directory")
    obs = current_observation(data, args.episode, prompt)

    def predict(current, wm):
        # The offline actor expects an expert slot even in inference. Its eval_wm
        # ODE path samples from noise and never consumes these placeholder labels.
        placeholder = torch.zeros(1, actor.config.action_horizon, actor.config.action_dim)
        return actor.predict_action_batch(
            dict(lerobot_obs=current, lerobot_gt_actions=placeholder),
            mode="eval", compute_values=False, need_infer=True, need_wm=wm,
        )

    with torch.inference_mode():
        commands, prediction = predict(obs, True)
        following = advance(obs, prediction, data, prompt)
        next_commands, _ = predict(following, False)
    for chunk in (commands, next_commands):
        if chunk.shape != (1, 50, 16) or not np.isfinite(chunk).all():
            raise ValueError("Invalid G2 commands")
    print(json.dumps({
        "mode": "cpu-probe" if args.cpu_probe else "checkpoint",
        "episode": args.episode, "commands": list(commands.shape),
        "scores_including_anchor": list(prediction["pelican_values"].shape),
        "reward_steps": list(prediction["rm_value"].shape),
        "advantage": prediction["conditional_advantage"].item(),
        "next_commands": list(next_commands.shape),
    }))


if __name__ == "__main__":
    main()
