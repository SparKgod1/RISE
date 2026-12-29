"""CPU-only smoke test inside the Pelican image. Never saves weights."""

import sys

import numpy as np
import torch

from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_episode_action import EpisodeActionDataset
from cosmos_predict2._src.predict2.action.networks.action_encoder import ActionEncoder
from cosmos_predict2.experiments.base.action_inject_moe_finetune import dataset_train, dataset_train_mv


def main(multi):
    np.random.seed(0)
    torch.manual_seed(0)
    config = dataset_train_mv if multi else dataset_train
    # The upstream reader retries a random episode on decode errors. A smoke
    # test must fail on the requested sample instead of silently replacing it.
    class StrictEpisode(EpisodeActionDataset):
        def __getitem__(self, index):
            if self.num_failed_loads:
                raise RuntimeError("Pelican failed to decode the first episode")
            return super().__getitem__(index)

    dataset = StrictEpisode(**{key: value for key, value in config.items() if key != '_target_'})
    sample = dataset[0]
    frames = 13 if multi else 93
    for key in ("video", "action_video"):
        if tuple(sample[key].shape) != (3, frames, 480, 640):
            raise ValueError(f"bad {key} shape: {sample[key].shape}")
    if tuple(sample["action"].shape) != (frames, 28):
        raise ValueError(f"bad action shape: {sample['action'].shape}")
    print(f"Pelican {dataset}: video + skeleton {list(sample['video'].shape)}, "
          f"action {list(sample['action'].shape)}", flush=True)

    # Memory-map the release and touch only the two encoder MLPs.
    source = torch.load("/model.pt", map_location="cpu", weights_only=True, mmap=True)
    prefix = "net.action_encoder."
    weights = {k[len(prefix):]: v for k, v in source.items() if k.startswith(prefix)}
    intermediate, dim = weights["state_encoder.0.weight"].shape
    hidden = weights["state_encoder.2.weight"].shape[0]
    encoder = ActionEncoder(dim, hidden, intermediate)
    encoder.load_state_dict(weights, strict=True)
    state = sample["action_state"].unsqueeze(0)
    delta = sample["action_delta"].unsqueeze(0)
    encoded = encoder(state, delta)
    if encoded.shape != (1, 1 + (frames - 1) // 4, hidden):
        raise ValueError(f"bad encoded shape: {encoded.shape}")
    # A local differentiability probe, not Pelican's full rectified-flow loss.
    probe = encoded.square().mean()
    probe.backward()
    norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(probe) or not norm.item() > 0:
        raise RuntimeError("non-finite probe or zero gradients")
    print(f"Pretrained ActionEncoder CPU backward OK: tokens={list(encoded.shape)}, "
          f"gradient_norm={norm.item():.6g}. No optimizer or checkpoint writes.")


if __name__ == "__main__":
    main(sys.argv[1] == "multi")
