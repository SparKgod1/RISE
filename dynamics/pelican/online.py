"""Causal G2 rollout. One Pelican mv_fill window contains one anchor and 12 predictions."""

import numpy as np

from .g2 import to_pelican

HEIGHT, WIDTH = 480, 640
WINDOW = 13
NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def pose_sequence(state, targets, stride):
    """The command at t is an absolute setpoint for t+1. No future observations."""
    q = np.asarray(state, dtype=np.float32)
    u = np.array(targets, dtype=np.float32, copy=True)
    if q.shape != (16,) or u.ndim != 2 or u.shape[1] != 16 or not np.isfinite(u).all():
        raise ValueError("expected current joint16 and finite [T,16] absolute commands")
    if stride not in (1, 2, 4) or not len(u) or len(u) > 50 or len(u) % stride:
        raise ValueError("need 1..50 commands divisible by a trained temporal stride (1, 2, 4)")
    # A policy can extrapolate past the mechanical gripper range.
    u[:, 14:] = u[:, 14:].clip(-0.785, 0)
    poses = np.concatenate([q[None], u[stride - 1::stride]])
    to_pelican(poses)  # also validates the measured gripper range
    return poses


def windows(pose_count):
    """Indices include the overlapping anchor. Only 1..valid are future frames."""
    for start in range(0, pose_count - 1, WINDOW - 1):
        valid = min(WINDOW - 1, pose_count - 1 - start)
        yield np.minimum(start + np.arange(WINDOW), pose_count - 1), valid


def split_views(frames):
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (HEIGHT, WIDTH, 3):
        raise ValueError(f"expected RGB [T,480,640,3] uint8, got {frames.shape} {frames.dtype}")
    y, x = HEIGHT * 2 // 3, WIDTH // 2
    return frames[:, :y], frames[:, y:, :x], frames[:, y:, x:]


def compose(views):
    """Same two resizes as Pelican's EpisodeActionDataset, including the wrist views."""
    import torch
    from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_robodojo_action import compose_multiview
    from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_utils import ResizePreprocess

    prep = ResizePreprocess((HEIGHT, WIDTH))
    tensors = []
    for view in views:
        if view.dtype != np.uint8 or view.ndim != 4 or view.shape[-1] != 3:
            raise ValueError("expected THWC RGB uint8 views")
        x = torch.from_numpy(view).permute(0, 3, 1, 2)
        tensors.append((prep(x.float() / 255) * 255).clamp(0, 255).to(torch.uint8))
    return compose_multiview(tensors).permute(1, 0, 2, 3).contiguous()


class Simulator:
    def __init__(self, pipe, rig, *, steps=35, guidance=3.0, seed=0):
        if pipe.chunk_size != WINDOW or steps < 1:
            raise ValueError("Pelican G2 requires state_t=4 and at least one inference step")
        self.pipe, self.rig = pipe, rig
        self.steps, self.guidance, self.seed = steps, guidance, seed

    def predict(self, views, poses, prompt, stride):
        import torch
        from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import (
            ActionInjectSample, tensor_to_uint8_video,
        )

        poses = np.asarray(poses, dtype=np.float32)
        if stride not in (1, 2, 4) or len(poses) < 2 or (len(poses) - 1) * stride > 50:
            raise ValueError("invalid rollout length or stride")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("missing task prompt")
        actions = to_pelican(poses)
        anchor = compose([v[None] for v in views])[:, 0]
        chunks = []
        for index, (indices, valid) in enumerate(windows(len(poses))):
            command = actions[indices]
            skeleton = compose(self.rig.skeletons(poses[indices], command))
            video = torch.zeros_like(skeleton)
            video[:, 0] = anchor
            sample = ActionInjectSample(video=video, action=torch.from_numpy(command), prompt=prompt,
                                        action_video=skeleton, fps=30.0 / stride)
            with torch.inference_mode():
                prediction = self.pipe.generate_chunk(
                    sample, seed=self.seed + index, guidance=self.guidance,
                    num_steps=self.steps, num_conditional_frames=1,
                )
            if prediction.shape != (1, 3, WINDOW, HEIGHT, WIDTH) or not torch.isfinite(prediction).all():
                raise ValueError("invalid Pelican video")
            rgb = tensor_to_uint8_video(prediction)
            chunks.append(rgb[1:valid + 1].copy())
            anchor = torch.from_numpy(rgb[valid]).permute(2, 0, 1)
        return np.concatenate(chunks)
