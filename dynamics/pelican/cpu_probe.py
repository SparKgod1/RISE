"""Bounded CPU integration probe, never a fallback for production video generation."""

import torch
import torch.nn.functional as F


class TwoBlockProbe:
    """Run released layers 0/1, VACE hint 0 and Wan VAE with a single Euler step.

    This is a wiring test: zero text context, 32x48 pixels, no CFG or solver loop.
    It is not a substitute for the complete Pelican pipeline.
    """

    chunk_size = 13

    def __init__(self, checkpoint, vae):
        from cosmos_predict2._src.predict2.action.configs.action_inject.net import (
            COSMOS_V1_2B_ACTION_INJECT_MOE_E8 as config,
        )
        from cosmos_predict2._src.predict2.action.networks.action_inject_moe_minimal_v1_lvg_dit import (
            ActionInjectMoEMinimalV1LVGDiT,
        )
        from cosmos_predict2._src.predict2.networks import minimal_v4_dit as dit
        from cosmos_predict2._src.predict2.tokenizers.wan2pt1 import WanVAE

        # Transformer Engine defaults to CUDA kernels. Only this isolated CPU
        # process uses the equivalent unfused RoPE and PyTorch RMSNorm kernels.
        rotary = dit.apply_rotary_pos_emb
        dit.apply_rotary_pos_emb = lambda *a, **kw: rotary(*a, **{**kw, "fused": False})
        dit.te.pytorch.RMSNorm = torch.nn.RMSNorm
        kwargs = {k: v for k, v in config.items() if k not in ("_target_", "sac_config")}
        kwargs.update(num_blocks=2, action_inject_layers=[1], action_video_inject_layers=[0], atten_backend="torch")
        with torch.device("meta"):
            self.net = ActionInjectMoEMinimalV1LVGDiT(**kwargs).eval()
        source = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        subset = {k: source["net." + k] for k in self.net.state_dict()}
        self.net.load_state_dict(subset, strict=True, assign=True)
        self.vae = WanVAE(device="cpu", dtype=torch.float32, is_amp=False, vae_pth=str(vae))

    def encode(self, video):
        x = F.interpolate(video.permute(1, 0, 2, 3).float(), size=(32, 48), mode="area")
        return self.vae.encode(x.permute(1, 0, 2, 3)[None] / 127.5 - 1)

    def generate_chunk(self, sample, *, seed, **unused):
        from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import (
            absolute_action_to_state_delta, build_action_delta_scaler,
        )

        state, delta = absolute_action_to_state_delta(
            sample.action[None], build_action_delta_scaler(include_gripper=True, include_lift=False)
        )
        anchor = self.encode(sample.video[:, :1])
        skeleton = self.encode(sample.action_video)
        z = torch.randn(skeleton.shape, generator=torch.Generator().manual_seed(seed))
        z[:, :, :1] = anchor
        mask = torch.zeros_like(z[:, :1])
        mask[:, :, :1] = 1
        with torch.autocast("cpu", dtype=torch.bfloat16):
            velocity = self.net(
                z, torch.ones(1), torch.zeros(1, 3, 1024),
                condition_video_input_mask_B_C_T_H_W=mask,
                fps=torch.tensor([sample.fps]), padding_mask=torch.zeros(1, 1, 32, 48),
                action_state=state, action_delta=delta, action_video_latents=skeleton,
            )
        z[:, :, 1:] -= velocity[:, :, 1:].float()
        rgb = self.vae.decode(z)
        return F.interpolate(rgb, size=sample.video.shape[1:], mode="trilinear", align_corners=False)
