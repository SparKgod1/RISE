"""Single-node Pelican multi-view training inside an existing Cosmos container."""

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

if __package__:
    from .train import RISE, validate_manifest
else:
    from train import RISE, validate_manifest

REASON_REVISION = "3210bec0495fdc7a8d3dbb8d58da5711eab4b423"
EXPERIMENT = "ac_inject_moe_finetune_mv_2b"


def check_component(folder):
    if not (folder / ".metadata").stat().st_size or not any(
        p.stat().st_size for p in folder.glob("*.distcp")
    ):
        raise ValueError(f"missing DCP data for {folder}")


def convert_ema(src, ema, init):
    """Use Pelican's tensor mapping with the public PyTorch 2.6 save API."""
    from torch.distributed import checkpoint as dcp

    model = init / "model"
    model.mkdir(parents=True, exist_ok=False)
    converter = runpy.run_path(str(src / "scripts/convert_pt_to_dcp.py"))
    state = converter["build_state_dict"](ema)
    # Called before torchrun. Without a process group PyTorch saves locally.
    # Upstream passes no_dist=True, which dcp.save in Torch 2.6 rejects.
    dcp.save(state, storage_writer=dcp.FileSystemWriter(str(model), thread_count=8))
    converter["check_against"](state, model)
    check_component(model)
    print(f"Verified {len(state)} initialization entries at {init}", flush=True)


def check_checkpoint(root, step):
    directory = root / "pelican_sim/finetune/g2-mv/checkpoints"
    latest = (directory / "latest_checkpoint.txt").read_text().strip()
    if latest != f"iter_{step:09d}":
        raise ValueError(f"expected final step {step}, got {latest!r}")
    path = directory / latest
    for key in ("model", "optim", "scheduler", "trainer"):
        check_component(path / key)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pelican", type=Path, default=Path("/wm/pel"))
    for name in ("data", "vae", "reason", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    weights = p.add_mutually_exclusive_group(required=True)
    weights.add_argument("--ema", type=Path, help="Pelican EMA .pt to convert")
    weights.add_argument("--init-dcp", type=Path, help="Existing initial DCP iteration directory (weights only)")
    p.add_argument("--extra-python", type=Path, help="Directory of matching offline Python packages")
    p.add_argument("--nproc", type=int, default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--steps", type=int)
    args = p.parse_args()
    if args.nproc < 1 or (args.steps is not None and args.steps < 1):
        p.error("nproc and steps must be positive")
    src, data, vae, reason, out = (x.expanduser().resolve() for x in (
        args.pelican, args.data, args.vae, args.reason, args.output
    ))
    if out.exists() or any(out.is_relative_to(d) for d in (RISE, src, data.parent, reason)):
        p.error("use a new output directory outside code and data")
    if (src / ".env.local").exists():
        p.error("finetune.sh would source .env.local and override offline settings")
    if args.ema:
        ema = args.ema.expanduser().resolve()
        if ema.suffix != ".pt" or not ema.is_file() or not ema.stat().st_size:
            p.error("expected a consolidated Pelican EMA .pt")
        init = out / "init_dcp/iter_000000000"
    else:
        init = args.init_dcp.expanduser().resolve()
        try:
            check_component(init / "model")
        except (OSError, ValueError) as exc:
            p.error(f"invalid initial DCP: {exc}")
        if out.is_relative_to(init):
            p.error("output must be outside the initial DCP")
    for file in (src / "finetune.sh", src / "scripts/convert_pt_to_dcp.py", vae,
                 reason / "tokenizer.json", reason / "model.safetensors.index.json"):
        if not file.is_file() or not file.stat().st_size:
            p.error(f"missing or empty file: {file}")
    index = json.loads((reason / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (reason / shard).is_file():
            p.error(f"missing Cosmos-Reason1 weights: {shard}")
    count = validate_manifest(data, True)
    print(f"G2: {count} episodes, three views, 13 frames, {args.nproc} ranks", flush=True)
    if not args.dry_run:
        import torch

        if torch.cuda.device_count() < args.nproc:
            p.error("insufficient visible GPUs")

    # Cosmos resolves the Qwen processor through this pinned HF snapshot even
    # when the text encoder is explicitly configured with a local path.
    cache = out / "hf"
    hub = cache / "hub"
    snapshots = hub / "models--nvidia--Cosmos-Reason1-7B/snapshots"
    out.mkdir(parents=True, exist_ok=False)
    snapshots.mkdir(parents=True)
    (snapshots / REASON_REVISION).symlink_to(reason, target_is_directory=True)
    steps = args.steps or 4
    overrides = [
        f"model.config.fsdp_shard_size={args.nproc}",
        "dataloader_train.num_workers=1", "dataloader_train.prefetch_factor=1",
        f"++model.config.tokenizer.vae_pth={vae}",
        f"model.config.text_encoder_config.ckpt_path={reason}",
        "trainer.logging_iter=1",
    ]
    # Upstream expands EXTRA_ARGS using unquoted shell word splitting.
    if any(c.isspace() or c in "*?[]" for arg in overrides for c in arg):
        p.error("use simple container paths for the VAE and text encoder")
    search = ["/wm/flash", str(src), *(str(src / "packages" / f"cosmos-{pkg}") for pkg in ("oss", "cuda", "gradio"))]
    if args.extra_python:
        search.append(str(args.extra_python.resolve(strict=True)))
    env = dict(
        os.environ, VENV_BIN=str(Path(sys.executable).parent), PYTHONPATH=os.pathsep.join(search),
        WANDB_MODE="disabled", HF_HOME=str(cache), HF_HUB_CACHE=str(hub), HUGGINGFACE_HUB_CACHE=str(hub),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", QWEN_TOKENIZER_PATH=str(reason),
        PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", TORCH_COMPILE_DISABLE="1",
        COSMOS_SMOKE="0", SMOKE="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        NNODES="1", NODE_RANK="0", NPROC=str(args.nproc), MASTER_ADDR="127.0.0.1", MASTER_PORT="12370",
        INIT_CKPT=str(init), EPISODES=str(data), MULTIVIEW="1", MV_NUM_FRAMES="13",
        MV_STRIDES="1,2,4", MV_STRIDE_PROBS="0.5,0.3,0.2", LR="3.0517578125e-05",
        MAX_ITER=str(steps), SAVE_ITER=str(min(steps, 1000)), SAMPLE_EVERY="1000000",
        IMAGINAIRE_OUTPUT_ROOT=str(out), JOB_NAME="g2-mv", EXTRA_ARGS=" ".join(overrides),
    )
    if args.dry_run:
        env.update(FT_EPISODES_JSONL=str(data), FT_INIT_CKPT=str(init),
                   FT_MAX_ITER=str(steps), FT_SAVE_ITER=env["SAVE_ITER"], FT_SAMPLE_EVERY=env["SAMPLE_EVERY"])
        cmd = [sys.executable, "-m", "cosmos_oss.scripts.train",
               "--config=cosmos_predict2/_src/predict2/action/configs/action_inject/config.py",
               "--dryrun", "--", f"experiment={EXPERIMENT}", "job.name=g2-mv", "job.wandb_mode=disabled",
               *overrides]
    else:
        if args.ema:
            convert_ema(src, ema, init)
        cmd = ["bash", "finetune.sh"]
    with (out / "node.log").open("xb") as log:
        with subprocess.Popen(cmd, cwd=src, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            if proc.wait():
                raise SystemExit(proc.returncode)
    if not args.dry_run:
        print(f"Verified DCP: {check_checkpoint(out, steps)}", flush=True)


if __name__ == "__main__":
    main()
