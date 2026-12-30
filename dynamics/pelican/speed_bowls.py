"""Benchmark full G2 updates on one node, then optionally start a fresh 10k run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

from .train import RISE, validate_manifest
from .train_node import REASON_REVISION, check_checkpoint, check_component

GPUS = 8
WARM = 8
MEASURE = 40
TRIAL_STEPS = WARM + MEASURE + 1  # final step includes a checkpoint
STEPS = 10_000
LOG = re.compile(r"Iteration (\d+):[^\n]*?Loss: (\S+) \| Time: ([\d.]+)s")


@dataclass(frozen=True)
class Profile:
    name: str
    workers: int
    prefetch: int
    local: bool
    recompute: bool


PROFILES = (
    Profile("baseline", 1, 1, False, True),
    Profile("prefetch", 4, 2, True, True),
    Profile("keep_activations", 4, 2, True, False),
)


def summarize(text):
    entries = [(int(i), float(loss), float(t)) for i, loss, t in LOG.findall(text)]
    if [i for i, _, _ in entries] != list(range(1, TRIAL_STEPS + 1)):
        raise ValueError("incomplete or duplicated training trace")
    if not all(math.isfinite(loss) and math.isfinite(t) and t > 0 for _, loss, t in entries):
        raise ValueError("invalid loss or step time")
    if "total failures:" in text:
        raise ValueError("decoder retried a sample")
    seconds = sorted(t for _, _, t in entries[WARM:-1])
    mean = statistics.mean(seconds)
    return dict(measured_steps=len(seconds), mean_s=mean, median_s=statistics.median(seconds),
                p95_s=seconds[math.ceil(.95 * len(seconds)) - 1], windows_per_s=GPUS / mean,
                last_loss=entries[-1][1])


def stage_data(manifest, target):
    """Copy only validated, referenced files. Preserve row order and original video bytes."""
    target.mkdir()
    assets, rows = {}, []

    def cache(row, key):
        src = Path(row[key]).resolve(strict=True)
        dst = target / src.relative_to(manifest.parent)
        assets[src] = dst
        row[key] = str(dst)

    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cache(row, "action")
        for view in [row, *row["views"].values()]:
            for key in ("rgb", "action_video"):
                cache(view, key)
        rows.append(json.dumps(row))

    def copy(pair):
        src, dst = pair
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as reader, dst.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
        if dst.stat().st_size != src.stat().st_size:
            raise OSError(f"short cache copy: {src}")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(copy, assets.items()))
    cached = target / "episodes.jsonl"
    with cached.open("x") as stream:
        stream.write("\n".join(rows) + "\n")
    if validate_manifest(cached, True) != len(rows):
        raise ValueError("cached dataset is incomplete")
    return cached


def environment(args, profile, data, init, output, trial):
    hub = args.scratch / "hf/hub"
    overrides = [
        "model.config.fsdp_shard_size=8",
        f"dataloader_train.num_workers={profile.workers}",
        f"dataloader_train.prefetch_factor={profile.prefetch}",
        f"++model.config.tokenizer.vae_pth={args.vae}",
        f"model.config.text_encoder_config.ckpt_path={args.reason}",
        "trainer.callbacks.every_n_sample_reg.save_s3=false",
        "trainer.logging_iter=1" if trial else "trainer.logging_iter=25",
    ]
    if not profile.recompute:
        overrides.append("model.config.net.sac_config.mode=none")
    if not trial:
        overrides += ["trainer.callbacks.iter_speed.every_n=25", "trainer.callbacks.iter_speed.hit_thres=10"]
    if any(c.isspace() or c in "*?[]" for arg in overrides for c in arg):
        raise ValueError("unsupported shell character in a model path")
    return dict(
        os.environ, VENV_BIN=str(Path(sys.executable).parent),
        PYTHONPATH=f"/wm/flash:{args.extra_python}", PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled", HF_HOME=str(hub.parent), HF_HUB_CACHE=str(hub),
        HUGGINGFACE_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", QWEN_TOKENIZER_PATH=str(args.reason),
        TOKENIZERS_PARALLELISM="false", TORCH_COMPILE_DISABLE="1", COSMOS_SMOKE="0", SMOKE="0",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        NNODES="1", NODE_RANK="0", NPROC=str(GPUS), MASTER_ADDR="127.0.0.1", MASTER_PORT="12370",
        INIT_CKPT=str(init), EPISODES=str(data), MULTIVIEW="1", MV_NUM_FRAMES="13",
        MV_STRIDES="1,2,4", MV_STRIDE_PROBS="0.5,0.3,0.2", LR="3.0517578125e-05",
        MAX_ITER=str(TRIAL_STEPS if trial else STEPS), SAVE_ITER=str(TRIAL_STEPS if trial else 1000),
        SAMPLE_EVERY="1000000", IMAGINAIRE_OUTPUT_ROOT=str(output), JOB_NAME="g2-mv",
        EXTRA_ARGS=" ".join(overrides),
    )


def run(args, profile, data, init, trial):
    name = profile.name if trial else "train"
    output = (args.scratch if trial else args.output) / name
    output.mkdir()
    log = args.output / (name + ".log") if trial else output / "node.log"
    env = environment(args, profile, data, init, output, trial)
    print("START", name, asdict(profile), "steps", env["MAX_ITER"], flush=True)
    with log.open("xb") as stream:
        with subprocess.Popen(["bash", "finetune.sh"], cwd="/wm/pel", env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            if process.wait():
                raise RuntimeError(f"torchrun exited {process.returncode}, see {log}")
    steps = int(env["MAX_ITER"])
    ckpt = check_checkpoint(output, steps)
    debug = (ckpt.parent.parent / "debug.log").read_text(errors="replace")
    if "Loaded checkpoint from " + str(init) + " in iteration 0" not in debug:
        raise ValueError("initialization was not confirmed")
    for line in debug.splitlines():
        if "_IncompatibleKeys(" in line and "missing_keys=[], unexpected_keys=[], incorrect_shapes=[]" not in line:
            raise ValueError(line)
    if trial:
        if "total failures:" in debug:
            raise ValueError("decode failure during timing")
        return summarize(log.read_text(errors="replace"))
    print("Verified final DCP", ckpt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "init", "vae", "reason", "extra_python", "output", "scratch"):
        parser.add_argument("--" + key.replace("_", "-"), required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--train-10000", action="store_true", help="train after successful benchmarking")
    args = parser.parse_args()
    if Path("/wm/pel/.env.local").exists() or not Path("/wm/pel/finetune.sh").is_file():
        parser.error("expected the unmodified offline Pelican image")
    for root in (args.output, args.scratch):
        if root.exists() or any(root.is_relative_to(d) for d in (RISE, args.data.parent, args.init, args.reason)):
            parser.error("use new directories outside code, data and weights")
    if args.output.is_relative_to(args.scratch) or args.scratch.is_relative_to(args.output):
        parser.error("use separate persistent and node-local directories")
    check_component(args.init / "model")
    if not args.vae.is_file() or not (args.reason / "tokenizer.json").is_file() or not args.extra_python.is_dir():
        parser.error("missing workspace dependencies")
    if validate_manifest(args.data, True) != 1532:
        parser.error("expected the 1532-clip mixed bowl training split")
    args.output.mkdir()
    args.scratch.mkdir()
    snapshots = args.scratch / "hf/hub/models--nvidia--Cosmos-Reason1-7B/snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / REASON_REVISION).symlink_to(args.reason, target_is_directory=True)
    cached = stage_data(args.data, args.scratch / "clips")
    local_init = args.scratch / "iter_000000000"
    shutil.copytree(args.init / "model", local_init / "model")
    check_component(local_init / "model")
    results = {}
    for profile in PROFILES:
        try:
            result = run(args, profile, cached if profile.local else args.data, local_init, True)
        except (RuntimeError, ValueError, OSError) as exc:
            print("TRIAL FAILED", profile.name, str(exc), flush=True)
            result = {"error": str(exc)}
        results[profile.name] = dict(profile=asdict(profile), **result)
        print("BENCH", profile.name, result, flush=True)
        with (args.output / "benchmarks.jsonl").open("a") as stream:
            print(json.dumps(results[profile.name]), file=stream)
    valid = [p for p in PROFILES if "mean_s" in results[p.name]]
    if len(valid) < 2:
        raise RuntimeError("fewer than two successful trials, cannot compare")
    best = min(valid, key=lambda p: results[p.name]["mean_s"])
    with (args.output / "selection.json").open("x") as stream:
        json.dump(dict(selected=best.name, results=results, init=str(args.init), data=str(args.data)), stream, indent=2)
    print("SELECTED", best.name, flush=True)
    if args.train_10000:
        run(args, best, cached if best.local else args.data, args.init, False)


if __name__ == "__main__":
    main()
