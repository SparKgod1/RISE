"""Run Pelican fine-tuning from RISE, using the existing sibling models/ checkout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RISE = HERE.parents[1]
DEFAULT_MODELS = RISE.parent / "models"
WRISTS = ("cam_left_wrist", "cam_right_wrist")


def validate_manifest(path, multi):
    """Check every entry before spending GPU time. Upstream checks only the first."""
    import numpy as np

    def asset(entry, key):
        raw = Path(entry[key])
        if not raw.is_absolute() or not raw.resolve().is_relative_to(path.parent):
            raise ValueError(f"{key} must be an absolute path under {path.parent}: {raw}")
        if not raw.is_file() or not raw.stat().st_size:
            raise ValueError(f"missing or empty {key}: {raw}")
        return raw

    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line_no > 1 and not line.strip():
                continue
            try:
                item = json.loads(line)
                n = int(item["frame_nums"])
                start = int(item.get("start_frame", 0))
                if start < 0 or n - start < (13 if multi else 93):
                    raise ValueError("too few usable frames")
                if not any(isinstance(item.get(k), str) and item[k].strip()
                           for k in ("lang", "instruction", "task_name")):
                    raise ValueError("missing caption")
                views = [item]
                if multi:
                    views.extend(item["views"][key] for key in WRISTS)
                for view in views:
                    if asset(view, "rgb").samefile(asset(view, "action_video")):
                        raise ValueError("RGB cannot substitute for a skeleton video")
                action = np.load(asset(item, "action"), allow_pickle=False, mmap_mode="r")
                if action.shape != (n, 28) or not np.isfinite(action).all():
                    raise ValueError(f"expected finite [{n}, 28] actions, got {action.shape}")
            except (KeyError, TypeError, ValueError, OSError, EOFError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            count += 1
    if not count:
        raise ValueError(f"empty manifest: {path}")
    return count


def batch_command(models, data, multi):
    # CPU only. Mount the same checkout and absolute sample paths as models/train.py.
    world = Path(os.environ.get("WORLD_DIR", "/mnt/nas_48T/RSI/world_sim")).resolve()
    weights = world / "checkpoints/Pelican-Sim-1.0/model_ema_bf16.pt"
    source = models / "Pelican-Sim1.0"
    if not weights.is_file() or not source.is_dir():
        raise ValueError(f"check Pelican source {source} and weights {weights}")
    return [
        "docker", "run", "--rm", "--init", "--network", "none", "--cpus=2",
        "--memory=6g", "--memory-swap=6g", "--shm-size=512m", "-w", "/w",
        "-v", f"{source}:/w:ro", "-v", f"{data.parent}:{data.parent}:ro",
        "-v", f"{HERE / 'check_batch.py'}:/check_batch.py:ro", "-v", f"{weights}:/model.pt:ro",
        "-e", "PYTHONPATH=/wm/flash:/w:/w/packages/cosmos-oss:/w/packages/cosmos-cuda:/w/packages/cosmos-gradio",
        "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "HF_HUB_OFFLINE=1",
        "-e", "TORCH_COMPILE_DISABLE=1", "-e", f"FT_EPISODES_JSONL={data}",
        "local/rsi-world:2", "python", "-B", "/check_batch.py", "multi" if multi else "single",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--models-dir", type=Path, default=os.getenv("RISE_MODELS_DIR", DEFAULT_MODELS))
    parser.add_argument("--single-view", action="store_true", help="head only (default: head + both wrists)")
    parser.add_argument("--data", type=Path, help="Pelican episodes.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nproc", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="upstream Cosmos config check")
    mode.add_argument("--check-batch", action="store_true", help="CPU sample + action encoder gradient check")
    mode.add_argument("--steps", type=int, help="start actual fine-tuning up to this total step count")
    args = parser.parse_args(argv)
    models = args.models_dir.expanduser().resolve()
    launcher = models / "train.py"
    if not launcher.is_file() or launcher.samefile(__file__):
        parser.error(f"set --models-dir to the directory containing the external train.py: {models}")
    if args.nproc < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--steps and --nproc must be positive")
    if not args.dry_run and not args.data:
        parser.error("--data is required for batch checks and training")
    if args.check_batch and (args.output or args.nproc != 1):
        parser.error("--check-batch is CPU only and produces no output files")
    multi = not args.single_view
    command = [sys.executable, str(launcher), "pelican-mv" if multi else "pelican",
               "--nproc", str(args.nproc)]
    if args.data:
        data = args.data.expanduser().resolve()
        try:
            count = validate_manifest(data, multi)
            print(f"Pelican manifest: {count} episodes", flush=True)
            if args.check_batch:
                return subprocess.call(batch_command(models, data, multi))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        command.extend(["--data", str(data)])
    if args.output:
        output = args.output.expanduser().resolve()
        if output.is_relative_to(RISE) or (args.data and output.is_relative_to(data.parent)):
            parser.error("keep output outside RISE and the training dataset")
        command.extend(["--output", str(output)])
    command.extend(["--dry-run"] if args.dry_run else ["--steps", str(args.steps)])
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
