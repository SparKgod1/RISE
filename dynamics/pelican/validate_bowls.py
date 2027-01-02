"""Sharded, paired validation of Pelican checkpoints on the held-out G2 bowl split."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from . import evaluate_bowls as ev
from .bowl_inputs import REAL
from .online import HEIGHT, WIDTH, WINDOW
from .train_node import check_component


def eligible(catalog, real_train, stride):
    """Keep all non-overlapping segments, including multiple segments per recording."""
    excluded = {ev.recording(catalog[k]) for k in real_train}
    required = (WINDOW - 1) * stride + 1
    for key, episode in sorted(catalog.items()):
        if key in real_train:
            continue
        recording = ev.recording(episode)
        if recording not in excluded and episode["length"] >= required:
            yield key, recording, episode["length"]


def select(args):
    from .prepare_bowls import records

    train = list(records(args.real, args.snapshot, args.inputs))
    actual = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    expected = {f"{s}_{i:06d}": n for s, i, n, *_ in train if n >= WINDOW}
    if len(actual) != len(expected) or {r["uuid"]: r["frame_nums"] for r in actual} != expected:
        raise ValueError("training manifest differs from the pinned split")
    real_train = {(s, i) for s, i, *_ in train if s in REAL}
    catalog = {}
    for source in REAL:
        for line in (args.real / source / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = source, row["episode_index"]
            if key in catalog:
                raise ValueError(f"duplicate episode {key}")
            catalog[key] = row
    samples = [
        ("real", rec, (s, index, n, args.real / s, None))
        for (s, index), rec, n in eligible(catalog, real_train, args.stride)
    ]
    if len(samples) != args.real_count:
        raise ValueError(f"expected {args.real_count} usable real clips, found {len(samples)}")
    snapshot = json.loads((args.snapshot / "snapshot.json").read_text())
    for i, folder, n in ev.sim_candidates(args.unseen_sim, snapshot, args.sim_count):
        samples.append(("sim", str(folder.relative_to(args.unseen_sim)),
                        ("simbc", len(snapshot["clips"]) + i, n, folder, None)))
    return samples


def save(path, videos, fps):
    """One synchronized video. The per-view metrics use the original pixels."""
    import cv2

    header = np.full((44, WIDTH * len(videos), 3), (21, 25, 32), dtype=np.uint8)
    for i, title in enumerate(videos):
        cv2.putText(header, title, (i * WIDTH + 16, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (235, 240, 255), 2)
    cmd = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{header.shape[1]}x{HEIGHT + len(header)}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-threads", "2",
           "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for frames in zip(*videos.values(), strict=True):
                proc.stdin.write(header.tobytes())
                proc.stdin.write(np.concatenate(frames, axis=1).tobytes())
        if proc.wait():
            raise RuntimeError(f"encoding failed: {path}")


def validate(args):
    steps = args.steps
    marker = (args.checkpoints / "latest_checkpoint.txt").read_text().strip()
    if not marker.startswith("iter_") or int(marker[5:]) < max(steps):
        raise ValueError("checkpoint not committed")
    folders = {s: args.checkpoints / f"iter_{s:09d}" for s in steps}
    for folder in folders.values():
        for part in ("model", "optim", "scheduler", "trainer"):
            check_component(folder / part)
    # Index and seed are assigned before sharding to keep comparisons reproducible.
    shard = list(enumerate(select(args)))[args.rank::args.shards]
    if not shard:
        raise ValueError("empty validation shard")
    args.output.mkdir(parents=True, exist_ok=False)
    args.results.mkdir(parents=True, exist_ok=False)
    clips = list(ev.prepare(args, [sample for _, sample in shard]))
    seeds = [args.seed + i for i, _ in shard]
    print(f"Rank {args.rank}: {len(clips)} clips prepared", flush=True)
    from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import ActionInjectInferencePipeline

    pipe = ActionInjectInferencePipeline(
        ckpt_path=str(args.release.resolve(strict=True)),
        experiment_opts=["model.config.state_t=4", f"++model.config.tokenizer.vae_pth={args.vae}",
                         f"model.config.text_encoder_config.ckpt_path={args.reason}"],
    )
    try:
        if pipe.chunk_size != WINDOW:
            raise ValueError("expected state_t=4")
        videos = [{"Ground truth": c["truth"]} for c in clips]
        for step in [0, *steps]:
            if step:
                ev.load_ema(pipe.model.net, folders[step] / "model")
            label = f"Step {step:,} EMA" if step else "Pretrained"
            for clip, seed, video in zip(clips, seeds, videos, strict=True):
                video[label] = ev.predict(pipe, clip, seed)
            print(f"Rank {args.rank}: {label} complete", flush=True)
        with (args.results / "metrics.jsonl").open("x") as stream:
            for clip, seed, video in zip(clips, seeds, videos, strict=True):
                truth = clip["truth"]
                scores = {name: ev.metrics(truth, array) for name, array in video.items() if name != "Ground truth"}
                scores["Repeat anchor"] = ev.metrics(truth, np.repeat(truth[:1], WINDOW, axis=0))
                record = {k: v for k, v in clip.items() if k not in ("truth", "skeleton", "action")}
                record.update(seed=seed, steps=steps, release=str(args.release), checkpoints=str(args.checkpoints),
                              guidance=3, num_steps=35, scores=scores)
                save(args.results / (clip["uuid"] + ".mp4"), video, clip["fps"])
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
        print(f"Rank {args.rank}: published {len(clips)} clips", flush=True)
    finally:
        pipe.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "snapshot", "inputs", "manifest", "unseen-sim", "output", "results",
                "release", "checkpoints", "vae", "reason"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--real-count", type=int, required=True)
    parser.add_argument("--sim-count", type=int, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--steps", nargs="+", type=int, default=[1000, 10000])
    args = parser.parse_args()
    if not 0 <= args.rank < args.shards or min(args.real_count, args.sim_count, *args.steps) <= 0:
        parser.error("invalid rank, counts or steps")
    if len(set(args.steps)) != len(args.steps):
        parser.error("duplicate checkpoint")
    if any(os.environ.get(k, "0").lower() not in ("0", "false", "") for k in ("SMOKE", "COSMOS_SMOKE")):
        parser.error("disable smoke mode for evaluation")
    validate(args)


if __name__ == "__main__":
    main()
