"""Paired, action-conditioned G2 video prediction on held-out bowl recordings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from .bowl_inputs import REAL
from .g2 import VIEWS
from .online import HEIGHT, WIDTH, WINDOW, compose, split_views
from .train_node import check_component


def recording(row):
    """Parts and corrections from the same recording share the same timestamp."""
    source = (row.get("source_segment") or {}).get("source_key") or ""
    directory = Path(row.get("source_directory") or "").name
    keys = set(re.findall(r"(?<!\d)\d{14}(?!\d)", source + " " + directory))
    if len(keys) != 1:
        raise ValueError("missing or ambiguous recording ID")
    return keys.pop()


def real_candidates(catalog, selected, count):
    used = {recording(catalog[key]) for key in selected}
    for key, item in sorted(catalog.items()):
        if key in selected or item["length"] < 100:
            continue
        stamp = recording(item)
        if stamp not in used:
            used.add(stamp)
            yield key, stamp, item["length"]
            count -= 1
            if not count:
                return
    raise ValueError("not enough independent held-out real recordings")


def sim_candidates(root, snapshot, count):
    """Candidates must come from the same SimBC run, in later, unseen groups."""
    known = {checksum for row in snapshot["clips"] for checksum in row["files"].values()}
    last = max(int(Path(row["path"]).parts[1].removeprefix("group_"))
               for row in snapshot["clips"] if row["mode"] == "simbc")
    seen = set()
    for folder in sorted(root.glob("group_*/episode_*")):
        group = int(folder.parent.name.removeprefix("group_"))
        if group <= last or group in seen:
            continue
        n = json.loads((folder / "meta/episodes.jsonl").read_text())["length"]
        if n < 100:
            continue
        files = [folder / "dynamic.npz", *folder.glob("data/*/*.parquet"), *folder.glob("videos/*/*/*.mp4")]
        if len(files) != 5:
            raise ValueError(f"incomplete SimBC clip {folder}")
        hashes = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        if known & hashes:
            raise ValueError(f"duplicate video or replay in {folder}")
        known.update(hashes)
        seen.add(group)
        yield group, folder, n
        count -= 1
        if not count:
            return
    raise ValueError("not enough unseen SimBC groups")


def holdout(args):
    from .prepare_bowls import records

    train = list(records(args.real, args.snapshot, args.inputs))
    expected = {f"{s}_{i:06d}": n for s, i, n, _, _ in train if n >= WINDOW}
    actual = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if len(actual) != len(expected) or {r["uuid"]: r["frame_nums"] for r in actual} != expected:
        raise ValueError("training manifest differs from the pinned split")
    # Exclude even the short episodes that were filtered out before training.
    catalog = {}
    for source in REAL:
        for line in (args.real / source / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = source, row["episode_index"]
            if key in catalog:
                raise ValueError("duplicate real episode ID")
            catalog[key] = row
    selected = {(s, i) for s, i, *_ in train if s in REAL}
    samples = []
    for (s, i), stamp, n in real_candidates(catalog, selected, args.count):
        samples.append(("real", stamp, (s, i, n, args.real / s, None)))
    snapshot = json.loads((args.snapshot / "snapshot.json").read_text())
    for group, folder, n in sim_candidates(args.unseen_sim, snapshot, args.count):
        # Training UUIDs are snapshot ordinals, not SimBC group numbers.
        samples.append(("sim", str(folder.relative_to(args.unseen_sim)),
                        ("simbc", len(snapshot["clips"]) + group, n, folder, None)))
    return samples


def frame_ids(action, stride):
    """Choose a moving window by arm displacement alone, before either model runs."""
    if action.ndim != 2 or action.shape[1] != 28 or not np.isfinite(action).all():
        raise ValueError("expected finite [T,28] actions")
    span = stride * (WINDOW - 1)
    if stride not in (1, 2, 4) or len(action) <= span:
        raise ValueError("incomplete prediction window")
    arms = np.c_[action[:, :7], action[:, 14:21]]
    distance = np.linalg.norm(arms[span:] - arms[:-span], axis=1)
    return int(distance.argmax()) + np.arange(WINDOW) * stride


def read_frames(path, ids):
    import av

    frames = []
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i == ids[len(frames)]:
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == len(ids):
                    return np.stack(frames)
    raise ValueError(f"short video {path}")


def prepare(args, samples):
    from .prepare_bowls import convert

    cache = args.output / "inputs"
    cache.mkdir()
    for domain, source, record in samples:
        row = convert((record, args.inputs / "rig.json", cache))
        action = np.load(row["action"], allow_pickle=False)
        ids = frame_ids(action, args.stride)
        views = [row] + [row["views"][name] for name, *_ in VIEWS[1:]]

        def canvas(key):
            packed = compose([read_frames(view[key], ids) for view in views])
            return packed.permute(1, 2, 3, 0).contiguous().numpy()

        yield dict(domain=domain, source=source, uuid=row["uuid"], frame_ids=ids.tolist(),
                   prompt=row["lang"], fps=row["fps"] / args.stride, action=action[ids],
                   truth=canvas("rgb"), skeleton=canvas("action_video"))


def condition(anchor):
    video = np.zeros((WINDOW, HEIGHT, WIDTH, 3), dtype=np.uint8)
    video[0] = anchor
    return video


def predict(pipe, clip, seed):
    import torch
    from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import (
        ActionInjectSample, tensor_to_uint8_video,
    )

    def cthw(array):
        return torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()

    sample = ActionInjectSample(video=cthw(condition(clip["truth"][0])),
                                action=torch.from_numpy(clip["action"].copy()),
                                action_video=cthw(clip["skeleton"]), prompt=clip["prompt"], fps=clip["fps"])
    with torch.inference_mode():
        prediction = pipe.generate_chunk(sample, seed=seed, guidance=3.0, num_steps=35, num_conditional_frames=1)
    if prediction.shape != (1, 3, WINDOW, HEIGHT, WIDTH) or not torch.isfinite(prediction).all():
        raise ValueError("invalid Pelican output")
    frames = tensor_to_uint8_video(prediction)
    frames[0] = clip["truth"][0]
    return frames


def load_ema(net, model_dir):
    """Reuse the same inference pipeline. Load only the distributed EMA tensors on CPU."""
    import torch
    import torch.distributed.checkpoint as dcp

    reader = dcp.FileSystemReader(str(model_dir))
    fields = reader.read_metadata().state_dict_metadata
    state = net.state_dict()
    keys = {k for k in state if "_extra_state" not in k}
    expected = {"net_ema." + k for k in keys}
    found = {k for k in fields if k.startswith("net_ema.") and "_extra_state" not in k}
    if not expected or expected != found:
        raise ValueError(f"EMA key mismatch: {sorted(expected ^ found)[:4]}")
    weights = {}
    for key in keys:
        name = "net_ema." + key
        target = state[key]
        if target.shape != fields[name].size:
            raise ValueError(f"shape mismatch for {name}")
        dtype = torch.bfloat16 if target.is_floating_point() else target.dtype
        weights[name] = torch.empty(target.shape, device="cpu", dtype=dtype)
    dcp.load(weights, storage_reader=reader)
    state.update({k: weights["net_ema." + k] for k in keys})
    net.load_state_dict(state, strict=True)
    net.eval()


def metrics(truth, predicted):
    """Pool future pixels within a view. Keep perfect reconstruction JSON-safe."""
    if predicted.shape != truth.shape or len(truth) != WINDOW:
        raise ValueError("expected matching 13-frame clips")
    result = {}
    for (name, *_), target, output in zip(VIEWS, split_views(truth[1:]), split_views(predicted[1:]), strict=True):
        error = output.astype(np.float32) - target
        mse = float(np.mean(error ** 2, dtype=np.float64))
        result[name] = dict(mae=float(np.mean(np.abs(error), dtype=np.float64)), mse=mse,
                            psnr_db=float(10 * np.log10(255 ** 2 / mse)) if mse else None)
    return result


def save_video(path, truth, before, after, fps):
    import cv2

    # A single encoded stream keeps all nine views synchronized.
    cmd = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1920x524", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "15",
           "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    header = np.full((44, 1920, 3), (21, 25, 32), dtype=np.uint8)
    for pos, title in enumerate(["Ground truth", "Pelican / pretrained", "Pelican / fine-tuned EMA"]):
        cv2.putText(header, title, (pos * WIDTH + 16, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (230, 238, 255), 2)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin:
            for frames in zip(truth, before, after, strict=True):
                process.stdin.write(header.tobytes())
                process.stdin.write(np.concatenate(frames, axis=1).tobytes())
        if process.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "snapshot", "inputs", "manifest", "unseen-sim", "output",
                "release", "checkpoints", "vae", "reason"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--count", type=int, default=4, help="independent clips per domain")
    args = parser.parse_args()
    if any(os.environ.get(k, "0").lower() not in ("0", "false", "") for k in ("SMOKE", "COSMOS_SMOKE")):
        parser.error("disable smoke mode for checkpoint comparisons")
    if args.count <= 0 or args.step <= 0:
        parser.error("count and step must be positive")
    marker = (args.checkpoints / "latest_checkpoint.txt").read_text().strip()
    if not re.fullmatch(r"iter_\d+", marker) or int(marker[5:]) < args.step:
        raise ValueError("requested checkpoint not yet committed")
    folder = args.checkpoints / f"iter_{args.step:09d}"
    for component in ("model", "optim", "scheduler", "trainer"):
        check_component(folder / component)
    samples = holdout(args)
    args.output.mkdir(parents=True, exist_ok=False)
    clips = list(prepare(args, samples))
    from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import ActionInjectInferencePipeline

    pipe = ActionInjectInferencePipeline(
        ckpt_path=str(args.release.resolve(strict=True)),
        experiment_opts=["model.config.state_t=4", f"++model.config.tokenizer.vae_pth={args.vae}",
                         f"model.config.text_encoder_config.ckpt_path={args.reason}"],
    )
    try:
        if pipe.chunk_size != WINDOW:
            raise ValueError("expected state_t=4")
        before = [predict(pipe, clip, args.seed + i) for i, clip in enumerate(clips)]
        load_ema(pipe.model.net, folder / "model")
        with (args.output / "metrics.jsonl").open("x") as stream:
            for i, (clip, base) in enumerate(zip(clips, before, strict=True)):
                seed = args.seed + i
                tuned = predict(pipe, clip, seed)
                truth = clip["truth"]
                result = {k: v for k, v in clip.items() if k not in ("truth", "skeleton", "action")}
                result.update(seed=seed, step=args.step, release=str(args.release), checkpoint=str(folder),
                              guidance=3, num_steps=35, before=metrics(truth, base), after=metrics(truth, tuned))
                save_video(args.output / (clip["uuid"] + ".mp4"), truth, base, tuned, clip["fps"])
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    finally:
        pipe.cleanup()


if __name__ == "__main__":
    main()
