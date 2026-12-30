"""Convert the pinned G2 sim snapshot and real training split to Pelican multiview."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq

from .bowl_inputs import REAL, SIM
from .g2 import VIEWS, forward_kinematics, skeleton_frames, to_pelican
from .rig import Rig
from .train import RISE, validate_manifest


def records(real, sim, inputs):
    selected = json.loads((inputs / "real.json").read_text())
    snapshot = json.loads((sim / "snapshot.json").read_text())
    if Counter(x["mode"] for x in snapshot["clips"]) != SIM or Counter(x["source"] for x in selected) != REAL:
        raise ValueError("split does not match the 393 + 1141 bowl snapshot")
    for row in selected:
        yield row["source"], row["index"], row["frames"], real / row["source"], None
    for n, clip in enumerate(snapshot["clips"]):
        path = Path(clip["path"])
        if ".." in path.parts or path.parts[0] != clip["mode"]:
            raise ValueError(f"unexpected clip path {path}")
        yield clip["mode"], n, clip["frames"], sim / path, clip["files"]


def replay(folder, states, ids):
    # These are sliced replays. Parquet retains original episode indices,
    # whereas dynamic.npz starts at zero and includes a final post-action row.
    meta = json.loads((folder / "state.json").read_text())
    ep = json.loads((folder / "meta/episodes.jsonl").read_text())
    n = len(states)
    if meta["schema"] != "rsi.state.v1" or meta["fps"] != 30 or meta["count"] != n + 1:
        raise ValueError("expected a sliced 30 Hz G2 replay with terminal state")
    if ep["length"] != n or not np.array_equal(ids, np.arange(ep["start"], ep["end_exclusive"])):
        raise ValueError("source frame mismatch")
    field = meta["fields"]["q"]
    q = np.tile(field["initial"], (n, 1))
    with np.load(folder / "dynamic.npz", allow_pickle=False) as data:
        q[:, field["dynamic"]] = data["q"][:n]
    if not np.isfinite(q).all():
        raise ValueError("nonfinite replay")
    np.testing.assert_allclose(q[:, meta["command_indices"][:14]], states[:, :14], atol=1e-5, rtol=0)
    return dict(zip(meta["joints"], q.T, strict=True))


def check_video(path, size, count):
    import av
    with av.open(str(path)) as container:
        v = container.streams.video[0]
        if [v.width, v.height] != size or v.frames != count or abs(float(v.average_rate) - 30) > 0.01:
            raise ValueError(f"{path}: got {v.width}x{v.height} {v.frames} @ {v.average_rate}, expected {size} {count} @ 30")


def render(frames, path, length):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-filter_threads", "1", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", "640x480", "-r", "30", "-i", "-", "-c:v", "libx264",
           "-threads", "2", "-preset", "ultrafast", "-crf", "17", "-pix_fmt", "yuv420p", str(path)]
    visible = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for frame in frames:
                visible += int(frame.min() < 245)
                proc.stdin.write(memoryview(frame))
        if proc.wait() or not visible:
            raise ValueError(f"empty or failed overlay: {path}")
    check_video(path, [640, 480], length)
    return visible


def convert(job):
    record, rigfile, output = job
    source, index, length, root, hashes = record
    name = f"{source}_{index:06d}"
    folder = output / name
    if length < 13:
        return dict(uuid=name, skipped="short", frame_nums=length, source=source)
    rig = Rig(rigfile)
    info = json.loads((root / "meta/info.json").read_text())
    simulated = source in SIM
    if info["fps"] != 30 or info["robot_type"] != ("g2a_sim" if simulated else "g2a_real"):
        raise ValueError(f"unexpected source {root}")
    number = 0 if simulated else index
    keys = dict(episode_index=number, episode_chunk=number // info["chunks_size"])
    parquet = root / info["data_path"].format(**keys)
    if hashes:
        for path in (parquet, root / "state.json", root / "dynamic.npz"):
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path.relative_to(root))]:
                raise ValueError(f"snapshot mismatch: {path}")
    table = pq.read_table(parquet, use_threads=False)
    states = np.stack(table["observation.state"].to_numpy())
    if len(states) != length or not np.array_equal(table["frame_index"].to_numpy(), np.arange(length)):
        raise ValueError("length or frame_index mismatch")
    action = to_pelican(states)
    if simulated:
        positions = replay(root, states, table["source_frame_index"].to_numpy())
    else:
        positions = rig.positions(states)
    folder.mkdir()
    np.save(folder / "action.npy", action)
    fk = forward_kinematics(rig.joints, positions)
    row = dict(uuid=name, source=source, robot="g2", task_name="bowl",
               lang="Stack the bowls on the plate.", frame_nums=length, fps=30,
               action=str(folder / "action.npy"), views={}, visible_frames={},
               geometry="replay" if simulated else "fixed_body_joint16")
    try:
        for view, key, mount, lens in VIEWS:
            video = root / info["video_path"].format(video_key="observation.images." + key, **keys)
            check_video(video, rig.intrinsics[lens]["native_size_wh"], length)
            rgb = folder / f"rgb_{view}.mp4"
            skel = folder / f"action_video_{view}.mp4"
            shutil.copyfile(video, rgb)
            frames = skeleton_frames(fk, rig.mounts[mount], rig.intrinsics[lens], action)
            row["visible_frames"][view] = render(frames, skel, length)
            paths = dict(rgb=str(rgb), action_video=str(skel))
            if view == "cam_high":
                row.update(paths)
            else:
                row["views"][view] = paths
    finally:
        fk.cache_clear()
    return row


def safe_convert(job):
    cv2.setNumThreads(1)
    try:
        return convert(job)
    except Exception as exc:
        source, index, length, root, _ = job[0]
        return dict(source=source, uuid=f"{source}_{index:06d}", frame_nums=length,
                    root=str(root), error=f"{type(exc).__name__}: {str(exc)[:420]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "sim", "inputs", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-source", type=int, help="cap usable clips per source for quick checks")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.workers < 1 or (args.per_source is not None and args.per_source < 1):
        parser.error("worker and sample counts must be positive")
    if any(output.is_relative_to(d.resolve()) for d in (RISE, args.real, args.sim, args.inputs)):
        parser.error("output must be outside code, calibration and source data")
    work, counts = [], Counter()
    for record in records(args.real, args.sim, args.inputs):
        source = record[0]
        if args.per_source and counts[source] >= args.per_source:
            continue
        counts[source] += int(record[2] >= 13)
        work.append((record, args.inputs / "rig.json", output))
    print("Eligible clips", counts, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    counts.clear()
    valid, errors = [], 0
    with (output / "audit.jsonl").open("x") as audit, ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(safe_convert, work), 1):
            print(json.dumps(row), file=audit, flush=True)
            if "error" in row:
                errors += 1
                if errors <= 8:
                    print(row, flush=True)
            elif "skipped" not in row:
                valid.append(row)
                counts[row["source"]] += 1
            if i % 50 == 0:
                print(f"{i}/{len(work)}, {errors} failed", flush=True)
    print("Converted", counts, sum(r["frame_nums"] for r in valid), "frames", flush=True)
    if errors or set(counts) != set(REAL) | set(SIM):
        raise RuntimeError(f"{errors} failures or missing sources, see audit.jsonl")
    manifest = output / "episodes.jsonl"
    with manifest.open("x") as stream:
        for row in valid:
            print(json.dumps(row), file=stream)
    print("Validated", validate_manifest(manifest, True), manifest, flush=True)


if __name__ == "__main__":
    main()
