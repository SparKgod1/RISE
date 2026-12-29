"""Build Pelican manifests from paired RSI103 ready/replay snapshots, offline."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import pyarrow.parquet as pq

from g2 import forward_kinematics, load_joints, skeleton_frames, to_pelican


VIEWS = (
    ("cam_high", "top_head", "head", "head"),
    ("cam_left_wrist", "hand_left", "left", "wrist"),
    ("cam_right_wrist", "hand_right", "right", "right_wrist"),
)


def read_pose(parquet, replay):
    table = pq.read_table(parquet, columns=["source_frame_index", "observation.state"])
    ids = table["source_frame_index"].to_numpy()
    states = np.stack(table["observation.state"].to_numpy())
    meta = json.loads((replay / "state.json").read_text())
    if meta["schema"] != "rsi103.state.v1" or meta["fps"] != 30:
        raise ValueError("expected a 30 Hz RSI103 replay")
    if not len(ids):
        raise ValueError("empty G2 episode")
    if ids[0] < 0 or ids[-1] >= meta["count"] - 1 or not np.all(np.diff(ids) == 1):
        raise ValueError("bad replay frame indices")
    with np.load(replay / "observations.npz") as obs:
        np.testing.assert_allclose(obs["states"][ids], states, atol=1e-5, rtol=0)
    field = meta["fields"]["q"]
    q = np.tile(field["initial"], (len(ids), 1))
    with np.load(replay / "dynamic.npz") as dynamic:
        q[:, field["dynamic"]] = dynamic["q"][ids]
    np.testing.assert_allclose(q[:, meta["command_indices"][:14]], states[:, :14], atol=1e-5, rtol=0)
    if not np.isfinite(q).all():
        raise ValueError("non-finite replay joints")
    return to_pelican(states), dict(zip(meta["joints"], q.T, strict=True))


def check_video(path, size, length):
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise ValueError(f"cannot open {path}")
        shape = [int(reader.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if (shape != size or int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) != length
                or abs(reader.get(cv2.CAP_PROP_FPS) - 30) > 0.01):
            raise ValueError(f"expected {length} frames at 30 fps and size {size}: {path}")
    finally:
        reader.release()


def encode(path, frames):
    command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "640x480", "-r", "30", "-i", "-", "-c:v", "libx264", "-threads", "2",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(path)]
    nonempty = False
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for frame in frames:
                nonempty |= bool((frame[:, :, 0] < 245).any())
                proc.stdin.write(frame.tobytes())
        if proc.wait() or not nonempty:
            raise RuntimeError(f"failed to encode a visible G2 skeleton: {path}")


def prepare(args):
    root = args.dataset.resolve(strict=True)  # pin the published snapshot once
    replay = args.replay.resolve(strict=True)
    output = args.output.resolve()
    protected = (root, replay, args.environment.resolve(), Path(__file__).resolve().parents[2])
    if output.exists() or any(output.is_relative_to(p) for p in protected):
        raise ValueError("use a new output directory outside the source datasets and RISE")
    info = json.loads((root / "meta/info.json").read_text())
    if info["format"] != "g2_lerobot_scratch_global_joint16_v4" or info["fps"] != 30:
        raise ValueError("expected 30 Hz G2 joint16 v4 data")
    calibration = args.environment / "calibration"
    intrinsics = json.loads((calibration / "intrinsics.json").read_text())["calibration"]
    mounts = json.loads((calibration / "effective_mounts.json").read_text())
    joints = load_joints(args.environment / "assets/g2/robot_fixed.usda")
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        with (root / "meta/episodes.jsonl").open() as stream:
            for line in stream:
                ep = json.loads(line)
                index = int(ep["episode_index"])
                if args.episode is not None and index != args.episode:
                    continue
                keys = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
                parquet = root / info["data_path"].format(**keys)
                action, positions = read_pose(parquet, replay / ep["run"])
                if len(action) != ep["length"] or len(action) < 13:
                    raise ValueError(f"episode {index}: bad length or fewer than 13 frames")
                fk = forward_kinematics(joints, positions)
                name = f"episode_{index:06d}"
                target = output / name
                folder = staging / name
                folder.mkdir()
                np.save(folder / "action.npy", action)
                row = dict(uuid=ep["run"], robot="g2", task_name=info["task"], lang=ep["tasks"][0],
                           frame_nums=len(action), fps=30, action=str(target / "action.npy"), views={})
                for view, key, mount, lens in VIEWS:
                    rgb = root / info["video_path"].format(video_key=f"observation.images.{key}", **keys)
                    check_video(rgb, intrinsics[lens]["native_size_wh"], len(action))
                    video = f"rgb_{view}.mp4"
                    skeleton = f"action_video_{view}.mp4"
                    shutil.copyfile(rgb, folder / video)
                    encode(folder / skeleton, skeleton_frames(fk, mounts[mount], intrinsics[lens], action))
                    check_video(folder / skeleton, [640, 480], len(action))
                    paths = dict(rgb=str(target / video), action_video=str(target / skeleton))
                    if view == "cam_high":
                        row.update(paths)
                    else:
                        row["views"][view] = paths
                fk.cache_clear()
                rows.append(json.dumps(row, ensure_ascii=False))
                print(f"{name}: {len(action)} frames, 3 cameras", flush=True)
        if not rows:
            raise ValueError("no matching episodes")
        (staging / "episodes.jsonl").write_text("\n".join(rows) + "\n")
        staging.rename(output)
    print(output / "episodes.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "replay", "environment", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--episode", type=int, help="convert only this episode index, default all")
    cv2.setNumThreads(1)
    prepare(parser.parse_args())
