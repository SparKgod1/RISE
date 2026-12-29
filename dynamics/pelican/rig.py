"""Export fixed G2 calibration once. Runtime projection never receives a replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from .g2 import VIEWS, forward_kinematics, load_joints, skeleton_frames

# Outer drive / native opening from RSI103 dual_arm.convert_grip, with sign reversed.
GRIP_SCALE = (0.8883010509339868, 0.9132357142878431)


def export(environment, initial_pose, output):
    meta = json.loads(initial_pose.read_text())
    if meta["schema"] != "rsi103.state.v1":
        raise ValueError("expected RSI103 state.json for the fixed body and head posture")
    names = meta["joints"]
    fixed = {k: v for k, v in zip(names, meta["fields"]["q"]["initial"], strict=True)
             if "_body_joint" in k or "_head_joint" in k}
    if len(fixed) != 8:
        raise ValueError("expected five body and three head joints")
    root = environment / "calibration"
    rig = {
        "fixed": fixed,
        "mounts": json.loads((root / "effective_mounts.json").read_text()),
        "intrinsics": json.loads((root / "intrinsics.json").read_text())["calibration"],
        "joints": load_joints(environment / "assets/g2/robot_fixed.usda"),
    }
    with output.open("x") as stream:
        json.dump(rig, stream, default=lambda a: a.tolist(), allow_nan=False)


class Rig:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.fixed = data["fixed"]
        self.mounts = data["mounts"]
        self.intrinsics = data["intrinsics"]
        self.joints = {
            k: (parent, np.asarray(a), np.asarray(b), name, None if axis is None else np.asarray(axis))
            for k, (parent, a, b, name, axis) in data["joints"].items()
        }

    def positions(self, states):
        positions = {k: np.full(len(states), v) for k, v in self.fixed.items()}
        for side, letter in enumerate("lr"):
            for i in range(7):
                positions[f"idx{21 + side * 40 + i}_arm_{letter}_joint{i + 1}"] = states[:, 7 * side + i]
            opening = -states[:, 14 + side] * GRIP_SCALE[side]
            for finger, sign, index in (("inner", -1, 31), ("outer", 1, 41)):
                # The unobserved passive distal joints are approximated at neutral.
                for offset, joint, angle in ((0, 1, opening * sign), (1, 3, np.zeros_like(opening)),
                                             (2, 4, np.zeros_like(opening)), (8, 0, -0.55 * opening * sign)):
                    name = f"idx{index + side * 40 + offset}_gripper_{letter}_{finger}_joint{joint}"
                    positions[name] = angle
        return positions

    def skeletons(self, states, action):
        fk = forward_kinematics(self.joints, self.positions(states))
        try:
            for _, _, mount, lens in VIEWS:
                frames = skeleton_frames(fk, self.mounts[mount], self.intrinsics[lens], action)
                # Offline preparation feeds OpenCV BGR to FFmpeg. Pelican reads RGB.
                yield np.stack(list(frames))[..., ::-1].copy()
        finally:
            fk.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--initial-pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.environment, args.initial_pose, args.output)
