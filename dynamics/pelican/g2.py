"""G2 joint16 conversion and offline skeleton projection from recorded simulator poses."""

import numpy as np


VIEWS = (
    ("cam_high", "top_head", "head", "head"),
    ("cam_left_wrist", "hand_left", "left", "wrist"),
    ("cam_right_wrist", "hand_right", "right", "right_wrist"),
)


def to_pelican(state):
    """Convert measured native G2 joints, not simulator drives or policy targets."""
    state = np.asarray(state, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != 16 or not np.isfinite(state).all():
        raise ValueError("expected finite G2 [T, 16] observations")
    if (state[:, 14:] > 0.02).any() or (state[:, 14:] < -0.805).any():
        raise ValueError("expected G2 grippers in native radians, open=-0.785, closed=0")
    action = np.zeros((len(state), 28), dtype=np.float32)
    action[:, :7] = state[:, :7]
    action[:, 14:21] = state[:, 7:14]
    action[:, [7, 21]] = np.clip(state[:, 14:] / -0.785, 0, 1)
    return action


def load_joints(robot):
    """Read joint transforms from the composed USD. No Isaac runtime or physics stepping."""
    from pxr import Usd, UsdPhysics
    from scipy.spatial.transform import Rotation

    def pose(pos, quat):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
        transform[:3, 3] = pos
        return transform

    stage = Usd.Stage.Open(str(robot))
    joints = {}
    for prim in stage.Traverse():
        moving = prim.IsA(UsdPhysics.RevoluteJoint)
        if not moving and not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents = joint.GetBody0Rel().GetTargets()
        children = joint.GetBody1Rel().GetTargets()
        if not parents or not children:
            continue
        parent = pose(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        child = pose(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        axis = None
        if moving:
            token = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            axis = np.eye(3)["XYZ".index(token)]
        joints[children[0].name] = (parents[0].name, parent, np.linalg.inv(child), prim.GetName(), axis)
    return joints


def forward_kinematics(joints, positions):
    """Evaluate only requested links, batched over frames in the base_link frame."""
    from functools import lru_cache
    from scipy.spatial.transform import Rotation

    n = len(next(iter(positions.values())))

    @lru_cache(None)
    def link(name):
        if name == "base_link":
            return np.broadcast_to(np.eye(4), (n, 4, 4))
        parent, before, after, joint, axis = joints[name]
        matrix = link(parent) @ before
        if axis is not None:
            rotation = Rotation.from_rotvec(positions[joint][:, None] * axis).as_matrix()
            matrix[:, :3, :3] = matrix[:, :3, :3] @ rotation
        return matrix @ after

    return link


def skeleton_frames(link, mount, intrinsics, action):
    """Project arm and finger links with the recorded camera mount and native lens model."""
    import cv2

    camera = link(mount["parent_frame"]) @ mount["T_parent_from_optical"]
    view = np.linalg.inv(camera)
    width, height = intrinsics["native_size_wh"]
    k = np.diag([640 / width, 480 / height, 1]) @ intrinsics["K"]
    distortion = np.asarray(intrinsics["D"], float)
    points, edges = [], []
    for side, grip in (("l", 7), ("r", 21)):
        arm = [f"arm_{side}_link{i}" for i in range(1, 8)] + [f"gripper_{side}_base_link"]
        chains = [(arm, None)]
        for finger in ("inner", "outer"):
            fingers = [f"gripper_{side}_{finger}_link{i}" for i in (1, 3, 4)]
            chains.append(([arm[-1], *fingers], grip))
        for chain, channel in chains:
            for i, name in enumerate(chain):
                if i:
                    edges.append((len(points) - 1, len(points), channel))
                points.append((view @ link(name))[:, :3, 3])
    xyz = np.stack(points, axis=1)
    zero = np.zeros(3)
    for row, camera_points in zip(action, xyz):
        canvas = np.full((480, 640, 3), 255, np.uint8)
        # Beyond the calibrated field of view the lens polynomial can fold
        # back onto the image. Discard off-axis links before projection.
        z = camera_points[:, 2]
        visible = (z > 0.032) & (np.abs(camera_points[:, :2]).max(1) < 1.65 * z)
        uv = np.zeros((len(points), 2), np.int32)
        if visible.any():
            pixels, _ = cv2.projectPoints(camera_points[visible], zero, zero, k, distortion)
            uv[visible] = pixels.reshape(-1, 2).round().astype(np.int32)
        dots = []
        for a, b, channel in edges:
            if not visible[a] or not visible[b]:
                continue
            closed = channel is not None and row[channel] < 0.5
            color = (0, 140, 255) if closed else (255, 120, 0)
            cv2.line(canvas, uv[a], uv[b], color, 6, cv2.LINE_AA)
            dots.extend([(uv[a], closed), (uv[b], closed)])
        for point, closed in dots:
            cv2.circle(canvas, point, 7, (0, 200, 0) if closed else (50, 50, 255), -1, cv2.LINE_AA)
        yield canvas
