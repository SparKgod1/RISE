"""Export the exact five-source bowl training split and the measured fixed G2 rig."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .g2 import load_joints


REAL = {"bowl_rand_lerobot": 144, "bowl5_lerobot": 89, "bowl6_lerobot": 40,
        "bowl2_fix_lerobot": 63, "bowl_fix_lerobot": 57}
SIM = {"simbc": 545, "dagger": 526, "f2s": 70}


def select(records):
    rows = []
    seen = set()
    for record in records:
        source = record["data_source"]
        if source not in REAL or record["split"] != "train":
            continue
        index = int(record["index"])
        key = source, index
        path = Path(record["parquet"])
        if (key in seen or index < 0 or path.parents[2].name != source
                or path.name != f"episode_{index:06d}.parquet"):
            raise ValueError(f"duplicate or inconsistent training ID: {key}")
        seen.add(key)
        rows.append(dict(source=source, index=index, frames=int(record["length"])))
    if Counter(row["source"] for row in rows) != REAL:
        raise ValueError("unexpected real G2 training split")
    return rows


def export(environment, manifest, output):
    rows = select(json.loads(manifest.read_text())["records"])
    pose = environment / "PLUS/bowl_stack/robot_data/init_pose.json"
    values = json.loads(pose.read_text())["measured_joint_positions_rad"]
    fixed = {k: v for k, v in values.items() if "_body_joint" in k or "_head_joint" in k}
    if len(fixed) != 8:
        raise ValueError("expected five body and three head joints")
    root = environment / "calibration"
    rig = dict(fixed=fixed, mounts=json.loads((root / "effective_mounts.json").read_text()),
               intrinsics=json.loads((root / "intrinsics.json").read_text())["calibration"],
               joints=load_joints(environment / "assets/g2/robot_fixed.usda"))
    output.mkdir(exist_ok=False)
    (output / "real.json").write_text(json.dumps(rows))
    (output / "rig.json").write_text(json.dumps(rig, default=lambda a: a.tolist(), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("environment", "manifest", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    opts = parser.parse_args()
    export(opts.environment, opts.manifest, opts.output)
