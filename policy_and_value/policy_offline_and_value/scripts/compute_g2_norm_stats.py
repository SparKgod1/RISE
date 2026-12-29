"""Compute G2 OpenPI statistics on CPU from Parquet. No model or video decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi_value.shared import g2


def statistics(values):
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64)
    low, high = np.quantile(values, [0.01, 0.99], axis=0)
    # A rare gripper movement can fall completely outside the middle 98%.
    narrow = high - low < 1e-4
    low = np.where(narrow, values.min(axis=0), low)
    high = np.where(narrow, values.max(axis=0), high)
    # Keep stationary channels near zero after normalization, without a tiny denominator.
    fixed = high - low < 1e-4
    low = np.where(fixed, mean - 0.001, low)
    high = np.where(fixed, mean + 0.001, high)
    return {k: v.tolist() for k, v in (("mean", mean), ("std", std), ("q01", low), ("q99", high))}


def compute(root: Path):
    root = root.resolve(strict=True)
    info = json.loads((root / "meta/info.json").read_text())
    g2.validate_info(info)
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    if len(episodes) != info["total_episodes"] or sum(e["length"] for e in episodes) != info["total_frames"]:
        raise ValueError("Inconsistent G2 episode/frame counts")
    # Use exactly the same minimum length as CustomLeRobotDataset.
    episodes = [e for e in episodes if e["length"] >= g2.MIN_EPISODE_LENGTH]
    n = sum(e["length"] for e in episodes)
    if not n:
        raise ValueError("No usable G2 episodes")
    arrays = {k: np.empty((n, g2.DIM), dtype=np.float32) for k in g2.COLUMNS}
    offset = 0
    for episode in episodes:
        index = episode["episode_index"]
        path = root / info["data_path"].format(
            episode_index=index, episode_chunk=index // info["chunks_size"]
        )
        table = pq.ParquetFile(path).read(columns=list(g2.COLUMNS.values()), use_threads=False)
        if len(table) != episode["length"]:
            raise ValueError(f"Frame count mismatch in {path}")
        for key, column in g2.COLUMNS.items():
            arrays[key][offset : offset + len(table)] = g2.joint16(table[column].to_pylist(), f"{path} {column}")
        offset += len(table)

    print(f"{root}: {len(episodes)} episodes, {n} frames")
    return {key: statistics(values) for key, values in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--assets-dir", required=True, type=Path)
    args = parser.parse_args()
    stats = compute(args.dataset)
    path = args.assets_dir / g2.ASSET_ID / "norm_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        json.dump({"norm_stats": stats}, output, allow_nan=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
