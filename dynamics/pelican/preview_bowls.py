"""Inspect RGB and projected joints on the same decoded training frames."""

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np

from .g2 import VIEWS


def read(path, index):
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i == index:
                return cv2.resize(frame.to_ndarray(format="bgr24"), (400, 300))
    raise ValueError(f"missing frame {index} in {path}")


def sheet(rows, output, fraction):
    images, seen = [], set()
    for row in rows:
        if row["source"] in seen or "skipped" in row or "error" in row:
            continue
        seen.add(row["source"])
        index = int((row["frame_nums"] - 1) * fraction)
        cells = []
        for view, *_ in VIEWS:
            paths = row if view == "cam_high" else row["views"][view]
            rgb = read(paths["rgb"], index)
            pose = read(paths["action_video"], index)
            mask = pose.min(axis=-1) < 185
            rgb[mask] = cv2.addWeighted(rgb, 0.18, pose, 0.82, 0)[mask]
            cells.append(rgb)
        title = np.full((36, 1200, 3), 26, np.uint8)
        cv2.putText(title, f'{row["uuid"]}    frame {index}    {row["geometry"]}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 1, cv2.LINE_AA)
        images.extend((title, np.hstack(cells)))
    if not images:
        raise ValueError("no examples")
    ok, image = cv2.imencode(".jpg", np.vstack(images), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("encoding failed")
    with output.open("xb") as f:
        f.write(image.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fraction", type=float, default=0.4)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("fraction must be in [0,1]")
    with args.manifest.open() as stream:
        sheet(map(json.loads, stream), args.output, args.fraction)
