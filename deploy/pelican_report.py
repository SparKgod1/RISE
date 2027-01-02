"""Verify local G2 validation shards, then produce a portable report next to the videos."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import subprocess

VIEWS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def check_video(path, columns, fps):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path),
    ])
    stream, = json.loads(probe)["streams"]
    num, den = map(int, stream["avg_frame_rate"].split("/"))
    if (stream["width"], stream["height"], int(stream["nb_frames"])) != (640 * columns, 524, 13):
        raise ValueError(f"unexpected canvas or frame count for {path}")
    if not math.isclose(num / den, fps):
        raise ValueError(f"unexpected frame rate for {path}")


def collect(root, shards, expected):
    rows = []
    seen = set()
    protocol = None
    for i in range(shards):
        folder = root / f"shard-{i}"
        lines = (folder / "metrics.jsonl").read_text().splitlines()
        if not lines or len(lines) != len(list(folder.glob("*.mp4"))):
            raise ValueError(f"missing or extra videos under {folder}")
        for line in lines:
            r = json.loads(line)
            uid = r["uuid"]
            if not uid or uid in seen or Path(uid).name != uid:
                raise ValueError(f"duplicate or invalid clip {uid}")
            seen.add(uid)
            config = [r[k] for k in ("steps", "release", "checkpoints", "guidance", "num_steps", "fps", "prompt")]
            if protocol is not None and protocol != config:
                raise ValueError(f"mixed evaluation settings for {uid}")
            protocol = config
            ids = r["frame_ids"]
            if len(ids) != 13 or any((b - a) * r["fps"] != 30 for a, b in zip(ids, ids[1:])):
                raise ValueError(f"unexpected frame indices for {uid}")
            names = ["Pretrained", *(f"Step {s:,} EMA" for s in r["steps"]), "Repeat anchor"]
            if list(r["scores"]) != names:
                raise ValueError(f"unexpected checkpoint labels for {uid}")
            for label, metrics in r["scores"].items():
                if set(metrics) != set(VIEWS):
                    raise ValueError(f"incomplete views for {uid} / {label}")
                for scores in metrics.values():
                    mae, mse, psnr = (scores[k] for k in ("mae", "mse", "psnr_db"))
                    if not (0 <= mae <= 255 and mae ** 2 <= mse + 1e-6 and 0 < mse <= 255 ** 2):
                        raise ValueError(f"invalid pixel error for {uid}")
                    if not math.isclose(psnr, 10 * math.log10(255 ** 2 / mse), abs_tol=1e-5):
                        raise ValueError(f"PSNR mismatch for {uid}")
            video = folder / (uid + ".mp4")
            check_video(video, len(names), r["fps"])
            r["video"] = video.relative_to(root).as_posix()
            rows.append(r)
    if Counter(r["domain"] for r in rows) != expected:
        raise ValueError("incomplete real/sim coverage")
    return sorted(rows, key=lambda r: (r["domain"], r["uuid"]))


def average(row, name, metric, view=None):
    scores = row["scores"][name]
    return mean(scores[v][metric] for v in ([view] if view else VIEWS))


def summarize(rows):
    names = list(rows[0]["scores"])
    result = []
    for domain in ("real", "sim"):
        items = [r for r in rows if r["domain"] == domain]
        for group in ("all", *VIEWS):
            view = None if group == "all" else group
            for name in names:
                by_source = defaultdict(list)
                for row in items:
                    by_source[row["source"]].append(average(row, name, "mae", view))
                values = {k: mean(average(r, name, k, view) for r in items) for k in ("mae", "mse", "psnr_db")}
                wins = {f"wins_vs_{ref}": sum(average(r, name, "mae", view) < average(r, ref, "mae", view)
                                              for r in items) for ref in names}
                result.append(dict(domain=domain, view=group, model=name, clips=len(items),
                                   recordings=len(by_source), **values,
                                   recording_mae=mean(mean(v) for v in by_source.values()), **wins))
    return result


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(root, rows):
    table = summarize(rows)
    write_csv(root / "summary.csv", table)
    detail = [dict(domain=r["domain"], uuid=r["uuid"], source=r["source"], start=r["frame_ids"][0],
                   end=r["frame_ids"][-1], seed=r["seed"], model=name, view=view, **metrics)
              for r in rows for name, cameras in r["scores"].items() for view, metrics in cameras.items()]
    write_csv(root / "per_view.csv", detail)
    titles = {"Pretrained": "预训练", "Repeat anchor": "重复首帧"}
    titles.update({f"Step {s:,} EMA": f"{s:,} 步" for s in rows[0]["steps"]})
    public = [{k: r[k] for k in ("domain", "uuid", "frame_ids", "scores", "video")} for r in rows]
    data = json.dumps(dict(clips=public, stats=table, labels=titles, fps=rows[0]["fps"]),
                      allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    with (root / "index.html").open("x") as stream:
        stream.write(template.replace("/*REPORT_DATA*/null", data))
    for r in table:
        if r["view"] == "all":
            print(r["domain"], r["model"], f"MAE {r['mae']:.3f} | PSNR {r['psnr_db']:.2f} dB",
                  f"| MAE by recording {r['recording_mae']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("real", "sim", "shards"):
        parser.add_argument("--" + arg, type=int, required=True)
    args = parser.parse_args()
    render(args.root, collect(args.root, args.shards, {"real": args.real, "sim": args.sim}))
