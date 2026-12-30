"""Read a Pelican console.log via the IAII CLI. Only serve numeric readings on loopback."""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
import threading
import time

EARLY = re.compile(r"Iteration (\d+): Hit counter: \d+/\d+ \| Loss: (\S+) \| Time: ([\d.]+)s")
REGULAR = re.compile(r"(\d+) : iter_speed ([\d.]+) seconds per iteration \| Loss: (\S+)")
STAMP = re.compile(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\|")


def parse(line):
    stamp = STAMP.search(line)
    if not stamp or "iter_speed.py" not in line:
        return
    if match := EARLY.search(line):
        step, loss, seconds = match.groups()
    elif match := REGULAR.search(line):
        step, seconds, loss = match.groups()
    else:
        return
    value = float(loss)
    return dict(step=int(step), time=stamp[1], seconds=float(seconds),
                loss=value if math.isfinite(value) else None)


def read(args, path, offset):
    cmd = [args.node, "scripts/iaii.mjs", "read", "platform:" + str(path), "--notebook",
           args.notebook, "--detail", "--offset", str(offset), "--max-bytes", "12000"]
    result = subprocess.run(cmd, cwd=args.skill, check=True, capture_output=True, timeout=45)
    reply = json.loads(result.stdout.splitlines()[-1])
    data = reply.get("data") or {}
    if (not reply.get("ok") or not data.get("mountVerified") or data.get("storageId") != args.storage
            or data.get("offset") != offset or data.get("notebookPath") != str(path)
            or len(data["content"].encode()) != data["nextOffset"] - offset):
        raise ValueError("Unexpected log source or incomplete transfer")
    return data


def now():
    return datetime.now(timezone.utc).isoformat()


def poll(args, state):
    offset, rest, series, saved = 0, "", {}, 0
    while True:
        try:
            while True:
                data = read(args, args.run / "console.log", offset)
                rows = (rest + data["content"]).split("\n")
                rest = rows.pop()
                for line in rows:
                    point = parse(line)
                    if point:
                        series[point["step"]] = point
                offset = data["nextOffset"]
                state.update(points=[series[k] for k in sorted(series)], checked=now(),
                             modified=int(data["mtimeNs"]) // 1_000_000, error=False)
                if data["eof"] or not data["bytesRead"]:
                    break
            step = max(series, default=0)
            if (not saved and step) or step >= saved + args.interval:
                marker = read(args, args.run / "checkpoints/latest_checkpoint.txt", 0)
                m = re.fullmatch(r"iter_(\d+)", marker["content"].strip())
                if m:
                    saved = int(m[1])
                    state["saved"] = saved
            if step >= args.total and saved >= args.total:
                break
        except Exception as exc:
            print(now(), type(exc).__name__, flush=True)
            state["error"] = True
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("notebook", "storage", "job", "node"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--skill", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18244)
    parser.add_argument("--total", type=int, default=10000)
    parser.add_argument("--interval", type=int, default=1000)
    args = parser.parse_args()
    state = dict(job=args.job, total=args.total, interval=args.interval, points=[], saved=0)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = Path(__file__).with_suffix(".html").read_bytes()
                mime = "text/html"
            elif self.path == "/api":
                body = json.dumps(state.copy(), allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        threading.Thread(target=poll, args=(args, state), daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
