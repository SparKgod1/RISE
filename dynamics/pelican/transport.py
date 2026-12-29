"""Private local inference transport between the OpenPI and Cosmos environments."""

import io
import socket
import socketserver
import struct
import traceback

import numpy as np

from .online import NAMES, split_views


def send(stream, **fields):
    buf = io.BytesIO()
    np.savez(buf, **fields)
    stream.write(struct.pack("!I", buf.tell()))
    stream.write(buf.getbuffer())
    stream.flush()


def receive(stream):
    size, = struct.unpack("!I", stream.read(4))
    if not 0 < size <= 64 * 1024**2:
        raise ValueError("invalid Pelican message size")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("truncated Pelican message")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class Client:
    def __init__(self, path, timeout=1800, *, probe=False):
        self.probe = probe
        self.path = str(path)
        self.timeout = timeout

    def predict(self, views, poses, prompt, stride):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(self.timeout)
            conn.connect(self.path)
            with conn.makefile("rwb") as stream:
                send(stream, probe=self.probe, **dict(zip(NAMES, views, strict=True)), poses=poses, prompt=prompt, stride=stride)
                output = receive(stream)
        if "error" in output:
            raise RuntimeError(f"Pelican inference failed: {output['error'].item()}")
        frames = output["frames"]
        if len(frames) != len(poses) - 1:
            raise ValueError("prediction count does not match pose timestamps")
        split_views(frames)
        return frames


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            data = receive(self.rfile)
            if data['probe'].item() != self.server.probe:
                raise ValueError('Pelican production/probe mode mismatch')
            result = self.server.simulator.predict(
                [data[k] for k in NAMES], data["poses"], data["prompt"].item(), data["stride"].item()
            )
        except Exception as exc:
            traceback.print_exc()
            send(self.wfile, error=str(exc))
            return
        send(self.wfile, frames=result)


class Server(socketserver.UnixStreamServer):
    def __init__(self, path, simulator, *, probe=False):
        self.probe = probe
        self.simulator = simulator
        super().__init__(str(path), Handler)
