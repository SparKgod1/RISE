"""Single-GPU Pelican service. Run from the upstream Pelican-Sim1.0 working directory."""

import argparse
import os
from pathlib import Path

from .online import Simulator
from .rig import Rig
from .transport import Server


def load_pipeline(args):
    ckpt = args.checkpoint.resolve(strict=True)
    vae = args.vae.resolve(strict=True)
    if args.cpu_probe:
        from .cpu_probe import TwoBlockProbe

        return TwoBlockProbe(ckpt, vae)
    from cosmos_predict2._src.predict2.action.inference.action_inject_pipeline import ActionInjectInferencePipeline

    return ActionInjectInferencePipeline(
        ckpt_path=str(ckpt),
        experiment_opts=["model.config.state_t=4", f"++model.config.tokenizer.vae_pth={vae}"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rig", "checkpoint", "vae", "socket"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-probe", action="store_true", help="two-block CPU wiring check only")
    parser.add_argument("--once", action="store_true", help="handle one request, then exit")
    args = parser.parse_args()
    if os.path.lexists(args.socket):
        parser.error("use a fresh path in a private directory for the socket")
    rig = Rig(args.rig)
    pipe = load_pipeline(args)
    simulator = Simulator(pipe, rig, steps=args.steps, guidance=args.guidance, seed=args.seed)
    os.umask(0o077)
    with Server(args.socket, simulator, probe=args.cpu_probe) as server:
        try:
            print(f"Ready: {args.socket} ({type(pipe).__name__})", flush=True)
            if args.once:
                server.timeout = 600
                server.handle_request()
            else:
                server.serve_forever()
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
