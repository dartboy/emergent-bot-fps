"""Evaluate the transferred checkpoint without training or writing to runs."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from arena_env import ArenaEnv
from fps_trainer.dataset import decode
from fps_trainer.model import Policy, STATE_SIZE, HIDDEN_SIZE
from fps_trainer.train import check_contract


def fixed(net, dest, *options):
    # The Rust example owns both the scenario and sampling. The binary pipe
    # carries only first-of-life, packed vision, state and the reply logits.
    root = Path(__file__).resolve().parents[2]
    exe = root / "target/release/examples" / ("feel.exe" if sys.platform == "win32" else "feel")
    with (dest / "scores.csv").open("xb") as scores, subprocess.Popen(
            [exe, "--external", *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=scores) as proc:
        h = torch.zeros(1, HIDDEN_SIZE)
        while first := proc.stdout.read(1):
            if first[0]:
                h.zero_()
            planes = np.frombuffer(proc.stdout.read(3*96*96*4), np.uint8).copy()
            state = np.frombuffer(proc.stdout.read(STATE_SIZE*4), "<f4").copy()
            vision = decode(torch.from_numpy(planes.reshape(1, 3, 96, 96, 4)))
            logits, _, h = net.step(vision, torch.from_numpy(state[None]), h)
            proc.stdin.write(logits.numpy().astype("<f4").tobytes())
            proc.stdin.flush()
        if proc.wait():
            raise RuntimeError("feel example failed, check scores.csv")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = Policy().eval()
    net.load_state_dict(ck["model"])
    args.dest.mkdir(parents=True, exist_ok=False)
    for name, inertia, delay in (("instant", False, False), ("inertia", True, False), ("delayed", True, True)):
        env = ArenaEnv(dict(worlds=1, match_seconds=12, seed=23, inertia=inertia, perception_delay=delay,
                            actors=[dict(policy="external", temperature=0), dict(policy="scripted", temperature=0)]))
        check_contract(ck["spec"], env.spec)
        o = env.reset()
        env.record_next(0, {"model_id": ck["model_id"], "mode": name})
        h = torch.zeros(2, HIDDEN_SIZE)
        for _ in range(500):
            h[o.first != 0] = 0
            logits, _, h = net.step(torch.from_numpy(o.vision), torch.from_numpy(o.state), h)
            o = env.step(logits.numpy())
            if o.done[0] and env.save_recordings(args.dest, name):
                break
        else:
            raise RuntimeError("missing recording")
    fixed(net, args.dest)


if __name__ == "__main__":
    main()
