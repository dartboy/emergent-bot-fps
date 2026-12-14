"""Extract nested recording folders and stream life-local chunks for imitation."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np


def extract():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("out", type=Path)
    args, options = parser.parse_known_args()
    paths = sorted(p.resolve() for p in args.recordings.rglob("*.json") if p.is_file())
    if not paths:
        parser.error("no JSON recordings found")
    root = Path(__file__).resolve().parents[2]
    # Avoid the Windows command line length limit for large archives.
    subprocess.run(
        ["cargo", "run", "--locked", "--release", "--target-dir", "target", "-p",
         "replay", "--", "extract", "--stdin", "--out", str(args.out.resolve()), *options],
        cwd=root, input="".join(f"{p}\n" for p in paths), encoding="utf-8", check=True,
    )


def decode(planes):
    """Rust features::decode_vision, [N,3,H,W,4] bytes to [N,10,H,W]."""
    a, b, c = planes.unbind(1)
    import torch

    v = torch.cat((a, b, c[..., :2]), -1).permute(0, 3, 1, 2).contiguous()
    v[:, 6:8] &= 1
    v = v.float()
    v[:, 0] /= 255
    v[:, 1:6].sub_(128).div_(127)
    v[:, 8:] /= 255
    return v


def mirror(vision, state, actions):
    """Mirror a whole chunk in place, before decoding the packed planes."""
    vision[:] = vision[:, :, :, ::-1, :].copy()
    # Signed byte x encodes as 128 + round(127*x). Zero byte is unused.
    for plane, channel in ((0, 1), (1, 0)):
        x = vision[:, plane, :, :, channel]
        np.negative(x, out=x)
    # Right velocity, sin yaw, delta yaw, damage sin, previous strafe/look x.
    state[:, [0, 4, 6, 32, 42, 44]] *= -1
    state[:, 35:42] = state[:, 41:34:-1].copy()
    actions[:, [0, 2]] *= -1


def split(root, spec, seed, smoke=False, device_filter=None):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = dict(format="fps-bc-v1", obs_format=spec["observation_format"],
                    sim_version=spec["sim_version"], mapgen_version=spec["mapgen_version"],
                    window=spec["decision_every"])
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{key} mismatch: dataset {manifest.get(key)}, expected {value}")
    sources = [s for s in manifest["sources"]
               if not device_filter or s["meta"].get("input_device") == device_filter]
    if not sources:
        raise ValueError("no matching recordings")
    if smoke:
        if len(sources) != 1:
            raise ValueError("smoke mode needs exactly one source")
        return manifest, sources, []
    if any(s["meta"]["source"] != "human" for s in sources):
        raise ValueError("synthetic data requires --smoke")
    matches = sorted({s["match"] for s in sources})
    if len(matches) < 2:
        raise ValueError("need two distinct matches or --smoke for one recording")
    random.Random(seed).shuffle(matches)
    held = set(matches[:max(1, round(len(matches) * 0.1))])
    return (manifest, [s for s in sources if s["match"] not in held],
            [s for s in sources if s["match"] in held])


def array(root, source, name):
    return np.load(root / f"{source['id']}-{name}.npy", mmap_mode="r")


def chunks(root, sources, length=64, burn=16):
    for source in sources:
        flags = array(root, source, "flags")
        if (len(flags) != source["count"] or not flags[0, 1] or not flags[:, 2].all()
                or not (flags[:, 3] == source["id"]).all()):
            raise ValueError(f"invalid flags for {source['file']}")
        starts = [*np.flatnonzero(flags[:, 1]).tolist(), len(flags)]
        for first, end in zip(starts, starts[1:]):
            for t in range(first, end, length):
                yield source, max(first, t - burn), t, min(end, t + length)


def batches(root, items, batch_size, burn, rng=None):
    """Left-pad burn-in and right-pad targets. Each row starts with fresh memory."""
    import torch

    if rng is not None:
        rng.shuffle(items)
    for offset in range(0, len(items), batch_size):
        group = items[offset:offset + batch_size]
        shape = (len(group), burn + max(end - t for _, _, t, end in group))
        vision = np.zeros((*shape, 3, 96, 96, 4), np.uint8)
        state = np.zeros((*shape, 52), np.float32)
        actions = np.zeros((*shape, 10), np.float32)
        valid = np.zeros(shape, bool)
        for i, (source, start, t, end) in enumerate(group):
            sl = (i, slice(burn - (t - start), burn + end - t))
            for dest, name in ((vision, "vision"), (state, "state"), (actions, "actions")):
                dest[sl] = array(root, source, name)[start:end]
            valid[sl] = True
            if rng is not None and rng.random() < 0.5:
                mirror(vision[sl], state[sl], actions[sl])
        yield tuple(map(torch.from_numpy, (vision, state, actions, valid)))


if __name__ == "__main__":
    extract()
