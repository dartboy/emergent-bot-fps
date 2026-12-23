"""Extract nested recording folders and stream life-local chunks for imitation."""

import argparse
import functools
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np

# Vision shards are stored as zstd-compressed chunks of 64 rows (fix-up
# step 7): about 0.32 GB per hour of play instead of 8 GB raw; a chunk
# decodes in about 3 ms (DECISIONS, "Shard compression").
CODEC = {"name": "zstd", "level": 9, "chunk": 64}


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
    compress_vision(args.out.resolve())


def compress_vision(out: Path) -> None:
    """Replace each source's raw vision .npy with chunked zstd, streaming."""
    import zstandard

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("vision_codec"):
        return
    comp = zstandard.ZstdCompressor(level=CODEC["level"])
    raw_bytes = packed_bytes = 0
    for source in manifest["sources"]:
        raw = out / f"{source['id']}-vision.npy"
        v = np.load(raw, mmap_mode="r")
        offsets = [0]
        with open(out / f"{source['id']}-vision.zst", "wb") as f:
            for i in range(0, len(v), CODEC["chunk"]):
                blob = comp.compress(np.ascontiguousarray(v[i:i + CODEC["chunk"]]).tobytes())
                f.write(blob)
                offsets.append(offsets[-1] + len(blob))
        np.save(out / f"{source['id']}-vision-index.npy", np.asarray(offsets, np.int64))
        check = ChunkedVision(out, source["id"], len(v), CODEC["chunk"])
        if len(v) and not np.array_equal(check[len(v) - 1:len(v)], v[len(v) - 1:len(v)]):
            raise RuntimeError(f"compressed vision of source {source['id']} does not round-trip")
        raw_bytes += v.nbytes
        packed_bytes += offsets[-1]
        del v, check
        raw.unlink()
    manifest["vision_codec"] = CODEC
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    if raw_bytes:
        print(f"vision compressed {raw_bytes / 1e6:.0f} MB -> {packed_bytes / 1e6:.1f} MB ({raw_bytes / packed_bytes:.1f}x)")


class ChunkedVision:
    """Read-only `[n, 3, 96, 96, 4]` uint8 view of a chunked zstd shard.

    Supports `len()`, `.shape` and contiguous slices; keeps a few decoded
    chunks, never the whole shard."""

    ROW = (3, 96, 96, 4)

    def __init__(self, root: Path, source_id, rows: int, chunk: int):
        self.path = Path(root) / f"{source_id}-vision.zst"
        self.offsets = np.load(Path(root) / f"{source_id}-vision-index.npy")
        self.rows, self.chunk = rows, chunk
        self.shape = (rows, *self.ROW)
        self._read = functools.lru_cache(maxsize=3)(self._decode)

    def __len__(self) -> int:
        return self.rows

    def _decode(self, k: int) -> np.ndarray:
        import zstandard

        with open(self.path, "rb") as f:
            f.seek(int(self.offsets[k]))
            blob = f.read(int(self.offsets[k + 1] - self.offsets[k]))
        rows = min(self.chunk, self.rows - k * self.chunk)
        data = zstandard.ZstdDecompressor().decompress(blob, max_output_size=rows * int(np.prod(self.ROW)))
        return np.frombuffer(data, np.uint8).reshape(rows, *self.ROW)

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("ChunkedVision supports contiguous slices only")
        start, stop, _ = key.indices(self.rows)
        if stop <= start:
            return np.zeros((0, *self.ROW), np.uint8)
        parts = []
        for k in range(start // self.chunk, (stop - 1) // self.chunk + 1):
            lo, hi = k * self.chunk, k * self.chunk + self.chunk
            parts.append(self._read(k)[max(start, lo) - lo:min(stop, hi) - lo])
        return np.concatenate(parts)


@functools.lru_cache(maxsize=None)
def _codec(root: Path):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return manifest.get("vision_codec")


def decode(planes):
    """Rust features::decode_vision, [N,3,H,W,4] bytes to [N,10,H,W]."""
    a, b, c = planes.unbind(1)
    import torch

    v = torch.cat((a, b, c[..., :2]), -1).permute(0, 3, 1, 2).contiguous()
    v[:, 6] &= 1
    v[:, 7] &= 3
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
    state[:, [0, 4, 6, 32, 42, 44, 52, 54, 58, 66, 72]] *= -1
    state[:, 35:42] = state[:, 41:34:-1].copy()
    actions[:, [0, 2]] *= -1


def split(root, spec, seed, smoke=False, device_filter=None):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = dict(format="fps-bc-v2", policy_contract=spec["policy_contract"], obs_format=spec["observation_format"],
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


@functools.lru_cache(maxsize=32)
def _chunked(root: Path, source_id, rows: int, chunk: int) -> ChunkedVision:
    return ChunkedVision(root, source_id, rows, chunk)


def array(root, source, name):
    root = Path(root)
    codec = _codec(root) if name == "vision" else None
    if codec:
        return _chunked(root, source["id"], int(source["count"]), int(codec["chunk"]))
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
        state = np.zeros((*shape, 76), np.float32)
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
