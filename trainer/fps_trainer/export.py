"""ONNX export with the model manifest (rebuild.md, "Manifest").

    uv run python -m fps_trainer.export runs/<run>/checkpoints/latest.pt [--out DIR]

Writes `<model_id basename>.onnx` and `manifest.json` into a folder of their own and
checks the ONNX graph against PyTorch with ONNX Runtime.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .runs import resolve
from .model import BUTTON_NAMES, HIDDEN_SIZE, LOGITS_SIZE, STATE_SIZE, VISION_SHAPE, ExportPolicy, Policy

OPSET = 18
MANIFEST_VERSION = 1

VISION_CHANNELS = [
    {"index": 0, "name": "proximity", "source": "A.r", "decode": "byte / 255"},
    {"index": 1, "name": "normal_right", "source": "A.g", "decode": "(byte - 128) / 127"},
    {"index": 2, "name": "normal_up", "source": "A.b", "decode": "(byte - 128) / 127"},
    {"index": 3, "name": "normal_backward", "source": "A.a", "decode": "(byte - 128) / 127"},
    {"index": 4, "name": "flow_right", "source": "B.r", "decode": "(byte - 128) / 127"},
    {"index": 5, "name": "flow_down", "source": "B.g", "decode": "(byte - 128) / 127"},
    {"index": 6, "name": "opponent_mask", "source": "B.b bit 0", "decode": "0 or 1"},
    {"index": 7, "name": "object_class", "source": "B.a bits 0-1", "decode": "0 empty, 1 ammo, 2 objective"},
    {"index": 8, "name": "body_spot", "source": "C.r", "decode": "byte / 255"},
    {"index": 9, "name": "head_spot", "source": "C.g", "decode": "byte / 255"},
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def trainer_commit() -> str:
    """HEAD, with `-dirty` when the working tree has uncommitted changes."""
    try:
        root = repo_root()
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
        return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def manifest(spec: dict[str, Any], model_id: str, onnx_file: str, training: dict[str, Any]) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "model_id": model_id,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "trainer_commit": trainer_commit(),
        "onnx_file": onnx_file,
        "opset": OPSET,
        "contracts": {
            "observation_format": spec["observation_format"],
            "state_layout": spec["state_layout"],
            "action_layout": spec["action_layout"],
            "policy_contract": spec["policy_contract"],
        },
        "tensors": [
            {"name": "vision", "shape": [1, *VISION_SHAPE], "dtype": "float32", "role": "input"},
            {"name": "state", "shape": [1, STATE_SIZE], "dtype": "float32", "role": "input"},
            {"name": "hidden_in", "shape": [1, HIDDEN_SIZE], "dtype": "float32", "role": "input"},
            {"name": "logits", "shape": [1, LOGITS_SIZE], "dtype": "float32", "role": "output"},
            {"name": "hidden_out", "shape": [1, HIDDEN_SIZE], "dtype": "float32", "role": "output"},
        ],
        "vision_channels": VISION_CHANNELS,
        "state_features": [{"index": i, **f} for i, f in enumerate(spec["state_features"])],
        "bot_settings": spec["bot_settings"],
        "action": {
            "marker_choices": spec["marker_choices"],
            "layout": {"move_mean": [0, 2], "move_log_spread": [2, 4], "look_x": [4, 25], "look_y": [25, 46], "buttons": [46, 52], "marker": [52, 64]},
            "look_bins": spec["look_bins"],
            "look_unit": "desired rate as a fraction of max_turn_rate",
            "log_spread_clamp": spec["log_spread"],
            "buttons": BUTTON_NAMES,
        },
        "hidden_size": spec["hidden_size"],
        "clock": {
            "tick_rate": spec["tick_rate"],
            "decision_rate": spec["tick_rate"] / spec["decision_every"],
            "capture_every_ticks": spec["decision_every"],
        },
        "sensor": spec["sensor"],
        "training": {
            "sim_version": spec["sim_version"],
            "mapgen_version": spec["mapgen_version"],
            **training,
        },
    }


def export(net: Policy, folder: Path, spec: dict[str, Any], model_id: str, training: dict[str, Any]) -> Path:
    """Export `net` to `folder/<model_id basename>.onnx` + `folder/manifest.json`; returns the ONNX path."""
    folder.mkdir(parents=True, exist_ok=True)
    # The exporter warns about optional packages (torchvision, triton) it does not need.
    for name in ("torch.onnx", "torch.utils.flop_counter"):
        logging.getLogger(name).setLevel(logging.ERROR)
    onnx_path = folder / f"{Path(model_id).name}.onnx"
    module = ExportPolicy(net).to("cpu").eval()
    g = torch.Generator().manual_seed(0)
    args = (
        torch.rand(1, *VISION_SHAPE, generator=g),
        torch.randn(1, STATE_SIZE, generator=g),
        torch.randn(1, HIDDEN_SIZE, generator=g) * 0.5,
    )
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(onnx_path),
            input_names=["vision", "state", "hidden_in"],
            output_names=["logits", "hidden_out"],
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            verbose=False,
        )
        want = [t.numpy() for t in module(*args)]
    check_onnx(onnx_path, args, want)
    m = manifest(spec, model_id, onnx_path.name, training)
    (folder / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return onnx_path


def check_onnx(path: Path, args, want: list[np.ndarray], rtol: float = 1e-3, atol: float = 1e-4) -> None:
    # onnxruntime and PyTorch sum in different orders, so float32 rounding
    # differs and grows with the weights' magnitude: allow a relative error on
    # top of the absolute one. A broken export is off by far more than this.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits", "hidden_out"], {"vision": args[0].numpy(), "state": args[1].numpy(), "hidden_in": args[2].numpy()})
    for name, a, b in zip(("logits", "hidden_out"), got, want):
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            err = float(np.abs(a - b).max())
            raise RuntimeError(f"ONNX {name} differs from PyTorch by {err:.2e}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", help="output folder (default: <run>/export/<model_id>)")
    args = ap.parse_args()
    ref = resolve(args.checkpoint)
    ckpt = torch.load(ref.path, map_location="cpu", weights_only=False)
    net = Policy()
    net.load_state_dict(ckpt["model"])
    model_id = ckpt["model_id"]
    run_dir = ref.folder
    out = Path(args.out) if args.out else run_dir / "export" / model_id
    path = export(net, out, ckpt["spec"], model_id, ckpt["training"])
    print(f"wrote {path} and {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
