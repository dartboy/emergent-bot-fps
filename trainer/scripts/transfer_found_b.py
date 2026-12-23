"""One-off, weights-only v2 -> v3 transfer. Run from trainer, outside any run."""
import argparse
import hashlib
from pathlib import Path

import torch
from arena_env import ArenaEnv
from fps_trainer.model import Policy, MARKER, VISION_SHAPE
from fps_trainer.export import export
from fps_trainer.train import check_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = root / "runs/foundation/found-b/milestones/final.pt"
    out = args.out.resolve()
    if any(out.is_relative_to(p) for p in (root / "runs", root.parent / "recordings")):
        parser.error("use a new folder outside runs and recordings")
    torch.set_num_threads(2)
    torch.manual_seed(23)
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        old = torch.load(f, map_location="cpu", weights_only=False)
    spec = ArenaEnv({"worlds": 1}).spec
    before = old["spec"]
    assert (before["policy_contract"], before["state_size"], before["logits_size"]) == (2, 52, 52)
    assert spec["state_features"][:52] == before["state_features"]
    assert spec["look_bins"] == before["look_bins"]
    assert old["iteration"] == 4071 and old["model_id"].startswith("foundation/found-b@")
    try:
        check_contract(before, spec)
    except ValueError as error:
        print("Ordinary loading refused:", error)
    else:
        raise RuntimeError("old checkpoint passed contract checks")

    original = Policy().eval()
    original.mlp[0] = torch.nn.Linear(52, 128)
    original.pi = torch.nn.Linear(256, 52)
    original.load_state_dict(old["model"])
    net = Policy().eval()
    weights = dict(old["model"])
    weights["mlp.0.weight"] = torch.nn.functional.pad(weights["mlp.0.weight"], (0, 24))
    for key in ("pi.weight", "pi.bias"):
        weights[key] = torch.cat([weights[key], net.state_dict()[key][MARKER]])
    net.load_state_dict(weights)
    with torch.no_grad():
        v, s, h = torch.rand(16, *VISION_SHAPE), torch.randn(16, 52), torch.randn(16, 256)
        a, value, memory = original.step(v, s, h)
        b, new_value, new_memory = net.step(v, torch.nn.functional.pad(s, (0, 24)), h)
        torch.testing.assert_close(a, b[:, :52])
        torch.testing.assert_close(value, new_value)
        torch.testing.assert_close(memory, new_memory)
        print("Max logit difference", (a - b[:, :52]).abs().max().item())
        print("Keep probability", b[0, MARKER].softmax(0)[0].item())

    out.mkdir(parents=True, exist_ok=False)
    transfer = dict(source=str(src), sha256=digest, model_id=old["model_id"],
                    changes="24 zero state columns, 12 zero marker rows, 99% Keep, no optimizer")
    training = dict(transfer=transfer, iteration=0, decisions=0)
    name = "found-b-hour-0"
    torch.save(dict(model=net.state_dict(), model_id=name, spec=spec, training=training,
                    transfer=transfer, iteration=0, decisions=0, episodes=0), out / "hour-0.pt")
    print(digest, export(net, out, spec, name, training))


if __name__ == "__main__":
    main()
