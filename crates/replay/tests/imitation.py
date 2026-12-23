"""From trainer/, run python ../crates/replay/tests/imitation.py."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import arena_env
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "trainer"))
from fps_trainer import bc, dataset, model


def check(tmp):
    recordings = tmp / "recordings"
    nested = recordings / "nested"
    nested.mkdir(parents=True)
    subprocess.run(["cargo", "test", "--locked", "--release", "--target-dir", "target",
                    "-p", "replay", "extract::tests"], cwd=ROOT, check=True,
                   env=dict(os.environ, FPS_BC_FIXTURE=str(nested)))
    fixture = json.loads((nested / "held.json").read_text())
    bad = dict(fixture, hashes=["wrong", *fixture["hashes"][1:]])
    (recordings / "bad.json").write_text(json.dumps(bad))
    data = tmp / "data"
    subprocess.run([sys.executable, "-m", "fps_trainer.dataset", str(recordings), str(data),
                    "--allow-synthetic", "--idle-seconds", "0.1"], check=True)
    spec = arena_env.ArenaEnv({"worlds": 1}).spec
    manifest, [source], val = dataset.split(data, spec, 42, smoke=True)
    assert not val and manifest["skipped"] == 1
    # Duplicate exports of the same match must remain together.
    mock = dict(manifest, sources=[dict(match=m, meta=dict(source="human"))
                                   for m in ("a", "a", "b")])
    (tmp / "manifest.json").write_text(json.dumps(mock))
    _, train, val = dataset.split(tmp, spec, 42)
    assert train and val and {s["match"] for s in train}.isdisjoint(s["match"] for s in val)
    flags = dataset.array(data, source, "flags").copy()
    np.testing.assert_array_equal(flags[:, 0], [0, 3, 6, 18, 21, 24, 27, 30, 33, 36])
    np.testing.assert_array_equal(np.flatnonzero(flags[:, 1]), [0, 3])
    vision, state, actions = [dataset.array(data, source, key)[:].copy()
                              for key in ("vision", "state", "actions")]
    ref = np.fromfile(nested / "reference.bin", "<f4").reshape(-1, 10*96*96+76)[flags[:, 0]//3]
    decoded = dataset.decode(torch.from_numpy(vision)).flatten(1).numpy()
    np.testing.assert_array_equal(decoded, ref[:, :-76])
    np.testing.assert_array_equal(state, ref[:, -76:])
    np.testing.assert_allclose(actions[:, 2:4]/3, np.tile([0.17, -0.05], (len(flags), 1)))
    bins = torch.tensor(spec["look_bins"])
    target = bc.soft_bins(torch.from_numpy(actions[:, 2:4])/3, bins)
    torch.testing.assert_close(target @ bins, torch.from_numpy(actions[:, 2:4])/3)
    logits = torch.randn(len(flags), 64)
    y = torch.from_numpy(actions)
    loss, _ = bc.objective(logits, y, bins, 3)
    lp, _ = model.score(logits, y[:, :2], target.argmax(-1), y[:, 4:], torch.zeros(len(flags), dtype=torch.long), 1.)
    # Human demonstrations have no guess labels.
    keep = logits[:, model.MARKER].log_softmax(-1)[:, 0]
    torch.testing.assert_close(loss, -(lp - keep).mean())
    dataset.mirror(vision, state, actions)
    np.testing.assert_array_equal(state[:, 44], -ref[:, -76 + 44])
    np.testing.assert_array_equal(dataset.decode(torch.from_numpy(vision))[:, 4],
                                  -decoded.reshape(-1, 10, 96, 96)[:, 4, :, ::-1])
    dataset.mirror(vision, state, actions)
    np.testing.assert_array_equal(state, ref[:, -76:])
    out = tmp / "run"
    cmd = [sys.executable, "-m", "fps_trainer.bc", "--data", str(data), "--out", str(out),
           "--smoke", "--epochs", "5", "--length", "4", "--burn", "2", "--batch", "3"]
    if "--export" in sys.argv:
        cmd.append("--export")
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    print(result.stdout)
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"epoch"')]
    assert rows[-1]["train"]["nll"] < rows[0]["train"]["nll"]
    saved = torch.load(out / "bc.pt", map_location="cpu", weights_only=True)
    assert saved["bc"]["validation"] is None
    torch.manual_seed(42)
    net = model.Policy()
    torch.testing.assert_close(net.v.weight, saved["model"]["v.weight"])
    assert saved["model"]["cnn.0.bias"].abs().max() > 0
    net.load_state_dict(saved["model"])
    if "--export" in sys.argv:
        assert (out / "export" / "manifest.json").is_file()
    print("Rust parity, labels, gaps, mirror, score, loss decrease and checkpoint passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as folder:
        check(Path(folder))
