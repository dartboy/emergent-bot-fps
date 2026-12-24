"""Run after building replay, the Python extension and client WASM."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from arena_env import ArenaEnv


root = Path(__file__).resolve().parents[2]
replay = root / "target/release" / ("replay.exe" if sys.platform == "win32" else "replay")
with TemporaryDirectory(dir=root / "target") as folder:
    for mode, inertia, delay in (("instant", False, False), ("inertia", True, False), ("delayed", True, True)):
        env = ArenaEnv(dict(worlds=1, match_seconds=2, seed=17, inertia=inertia, perception_delay=delay,
                            actors=[dict(policy="external", temperature=0), dict(policy="random", temperature=1)]))
        o = env.reset()
        env.record_next(0)
        decisions = []
        for i in range(80):
            logits = np.zeros((2, 64), np.float32)
            logits[0, 24 if i % 10 < 5 else 4] = 8
            logits[0, 45 if i % 14 < 7 else 25] = 8
            logits[0, 46:48] = 6
            logits[0, 52+i%12] = 7
            assert o.valid[0] and np.isfinite(o.state[0, 61:]).all()
            if i >= 40:
                decisions.append(dict(state=o.state[0].tolist(), logits=logits[0].tolist()))
            o = env.step(logits)
            assert o.act_marker[0] == i%12
        _, _, recording = env.take_recordings()[0]
        data = json.loads(recording)
        assert len(data["hashes"]) == 120
        data["test_decisions"] = decisions
        path = Path(folder) / (mode + ".json")
        path.write_text(json.dumps(data))
        subprocess.run([replay, "verify", path], check=True)
        subprocess.run(["node", "tests/parity.mjs", path], cwd=root / "client", check=True)
