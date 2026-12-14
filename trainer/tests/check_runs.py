"""Run from trainer/ with python tests/check_runs.py. No torch or sim needed."""

import io
import itertools
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fps_trainer import cli, config, runs


def rejects(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"accepted {args}")


def check_keep():
    saved = dict(model=1, optimizer=2, iteration=3, decisions=4, episodes=5, env_steps=6,
                 league=7, rng=8, anchor=9, spec=10)
    for opt, counters, league in itertools.product((False, True), repeat=3):
        names = itertools.compress(("optimizer", "counters", "league"), (opt, counters, league))
        value = ",".join(names)
        state = runs.fork_state(saved, runs.parse_keep(value) if value else set())
        assert state["model"] == 1 and state["spec"] == 10
        assert ("optimizer" in state) == opt and ("league" in state) == league
        for key in ("iteration", "decisions", "episodes", "env_steps"):
            assert (key in state) == counters
        assert "rng" not in state and "anchor" not in state
    rejects(ValueError, runs.parse_keep, "optimizer,other")
    rejects(ValueError, runs.fork_state, {"model": 1}, {"counters"})


def check_config():
    for path in Path("configs").glob("*.toml"):
        config.load(path)
    values = runs.overrides(['run.program="exp"', "env.map.size_weights=[1,2,3]", "run.export=false"])
    cfg = config.load(None, values)
    assert cfg["env"]["map"]["size_weights"] == [1, 2, 3] and cfg["run"]["export"] is False
    rejects(ValueError, config.load, None, {"run.program": "typo"})
    rejects(ValueError, runs.overrides, ["run.program=exp"])
    assert runs.config_diff({"a": {"b": 1, "c": 2}, "d": True}, {"a": {"b": 1, "e": [1]}, "d": False}) == {
        "a.c": {"before": 2, "after": None}, "a.e": {"before": None, "after": [1]},
        "d": {"before": True, "after": False}}


class FakeTrainer:
    stop = False

    def __init__(self, cfg, folder, run_id, state, **kwargs):
        self.info = dict(config=cfg, training=dict(run_id=run_id), model=1, **kwargs)
        self.info.pop("source")
        self.folder = folder
        if kwargs["resume"]:
            assert state["iteration"] == 12
        elif kwargs["parent"]:
            assert "optimizer" not in state and "iteration" not in state
            assert kwargs["diff"]["env.worlds"]["after"] == cfg["env"]["worlds"]
            if run_id == "misc/second":
                assert state["anchor"]["path"].endswith("it000012.pt")

    def run(self):
        folder = self.folder / "checkpoints"
        folder.mkdir(exist_ok=True)
        for name, iteration in (("it000006", 6), ("it000012", 12), ("latest", 12)):
            (folder / (name + ".pt")).write_text(json.dumps(dict(self.info, iteration=iteration, env_steps=1)))


def load(file, **kwargs):
    return json.loads(Path(file).read_text())


def check_layout(root):
    for i in (1, 2):
        assert runs.create(config.load(None), "test.toml") == root / f"misc/test-{i}"
    rejects(ValueError, runs.create, config.load(None, {"run.name": "../bad"}), "test.toml")
    with patch.dict(sys.modules, torch=sys.modules[__name__]):
        for command in ("new configs/smoke.toml",
                        "fork misc/smoke@it6 configs/smoke.toml --name first --set env.worlds=4 ppo.lr=0.01",
                        "fork misc/smoke configs/smoke.toml --name second --anchor misc/smoke --set env.worlds=8",
                        "resume misc/first"):
            cli.launch(cli.arguments(command.split()), FakeTrainer)
        rejects(ValueError, cli.launch, cli.arguments(["new", "configs/smoke.toml"]), FakeTrainer)
    args = cli.arguments(["configs/smoke.toml", "--init", "bc.pt", "--worlds", "4", "--iterations", "8"])
    assert args.command == "fork" and args.ref == "bc.pt"
    assert runs.overrides(args.overrides) == {"env.worlds": 4, "run.iterations": 8}
    rows = runs.registry()
    assert len(rows) == 3 and rows["misc/first"]["status"] == "finished"
    assert rows["misc/first"]["fork_point"] == "it000006"
    assert rows["misc/second"]["fork_point"] == "it000012"
    output = io.StringIO()
    with redirect_stdout(output):
        runs.tree(rows)
    assert "  misc/first (from misc/smoke@it000006)" in output.getvalue()
    assert runs.resolve("misc/smoke").path.name == "latest.pt"
    assert runs.resolve("misc/smoke@it6").path.name == "it000006.pt"
    folder = root / "misc/smoke/milestones"
    folder.mkdir()
    (folder / "navigate.pt").touch()
    ref = runs.resolve("misc/smoke@navigate")
    assert ref.milestone == "navigate" and runs.resolve(ref.path) == ref
    rejects(FileNotFoundError, runs.resolve, "misc/smoke@it7")
    rejects(ValueError, runs.resolve, "misc/smoke@../bad")
    old = root / "flat-2026"
    (old / "checkpoints").mkdir(parents=True)
    (old / "checkpoints/latest.pt").touch()
    assert runs.resolve(old) == runs.resolve("flat-2026")
    (old / "run.json").write_text('{"config": {"run": {"name": "flat"}}}')
    output = io.StringIO()
    with patch.object(sys, "argv", ["fps-runs", "show", str(old)]), redirect_stdout(output):
        runs.main()
    assert json.loads(output.getvalue())["config"]["run"]["name"] == "flat"
    bc = root / "bc.pt"
    bc.touch()
    assert runs.resolve(bc).path == bc
    assert runs.model_id("misc/a", 7) == "misc/a@it7"
    assert runs.model_id("foundation/a", 7, "move") == "foundation/a@move.it7"


if __name__ == "__main__":
    check_keep()
    check_config()
    with TemporaryDirectory() as temp, patch.object(runs, "RUNS", Path(temp).resolve()):
        check_layout(runs.RUNS)
    print("run checks passed")
