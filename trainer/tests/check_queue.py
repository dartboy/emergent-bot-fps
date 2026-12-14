"""Run from trainer/ with python tests/check_queue.py. Standard library only."""

import io
import json
import os
import signal
import sys
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fps_trainer import cli, config, robust, run_queue as queue, runs, status, supervise


def rejects(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(args)


def check_config():
    path = "configs/foundation-day.toml"
    cfg = config.load(path)
    assert cfg["env"]["worlds"] == 96 and cfg["run"]["hours"] == 6
    assert all(o["policy"].startswith("scripted:") for o in cfg["opponents"])
    stages = cfg["curriculum"]["stage"]
    assert sum(s["max_iters"] for s in stages[:-1]) == 1110
    for scale in (.001, .053, 1., 2.):
        scaled = config.load(path, runs.overrides([f"curriculum.iteration_scale={scale}"]))
        for s, t in zip(stages, scaled["curriculum"]["stage"], strict=True):
            if "gate" in s:
                assert t["min_iters"] == round(30 * scale)
                assert t["max_iters"] == max(1, round(s["max_iters"] * scale))
                assert s["gate"] == t["gate"]
            else:
                assert s == t
    for bad in (0, -1, True, "1", float("nan"), float("inf")):
        rejects(ValueError, config.load, path, {"curriculum.iteration_scale": bad})


def check_files(root):
    args = "fork misc/base@final a.toml --name child --anchor misc/base --keep counters --set env.worlds=4"
    with redirect_stdout(io.StringIO()) as out:
        queue.main(["add", *args.split(), "--hours", "2.5"])
        key = out.getvalue().strip()
        queue.main(["list"])
    assert f"{key} pending fork" in out.getvalue()
    row, = queue.read()
    assert queue.command(row) == args.split() + ["run.hours=2.5", "run.iterations=0"]
    with patch.object(robust.os, "replace", side_effect=OSError("disk full")):
        rejects(OSError, queue.save, row.copy(), status="failed")
    assert queue.read() == [row] and not list(root.glob("*.tmp"))
    queue.main(["remove", key])
    assert not queue.read()
    # Simulate an unclean exit that left a PID behind.
    path = root / "queue.lock"
    path.write_text("2147483647")
    with queue.lock("queue.lock"):
        assert int(path.read_text()) == os.getpid()
        rejects(ValueError, queue.run)
    assert not path.read_text()


def check_resume(root):
    folder = root / "misc/saved/checkpoints"
    folder.mkdir(parents=True)
    (folder / "latest.pt").touch()
    saved = dict(config=config.load("configs/foundation-day.toml"), env_steps=10)
    trainer = MagicMock()
    with patch.dict(sys.modules, torch=MagicMock(load=MagicMock(return_value=saved))):
        args = cli.arguments("resume misc/saved --set run.hours=0 run.iterations=42".split())
        cli.launch(args, trainer)
        cfg = trainer.call_args.args[0]
        assert cfg["run"]["hours"] == 0 and cfg["run"]["iterations"] == 42
        assert cfg["curriculum"]["stage"][0]["max_iters"] == 190
        args.overrides = ["env.worlds=8"]
        rejects(ValueError, cli.launch, args, trainer)


def check_pipes(root):
    # Exercise the real supervisor subprocess protocol without importing train.
    package = root / "fps_trainer"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "train.py").write_text("""
import sys
from pathlib import Path
folder = Path.cwd() / "misc/automatic-1"
folder.mkdir(parents=True)
assert sys.argv[1:] == ["new", "automatic.toml"]
print("FPS_RUN", folder)
print("FPS_READY")
print("it 7 done")
""")
    with chdir(root), patch.object(sys, "argv", ["fps-supervise", "queue"]):
        queue.main(["add", "new", "automatic.toml"])
        assert supervise.main() == 0
    row, = queue.read()
    folder = root / "misc/automatic-1"
    assert row["folder"] == str(folder) and row["status"] == "done"
    assert (folder / "train.log").read_text().startswith("it 7 done")
    assert status.events(folder, 1)[0]["iteration"] == 7
    queue.main(["remove", row["id"]])


def check_runner(root):
    calls = []
    delays = []

    def fake_child(self, argv):
        calls.append(argv)
        args = cli.arguments(argv)
        folder = Path(args.ref) if args.command == "resume" else root / "misc" / args.name
        name = folder.name
        row, = [r for r in queue.read() if r["status"] == "running"]
        assert row["started_at"] and not row["finished_at"]
        if name == "usage":
            return 2  # no FPS_RUN
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        (folder / "checkpoints/latest.pt").touch()
        robust.write_text(folder / "run.json", json.dumps({"config": {"supervisor": {"max_restarts_per_hour": 2}}}))
        self.folder = folder
        self.on_run(folder, os.getpid())
        status.Progress(folder, "misc/" + name, config.DEFAULTS["run"], 1, False)
        # The active run wins even before registration.
        assert status.latest() == folder
        runs.register("misc/" + name, "running")
        if name == "pause" and args.command == "new":
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            assert self.stopping
        return {"unstable": 3, "crash": 1, "env": 4}.get(name, 0)

    for name in ("ok", "usage", "unstable", "crash", "env", "pause", "last"):
        queue.main(["add", "new", "test.toml", "--name", name, "--iterations", "42"])
    with patch.object(supervise.Supervisor, "child", fake_child), patch("threading.Event.wait", delays.append):
        queue.main(["run"])
        rows = queue.read()
        assert [r["status"] for r in rows] == ["done"] + ["failed"] * 4 + ["pending"] * 2
        assert [r["exit_code"] for r in rows] == [0, 2, 3, 1, 4, 0, None]
        assert all(r["finished_at"] for r in rows[:5]) and all(r["reason"] for r in rows[1:6])
        assert "budget" in rows[3]["reason"] and delays == [10, 30, 120]
        assert rows[5]["reason"] == "interrupted" and rows[6]["started_at"] is None
        assert calls[0][-3:] == ["--set", "run.hours=0", "run.iterations=42"]
        folder = Path(rows[5]["folder"])
        assert [e["kind"] for e in status.events(folder, 10)] == [
            "queue_start", "queue_entry_start", "exit", "queue_entry_end"]
        queue.run()
        assert calls[-2] == ["resume", str(folder), *calls[0][-3:]] and calls[-1][3] == "last"
        assert [r["status"] for r in queue.read()[-2:]] == ["done", "done"]
        queue.main(["add", "resume", str(root / "misc/crash"), "--hours", "7"])
        queue.run()
        assert calls[-3:] == [["resume", str(root / "misc/crash"), "--set", "run.hours=7.0", "run.iterations=0"]] * 3


if __name__ == "__main__":
    check_config()
    with TemporaryDirectory() as tmp, patch.object(runs, "RUNS", Path(tmp).resolve()):
        check_files(runs.RUNS)
        check_resume(runs.RUNS)
        check_pipes(runs.RUNS)
        check_runner(runs.RUNS)
    print("queue checks passed")
