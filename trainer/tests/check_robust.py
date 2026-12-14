"""Run from trainer/ with python tests/check_robust.py. Standard library only."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fps_trainer import cli, config, robust, status, supervise


def check_usage():
    with patch.dict(sys.modules, torch=MagicMock()), patch.dict(os.environ, FPS_FAULT=""), \
            patch.object(sys, "stdout", MagicMock()), patch.object(sys, "stderr", MagicMock()):
        for args in (["resume"], ["new", "configs/smoke.toml", "--set", "run.env_retries=-1"]):
            with patch.object(sys, "argv", ["fps-train", *args]):
                try:
                    cli.main(None)
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError("accepted invalid command")


def check_policy():
    policy = supervise.Policy(6)
    for code in (0, 2, 3):
        assert policy.delay(code, 0) is None
    assert [policy.delay(-9, 0) for _ in range(7)] == [10, 30, 120, 300, 300, 300, None]
    assert policy.delay(1, 3600) == 10
    assert policy.delay(4, 3601) == 120 and policy.delay(4, 7202) is None
    assert supervise.Policy(0).delay(1, 1) is None


def check_files(root):
    path = root / "run.json"
    robust.write_text(path, "before")
    try:
        with robust.atomic(path) as stream:
            stream.write(b"partial")
            raise RuntimeError
    except RuntimeError:
        pass
    assert path.read_text() == "before" and not list(root.glob("*.tmp"))
    replace = os.replace
    attempts = []

    def locked(src, dst):
        attempts.append(src)
        if len(attempts) < 3:
            raise PermissionError
        replace(src, dst)

    with patch("os.replace", locked), patch("time.sleep"), patch("os.fsync", wraps=os.fsync) as sync:
        robust.write_text(path, "after")
        sync.assert_called_once()
    assert len(attempts) == 3 and path.read_text() == "after"
    folder = root / "checkpoints"
    folder.mkdir()
    for it in (1, 2, 3, 500, 801, 900, 1001):
        (folder / f"it{it:06d}.pt").touch()
    robust.copy(path, folder / "latest.pt")
    (folder / "final.pt").touch()
    robust.prune(folder, 2, 500, {"it000002"})
    assert {p.stem for p in folder.iterdir()} == {"it000002", "it000500", "it000900", "it001001", "final", "latest"}


def check_jobs(root):
    pending = robust.faults("crash@it:40,nan@it:60,export@it:20,env@it:80")
    assert pending == {("crash", 40), ("nan", 60), ("export", 20), ("env", 80)}
    try:
        robust.faults("oops@it:1")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unknown fault")
    guard = robust.Recovery(root, 20, pending, limit=1)
    assert ("export", 20) not in guard.pending
    guard.iteration = 40
    assert guard.fire("crash") and not guard.fire("crash")
    calls = []

    @robust.guarded("review")
    def job(self, fail=True):
        calls.append(fail)
        if fail:
            raise ValueError("test")

    trainer = SimpleNamespace(recovery=guard)
    for fail in (True, False, True, True, False):
        job(trainer, fail)
    assert calls == [True, False, True, True]
    restored = robust.Recovery(root, 20, pending)
    assert ("crash", 40) not in restored.pending and "review" in restored.disabled
    assert json.loads((root / "events.jsonl").read_text().splitlines()[-1])["kind"] == "disabled"


def check_loop(root):
    """Run the real loop and checkpoint code with tiny stand-ins for tensor state."""
    root.mkdir()
    torch = MagicMock()
    torch.__version__ = "stub"
    torch.save.side_effect = lambda state, stream: stream.write(json.dumps(
        state, default=lambda _: None).encode())
    stubs = {key: MagicMock() for key in ("numpy", "arena_env", "fps_trainer.model", "fps_trainer.export")}
    stubs["fps_trainer.export"].trainer_commit.return_value = "test"
    with patch.dict(sys.modules, torch=torch, **stubs), patch("signal.signal"):
        from fps_trainer import train
        from fps_trainer.train import Trainer, Rollback

        t = Trainer.__new__(Trainer)
        t.cfg = config.load(None, {"run.iterations": 6, "run.checkpoint_every": 2,
                                   "run.export": False, "record.every": 0, "record.at_checkpoint": False,
                                   "ppo.rollback_cooldown": 1})
        t.run_dir, t.run_id = root, "misc/test"
        t.parent = t.init_ref = t.anchor_ref = None
        t.bad, t.rollbacks, t.diff = [], [], {}
        t.spec = dict(sim_version="stub", threads=1)
        t.env_seed = t.n = t.temperature = 1
        t.env = SimpleNamespace(worlds=1)
        t.device = SimpleNamespace(type="cpu")
        t.stop = t.resume = False
        t.iteration = t.decisions = t.env_steps = t.episodes = t.cooldown = 0
        t.opt, t.net, t.league, t.rng = (MagicMock() for _ in range(4))
        t.opt.param_groups = [{}]
        t.reset_env = t.collect = t.save_recordings = MagicMock()
        t.finite_weights = lambda: True
        t.training_info = dict
        t.update = dict

        def log(stream, stats, *_):
            stream.write(json.dumps(dict(iteration=t.iteration, **stats)) + "\n")
            stream.flush()

        t.log = log
        pending = robust.faults("crash@it:4")
        t.recovery = robust.Recovery(root, 0, pending)
        try:
            t.run()
        except RuntimeError as exc:
            assert str(exc) == "injected crash"
        else:
            raise AssertionError("missed crash")
        saved = json.loads((root / "checkpoints/latest.pt").read_bytes())
        assert saved["iteration"] == 2 and t.iteration == 3
        assert status.read(root)["state"] == "failed"
        t.resume, t.iteration, t.metrics_size = True, saved["iteration"], saved["metrics_size"]
        t.recovery = robust.Recovery(root, t.iteration, pending)
        t.update = MagicMock(side_effect=[Rollback("loss"), {}, {}, {}])
        torch.load.return_value = saved
        t.run()
        t.net.load_state_dict.assert_called_once()
        t.opt.load_state_dict.assert_called_once()
        torch.set_rng_state.assert_called_once()
        rows = [json.loads(x) for x in (root / "metrics.jsonl").read_text().splitlines()]
        assert [x["iteration"] for x in rows] == list(range(1, 7))
        lr = t.cfg["ppo"]["lr"]
        assert rows[2]["rollback"] and rows[3]["lr"] == lr / 2 and rows[4]["lr"] == lr
        assert len(robust.Recovery(root, 6, set()).rollbacks) == 1

        # Cross the time limit mid-update, between scheduled checkpoints.
        t.cfg["run"].update(hours=1, iterations=0)
        t.metrics_size = (root / "metrics.jsonl").stat().st_size
        with patch("time.monotonic", return_value=100.) as clock:
            def update():
                clock.return_value += 3601
                return {}

            t.update = update
            t.run()
            assert t.iteration == 7 and status.read(root)["state"] == "finished"
            assert status.read(root)["last_checkpoint"] == "checkpoints/it000007.pt"
            assert json.loads((root / "checkpoints/latest.pt").read_bytes())["iteration"] == 7
            t.metrics_size = (root / "metrics.jsonl").stat().st_size
            t.run()
            assert t.iteration == 7 and status.read(root)["seconds_left"] == 0

        t.env = MagicMock()
        t.env.reset.side_effect = ValueError("broken reset")
        t.cfg["run"]["env_retries"] = 1
        t.env_errors, t.opponent_actors, t.pending_records = [], [], {1: 4}
        t.h, t.anchor_h, t.frozen_h, t.carry, t.visible = (MagicMock() for _ in range(5))
        train.ArenaEnv.return_value.reset.return_value = "fresh"
        assert Trainer.reset_env(t) == "fresh" and not t.pending_records
        for tensor in (t.h, t.anchor_h, t.frozen_h, t.carry.valid):
            tensor.zero_.assert_called_once()
        try:
            Trainer.reset_env(t, "another failure")
        except SystemExit as exc:
            assert exc.code == 4
        else:
            raise AssertionError("missed env retry budget")
        t.rollback("weights")
        try:
            t.rollback("weights")
        except SystemExit as exc:
            assert exc.code == 3
        else:
            raise AssertionError("missed rollback budget")


def check_supervisor(root):
    # Real subprocess and pipes, with a standalone stub in place of the native trainer.
    package = root / "fps_trainer"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "train.py").write_text("""
import sys
from pathlib import Path
print('FPS_RUN ' + str(Path.cwd()))
if sys.argv[1] == 'new':
    for i in range(55):
        print('line', i)
    print('crashed', file=sys.stderr)
    sys.exit(1)
assert sys.argv[1:] == ['resume', str(Path.cwd())]
print('it     7  done')
""")
    (root / "run.json").write_text(json.dumps({"config": config.load(None)}))
    sleeps = []
    from contextlib import chdir, redirect_stdout
    from io import StringIO
    with chdir(root), redirect_stdout(StringIO()) as output:
        assert supervise.Supervisor().run(["new", "example.toml"], sleep=sleeps.append) == 0
    assert sleeps == [10] and (root / "train.log").read_text() == output.getvalue()
    assert output.getvalue().count("restarting in 10s") == 1
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()[-3:]]
    assert [e["kind"] for e in events] == ["exit", "restart", "exit"]
    assert events[-1]["iteration"] == 7
    for e in events[:2]:
        assert len(e["details"]["tail"]) == 50 and e["details"]["tail"][-1] == "crashed"

    status.Progress(root, "misc/test", config.DEFAULTS["run"], 42, False)
    supervisor = supervise.Supervisor(root)
    supervisor.child = MagicMock(side_effect=[1, 3])

    def backoff(delay):
        data = status.read(root)
        assert delay == 10 and data["state"] == "restarting" and data["iteration"] == 42
        assert data["events"][-1]["kind"] == "exit"

    assert supervisor.run([], sleep=backoff) == 3
    assert status.read(root)["state"] == "failed"


if __name__ == "__main__":
    check_usage()
    check_policy()
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        check_files(root)
        check_jobs(root)
        check_loop(root / 'loop')
        check_supervisor(root)
    print("robustness checks passed")
