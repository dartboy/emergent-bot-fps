"""Run from trainer/ with python tests/check_status.py. Standard library only."""

import io
import json
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fps_trainer import config, console, robust, runs, status


def check_console(folder):
    printer = console.Console(dict(every=2, summary_every=2))
    episode = dict(count=3, reward=1., kills=2., deaths=1., accuracy=.25)
    stats = dict(decisions_per_s=1700, rollout_s=3.9, update_s=1., policy_loss=-.01,
                 value_loss=.123, entropy=9.7, approx_kl=.005, explained_var=.1)
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out), patch.dict(os.environ, FPS_SUPERVISED=""):
        with console.capture(folder):
            console.banner("start", "misc/sample", 0, 0, 0)
            for it in range(1, 5):
                e = dict(episode, count=1, reward=3.) if it == 4 else episode
                printer.log(dict(stats, iteration=it, decisions=it * 8192, episode=e))
        with console.capture(folder):
            print("! example warning", file=sys.stderr)
        with patch.dict(os.environ, FPS_SUPERVISED="1"), console.capture(folder):
            print("supervisor only")
    log = (folder / "train.log").read_text(encoding="utf8")
    assert log + "supervisor only\n" == out.getvalue()
    assert log.count(" dec/s") == 3 and log.count("scenario") == 2 and "+0.50" in log
    print(log, end="")
    gate = dict(metric="success", value=.85, threshold=.85)
    rows = [dict(episode, scenario="a" * 100, gate=gate),
            dict(episode, scenario="b", gate=dict(gate, value=.9, lower_is_better=True))]
    lines = console.table(rows).splitlines()
    assert lines[1].endswith(">= 0.85 ✓") and lines[2].endswith("<= 0.85 ✗")
    assert lines[1].index("success") == lines[2].index("success")
    assert all(len(line) < 140 for line in lines + log.splitlines())
    assert "-" in console.table([dict(scenario="match", count=0)])
    assert status.tail(folder / "train.log", 0) == []
    assert "\n" not in robust.short("a\nb") and len(robust.short("x" * 200)) < 140


def check_status(folder):
    cfg = config.load(None, {"run.hours": 1.5, "run.iterations": 100})["run"]
    assert status.alive(os.getpid())
    dead = 2147483647
    assert not status.alive(dead)
    for i in range(10):
        robust.event(folder, i, "exit", code=i, tail=["hidden"])
    robust.event(folder, 2, "restart", delay=10, code=1, tail=["hidden"])
    robust.event(folder, 4, "job_failed", job="export", consecutive=1)
    with patch("time.monotonic", return_value=1000):
        progress = status.Progress(folder, "misc/sample", cfg, 0, False)
        progress.started -= 360
        progress.data.update(pid=dead, decisions_per_s=1700, last_checkpoint="checkpoints/it000004.pt")
        progress.update(4)
    s = status.read(folder)
    assert len(s["events"]) == 10 and s["iterations_left"] == 96 and s["seconds_left"] == 5040
    assert s["stage"] is s["stage_age"] is s["last_review"] is None
    assert not s["unlocked_stages"] and not s["gate_metrics"]
    assert "no longer alive" in status.render(folder) and "stale" not in status.render(folder)
    path = folder / "status.json"
    now = time.time()
    os.utime(path, (now - 360, now - 360))
    (folder / "run.json").write_text("{}")
    out = io.StringIO()
    with redirect_stdout(out):
        status.main(["misc/sample", "--events", "2", "--tail", "4"])
    report = out.getvalue()
    print(report)
    assert "stale" in report and "no longer alive" in report and "01:24:00" in report
    assert " restart " in report and " job_failed " in report and " exit " not in report and "hidden" not in report
    assert report.count("scenario") == 1 and "example warning" in report
    progress = status.Progress(folder, "misc/sample", cfg, 4, True)
    assert 360 <= progress.elapsed < 365 and not progress.expired()
    progress.started -= 5040
    assert progress.expired()
    progress.update(4, "finished")
    assert status.read(folder)["seconds_left"] == 0
    assert "!" not in status.render(folder, 0, 0)


def check_latest(folder):
    other = runs.RUNS / "misc/other"
    other.mkdir()
    rows = [dict(id="misc/sample", updated_at="2020-01-02T00:00:00+00:00"),
            dict(id="misc/other", updated_at="2020-01-01T00:00:00+00:00")]
    (runs.RUNS / "registry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.utime(folder / "status.json", (100, 100))
    assert status.latest() == folder
    status.Progress(other, "misc/other", config.DEFAULTS["run"], 0, False)
    out = io.StringIO()
    with redirect_stdout(out):
        status.main(["--latest", "--events", "0", "--tail", "0"])
    assert "misc/other" in out.getvalue() and "unlimited" in out.getvalue()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, patch.object(runs, "RUNS", Path(tmp).resolve()):
        folder = runs.RUNS / "misc/sample"
        folder.mkdir(parents=True)
        check_console(folder)
        check_status(folder)
        check_latest(folder)
    print("status checks passed")
