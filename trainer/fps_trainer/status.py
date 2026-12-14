"""Inspect a trainer run without loading the checkpoint or starting torch."""

import argparse
import ctypes
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from . import robust, runs
from .console import duration


def tail(path, count):
    if not count or not path.exists():
        return []
    with path.open("rb") as stream:
        pos = stream.seek(0, 2)
        chunks = []
        remaining = count
        while pos and remaining >= 0:
            size = min(pos, 8192)
            pos -= size
            stream.seek(pos)
            chunk = stream.read(size)
            chunks.append(chunk)
            remaining -= chunk.count(b"\n")
    return b"".join(reversed(chunks)).decode("utf8", "replace").splitlines()[-count:]


def events(folder, count):
    result = []
    for line in tail(folder / "events.jsonl", count + 1):
        try:
            row = json.loads(line)
        except ValueError:  # concurrent or interrupted append
            continue
        row["details"].pop("tail", None)
        result.append(row)
    return result[-count:] if count else []


def read(folder):
    path = folder / "status.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def publish(folder, data, state):
    data.update(state=state, events=events(folder, 10))
    robust.write_text(folder / "status.json", json.dumps(data, indent=2) + "\n")


class Progress:
    def __init__(self, folder, run, cfg, iteration, resume):
        self.folder = folder
        old = read(folder) if resume else {}
        self.started = time.monotonic() - old.get("elapsed_s", 0)
        self.limit = cfg["hours"] * 3600
        self.total = cfg["iterations"]
        self.data = dict(run=run, pid=os.getpid(), stage=None, stage_age=None,
                         unlocked_stages=[], gate_metrics=[], last_review=None,
                         decisions_per_s=old.get("decisions_per_s", 0),
                         last_checkpoint=f"checkpoints/it{iteration:06}.pt" if resume else None)
        self.update(iteration)

    @property
    def elapsed(self):
        return time.monotonic() - self.started

    def expired(self):
        return self.limit > 0 and self.elapsed >= self.limit

    def update(self, iteration, state="running"):
        elapsed = self.elapsed
        self.data.update(iteration=iteration, elapsed_s=elapsed,
                         iterations_left=max(0, self.total - iteration) if self.total else None,
                         seconds_left=max(0, self.limit - elapsed) if self.limit else None)
        publish(self.folder, self.data, state)


def alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # invalid PID, vs access denied
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) != 0
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def latest():
    # A queued resume may be an older or unregistered flat run.
    queue = runs.RUNS / "queue.json"
    if queue.exists():
        for row in json.loads(queue.read_text(encoding="utf8")):
            if row["status"] == "running" and row.get("folder") and alive(row.get("runner_pid") or 0):
                folder = Path(row["folder"])
                if (folder / "status.json").is_file():
                    return folder
    candidates = []
    for ref, row in runs.registry().items():
        folder = runs.RUNS / ref
        if folder.is_dir():
            updated = dt.datetime.fromisoformat(row["updated_at"]).timestamp()
            path = folder / "status.json"
            if path.exists():
                updated = max(updated, path.stat().st_mtime)
            candidates.append((updated, folder))
    if not candidates:
        raise ValueError("no registered runs")
    return max(reversed(candidates), key=lambda item: item[0])[1]


def render(folder, event_count=5, log_count=15):
    s = read(folder)
    if not s:
        raise ValueError(f"no status.json in {folder}")
    age = max(0, time.time() - (folder / "status.json").stat().st_mtime)
    left = []
    if s["iterations_left"] is not None:
        left.append(f"{s['iterations_left']} iterations")
    if s["seconds_left"] is not None:
        left.append(duration(s["seconds_left"]))
    lines = [f"{s['run']}  {s['state']}  pid {s['pid']}  updated {int(age)}s ago",
             f"Iteration {s['iteration']}  stage {s['stage'] or '-'}  {s['decisions_per_s']:.0f} dec/s",
             f"Elapsed {duration(s['elapsed_s'])}  remaining {', '.join(left) or 'unlimited'}",
             f"Checkpoint {s['last_checkpoint'] or '-'}"]
    if s.get("stage"):
        mode = "held" if s.get("hold") else "blend" if s.get("blend") else "focus"
        lines.append(f"{mode}  stage age {s['stage_age']} iterations")
        lines.append(" ".join(
            f"{u['id']}={u['status']}" for u in s["unlocked_stages"]))
        for g in s["gate_metrics"]:
            op = "<=" if g["lower_is_better"] else ">="
            lines.append(f"Gate ({s['gate_count']} episodes) {g['metric']} {g['value']} {op} {g['threshold']}")
        if review := s.get("last_review"):
            lines.append(f"Review it{review['iteration']}  " + " ".join(
                f"{r['scenario']}={'pass' if r['passed'] else 'fail'}" for r in review["rows"]))
    if s["state"] == "running":
        if age > 300:
            lines.append("! stale status (>5 min), trainer may have died or stalled")
        if not alive(s["pid"]):
            lines.append(f"! trainer pid {s['pid']} is no longer alive")
    if event_count:
        lines.append("Recent events (UTC)")
        for row in events(folder, event_count) or s["events"][-event_count:]:
            lines.append(robust.event_line(row))
    if log_count:
        lines.append("Recent output")
        lines.extend(tail(folder / "train.log", log_count))
    return "\n".join(robust.short(line) for line in lines)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(prog="fps-status", description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("ref", nargs="?")
    target.add_argument("--latest", action="store_true")
    parser.add_argument("--events", type=int, default=5)
    parser.add_argument("--tail", type=int, default=15)
    args = parser.parse_args(argv)
    if min(args.events, args.tail) < 0:
        parser.error("counts must be nonnegative")
    try:
        folder = runs.RUNS / args.ref if args.ref else latest()
        if args.ref and not (folder / "status.json").exists():
            folder = runs.resolve(args.ref, show=True).folder
        print(render(folder, args.events, args.tail))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
