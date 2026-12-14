"""Persistent FIFO for supervised training runs."""

import argparse
import datetime as dt
import json
import math
import os
import signal
import sys
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import cli, robust, runs, status, supervise


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@contextmanager
def lock(name, wait=False):
    # Keep the inode stable. Closing the descriptor (including on process
    # death) releases the OS lock, independently of stale or reused PIDs.
    runs.RUNS.mkdir(parents=True, exist_ok=True)
    with (runs.RUNS / name).open("a+b") as file:
        file.seek(32)  # Keep the PID readable on Windows.
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except OSError as exc:
            raise ValueError(f"{name} is busy") from exc
        file.truncate(0)
        file.write(f"{os.getpid()}\n".encode())
        file.flush()
        try:
            yield
        finally:
            file.truncate(0)


def read():
    path = runs.RUNS / "queue.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else []


@contextmanager
def edit():
    with lock("queue.edit.lock", wait=True):
        entries = read()
        yield entries
        robust.write_text(runs.RUNS / "queue.json", json.dumps(entries, indent=2) + "\n")


def entry(args):
    budget = {k: v for k in ("hours", "iterations") if (v := getattr(args, k)) is not None}
    if any(v <= 0 or not math.isfinite(v) for v in budget.values()):
        raise ValueError("budget must be positive and finite")
    overrides = runs.overrides(args.overrides)
    if args.command == "resume" and overrides.keys() - {"run.hours", "run.iterations"}:
        raise ValueError("resume only accepts run.hours and run.iterations")
    return dict(id=uuid.uuid4().hex[:12], action=args.command, config=args.config, ref=args.ref,
                args=dict(name=args.name, set=args.overrides, keep=sorted(args.keep), anchor=args.anchor),
                budget=budget, status="pending", started_at=None, finished_at=None,
                folder=None, exit_code=None, reason=None)


def command(row):
    opts = row["args"]
    if row["folder"] or row["action"] == "resume":
        argv = ["resume", row["folder"] or row["ref"]]
        values = opts["set"].copy() if row["action"] == "resume" else []
    else:
        argv = [row["action"]]
        if row["ref"]:
            argv.append(row["ref"])
        argv.append(row["config"])
        for key in ("name", "anchor"):
            if opts[key] is not None:
                argv.extend(["--" + key, opts[key]])
        if opts["keep"]:
            argv.extend(["--keep", ",".join(opts["keep"])])
        values = opts["set"].copy()
    if budget := row["budget"]:
        # A single explicit limit replaces either limit inherited from config.
        values.extend(f"run.{key}={budget.get(key, 0)}" for key in ("hours", "iterations"))
    return argv + (["--set", *values] if values else [])


def save(row, **changes):
    row.update(changes)
    with edit() as entries:
        for index, current in enumerate(entries):
            if current["id"] == row["id"]:
                entries[index] = row
                return
        raise ValueError("running queue entry disappeared")


def claim(stop):
    with edit() as entries:
        for row in entries:
            if stop.is_set():
                return
            if row["status"] == "running":
                if status.alive(row.get("child_pid") or 0):
                    raise ValueError(f"entry {row['id']} still has a live trainer")
            elif row["status"] != "pending":
                continue
            row.update(status="running", started_at=row["started_at"] or now(), child_pid=None, runner_pid=os.getpid(),
                       exit_code=None, reason=None)
            return row


def supervisor(row, argv, started):
    logged = False

    def announced(folder, pid):
        nonlocal logged
        if folder is None:
            save(row, child_pid=pid)
            return
        save(row, folder=str(folder), child_pid=pid)
        if not logged:
            it = status.read(folder).get("iteration", 0)
            robust.event(folder, it, "queue_start", started_at=started)
            robust.event(folder, it, "queue_entry_start", id=row["id"], action=argv[0])
            logged = True

    folder = None
    options = []
    if argv[0] == "resume":
        options = argv[2:]
        # As with standalone supervision, a crash during checkpoint loading
        # can be retried even before the trainer announces its folder.
        try:
            ref = runs.resolve(argv[1])
        except (OSError, ValueError):
            pass  # Let fps-train report the error and exit 2.
        else:
            if ref.path == ref.folder / "checkpoints/latest.pt":
                folder = ref.folder
    return supervise.Supervisor(folder, on_run=announced, resume_options=options)


def run():
    stop = threading.Event()
    current = None

    def interrupt(*_):
        stop.set()
        if current:
            current.stopping = True

    with lock("queue.lock"):
        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            started = now()
            print(f"! queue_start {started}", flush=True)
            while not stop.is_set() and (row := claim(stop)):
                argv = command(row)
                print(robust.short(f"! queue_entry_start {row['id']} {argv[0]} {argv[1]}"), flush=True)
                current = supervisor(row, argv, started)
                if stop.is_set():
                    current.stopping = True
                code = current.run(argv, sleep=stop.wait)
                state = "failed" if code else "done"
                reason = current.reason
                if stop.is_set():
                    state, reason = "pending", "interrupted"
                save(row, status=state, reason=reason, child_pid=None, runner_pid=None, exit_code=current.exit_code,
                     finished_at=None if state == "pending" else now())
                details = dict(id=row["id"], status=state, code=current.exit_code, reason=reason)
                if row["folder"] and Path(row["folder"]).is_dir():
                    robust.event(Path(row["folder"]), current.iteration, "queue_entry_end", **details)
                print(f"! queue_entry_end {row['id']} {state} {reason or ''}", flush=True)
        finally:
            signal.signal(signal.SIGINT, previous)
    return 0


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="fps-queue", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("add", help="see fps-queue add ACTION --help")
    commands.add_parser("remove").add_argument("id")
    commands.add_parser("list")
    commands.add_parser("run")
    try:
        if argv[:1] == ["add"]:
            row = entry(cli.arguments(argv[1:], queued=True))
            with edit() as entries:
                entries.append(row)
            print(row["id"])
            return
        args = parser.parse_args(argv)
        if args.command == "run":
            return run()
        if args.command == "list":
            for row in read():
                print(row["id"], row["status"], row["action"], row["ref"] or "", row["config"] or "",
                      row["args"]["name"] or "", row["budget"] or "", row["folder"] or "", row["reason"] or "")
            return
        with edit() as entries:
            for row in entries:
                if row["id"] == args.id:
                    if row["status"] == "running":
                        raise ValueError("cannot remove a running entry")
                    entries.remove(row)
                    break
            else:
                raise ValueError(f"unknown entry {args.id}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
