"""Run durability and recovery helpers. Standard library only."""

import ctypes
import datetime as dt
import json
import os
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


@contextmanager
def atomic(path):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.05 * 2**attempt)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path, text):
    with atomic(path) as stream:
        stream.write(text.encode("utf8"))


def copy(source, path):
    with source.open("rb") as src, atomic(path) as dst:
        shutil.copyfileobj(src, dst)


def prune(folder, recent, period, pinned):
    numbered = {int(p.stem[2:]): p for p in folder.glob("it*.pt")
                if re.fullmatch(r"it[0-9]+", p.stem)}
    for it in sorted(numbered, reverse=True)[recent:]:
        path = numbered[it]
        if path.stem not in pinned and not (period and it % period == 0):
            path.unlink(missing_ok=True)


def plain(text):
    return re.sub(r"\x1b\[[0-9;:]*m", "", text)


def short(line):
    line = plain(" ".join(line.splitlines()))
    return line if len(line) <= 139 else line[:136] + "..."


def event_line(row):
    fields = " ".join(f"{k}={v}" for k, v in row["details"].items() if k != "tail")
    return short(f"! {row['time'][11:19]} it {row['iteration']} {row['kind']} {fields}".rstrip())


def event(folder, iteration, kind, **details):
    row = dict(time=dt.datetime.now(dt.timezone.utc).isoformat(), iteration=iteration,
               kind=kind, details=details)
    with (folder / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")
    return row


def faults(value):
    pending = set()
    for item in value.split(",") if value else ():
        m = re.fullmatch(r"(crash|nan|export|env|review)@it:([1-9][0-9]*)", item.strip())
        if not m:
            raise ValueError(f"invalid FPS_FAULT entry: {item}")
        pending.add((m[1], int(m[2])))
    return pending


class Recovery:
    def __init__(self, folder, start, pending, limit=3):
        self.folder = folder
        self.iteration = start
        self.pending = {(job, it) for job, it in pending if it > start}
        self.limit = limit
        self.failures = {}
        self.disabled = set()
        self.rollbacks = []
        # A restart can replay iterations after the last checkpoint.
        path = folder / "events.jsonl"
        if path.exists():
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row["kind"] == "fault":
                        self.pending.discard((row["details"]["fault"], row["iteration"]))
                    elif row["kind"] == "rollback":
                        self.rollbacks.append(dt.datetime.fromisoformat(row["time"]).timestamp())
                    elif row["kind"] == "disabled":
                        self.disabled.add(row["details"]["job"])

    def emit(self, kind, **details):
        row = event(self.folder, self.iteration, kind, **details)
        print(event_line(row), flush=True)

    def fire(self, name):
        key = (name, self.iteration)
        if key not in self.pending:
            return False
        self.pending.remove(key)
        self.emit("fault", fault=name)
        return True


def guarded(name):
    """Isolate a side job on a trainer with a Recovery instance."""
    def decorate(fn):
        @wraps(fn)
        def run(self, *args, **kwargs):
            guard = self.recovery
            if name in guard.disabled:
                return
            try:
                result = fn(self, *args, **kwargs)
            except Exception as exc:
                count = guard.failures.get(name, 0) + 1
                guard.failures[name] = count
                guard.emit("job_failed", job=name, error=repr(exc), consecutive=count)
                if count > guard.limit:
                    guard.disabled.add(name)
                    guard.emit("disabled", job=name)
            else:
                guard.failures[name] = 0
                return result
        return run
    return decorate


def recent(times, now):
    return [t for t in times if now - t < 3600]


@contextmanager
def awake():
    if os.name != "nt":
        yield
        return
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    continuous, system_required = 0x80000000, 1
    if not set_state(continuous | system_required):
        print("! Windows keep-awake request failed")
    try:
        yield
    finally:
        set_state(continuous)
