"""Run one trainer, resuming its latest checkpoint after a crash."""

import argparse
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

from . import config, robust, runs, status


class Policy:
    def __init__(self, budget):
        self.budget = budget
        self.restarts = []
        self.env_retry = False

    def delay(self, code, now):
        self.restarts = robust.recent(self.restarts, now)
        if code in (0, 2, 3) or len(self.restarts) >= self.budget:
            return None
        delay = (10, 30, 120, 300)[min(len(self.restarts), 3)]
        if code == 4:
            if self.env_retry:
                return None
            self.env_retry = True
            delay = max(120, delay)
        self.restarts.append(now)
        return delay


def output(pipe, lines):
    try:
        for line in pipe:
            lines.put(line)
    finally:
        lines.put(None)


class Supervisor:
    def __init__(self, folder=None, *, on_run=None, resume_options=()):
        self.folder = folder
        self.on_run = on_run
        self.resume_options = resume_options
        self.exit_code = self.reason = None
        self.tail = deque(maxlen=50)
        self.iteration = 0
        self.stopping = False

    def child(self, args):
        windows = os.name == "nt"
        cmd = [sys.executable, "-u", "-m", "fps_trainer.train", *args]
        with ExitStack() as stack:
            proc = stack.enter_context(subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf8", errors="replace", env=dict(os.environ, FPS_SUPERVISED="1", PYTHONIOENCODING="utf8"),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0,
                start_new_session=not windows))
            lines = queue.Queue()
            # Keep the main thread responsive to Ctrl-C during long, silent rollouts.
            threading.Thread(target=output, args=(proc.stdout, lines), daemon=True).start()
            if self.on_run:
                self.on_run(self.folder, proc.pid)
            early = []
            log = None
            sent = False
            ready = False
            while True:
                if self.stopping and ready and not sent and proc.poll() is None:
                    proc.send_signal(signal.CTRL_BREAK_EVENT if windows else signal.SIGINT)
                    sent = True
                try:
                    line = lines.get(timeout=.2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line.rstrip() == "FPS_READY":
                    ready = True
                    continue
                if line.startswith("FPS_RUN "):
                    if self.folder is None:
                        self.folder = Path(line[8:].rstrip())
                        if self.on_run:
                            self.on_run(self.folder, proc.pid)
                    continue
                line = robust.plain(line)
                print(line, end="", flush=True)
                if match := re.match(r"it\s+(\d+)", line):
                    self.iteration = int(match[1])
                if self.folder and log is None:
                    log = stack.enter_context((self.folder / "train.log").open("a", encoding="utf8", buffering=1))
                    if not self.tail:
                        self.tail.extend(status.tail(self.folder / "train.log", 50))
                    log.writelines(early)
                    self.tail.extend(x.rstrip() for x in early)
                if log:
                    log.write(line)
                    self.tail.append(line.rstrip())
                else:
                    early.append(line)
            return proc.wait()

    def run(self, args, sleep=time.sleep, clock=time.monotonic):
        policy = None
        while not self.stopping:
            code = self.child(args)
            self.exit_code = code
            self.reason = {2: "configuration or usage error", 3: "numerical instability"}.get(code)
            if self.folder is None:
                # A rejected new/fork command has no run to log or resume.
                self.reason = self.reason or "exited before announcing a run"
                return 0 if self.stopping else code
            data = status.read(self.folder)
            self.iteration = data.get("iteration", self.iteration)
            details = dict(code=code, tail=list(self.tail))
            exit_event = robust.event(self.folder, self.iteration, "exit", **details)
            delay = None
            if not self.stopping and code not in (0, 2, 3) and policy is None:
                path = self.folder / "run.json"
                cfg = json.loads(path.read_text(encoding="utf8"))["config"] if path.exists() else {}
                policy = Policy(cfg.get("supervisor", config.DEFAULTS["supervisor"])["max_restarts_per_hour"])
            if policy and not self.stopping:
                delay = policy.delay(code, clock())
            if delay is None or not (self.folder / "checkpoints/latest.pt").is_file():
                if code and not self.reason:
                    if delay is not None:
                        self.reason = "no latest checkpoint"
                    elif code == 4 and policy and policy.env_retry:
                        self.reason = "environment retry exhausted"
                    else:
                        self.reason = "hourly restart budget exhausted"
                if data:
                    status.publish(self.folder, data, "finished" if code == 0 else "failed")
                self.notice(robust.event_line(exit_event))
                return 0 if self.stopping else code
            if data:
                data["pid"] = os.getpid()
                status.publish(self.folder, data, "restarting")
            self.notice(f"{robust.event_line(exit_event)}, restarting in {delay}s")
            sleep(delay)
            if self.stopping:
                if data:
                    status.publish(self.folder, data, "failed")
                return 0
            restart = robust.event(self.folder, self.iteration, "restart", delay=delay, **details)
            self.notice(robust.event_line(restart))
            args = ["resume", str(self.folder), *self.resume_options]
        return 0

    def notice(self, message):
        print(message, flush=True)
        with (self.folder / "train.log").open("a", encoding="utf8") as log:
            print(message, file=log)
        self.tail.append(message)


def main():
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(prog="fps-supervise", usage="%(prog)s queue | REF | new CONFIG ... | fork REF CONFIG ...")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args().args
    if args == ["queue"]:
        from . import run_queue
        return run_queue.main(["run"])
    if not args:
        parser.error("expected a run reference, new or fork")
    folder = None
    if args[0] not in ("new", "fork"):
        if len(args) != 1:
            parser.error("expected one run reference")
        try:
            ref = runs.resolve(args[0])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if ref.path != ref.folder / "checkpoints/latest.pt":
            parser.error("resume requires a run or latest.pt, use fork for earlier checkpoints")
        folder = ref.folder
        args = ["resume", args[0]]
    supervisor = Supervisor(folder)
    stop = threading.Event()

    def interrupt(*_):
        supervisor.stopping = True
        stop.set()

    signal.signal(signal.SIGINT, interrupt)
    return supervisor.run(args, sleep=stop.wait)


if __name__ == "__main__":
    sys.exit(main())
