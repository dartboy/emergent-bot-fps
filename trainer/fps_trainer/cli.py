"""Command line and checkpoint selection for fps-train."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

from . import config, console, robust, runs, status


def arguments(argv, *, queued=False):
    parser = argparse.ArgumentParser(prog="fps-queue add" if queued else "fps-train")
    parser.set_defaults(config=None, name=None, anchor=None, keep=set(), overrides=[], ref=None)
    if not queued and argv and argv[0] not in ("new", "resume", "fork", "-h", "--help"):
        print("! Deprecated trainer syntax. Use fps-train new, resume or fork and --set.", file=sys.stderr)
        parser.add_argument("config", nargs="?")
        parser.add_argument("--name")
        parser.add_argument("--iterations", type=int)
        parser.add_argument("--worlds", type=int)
        parser.add_argument("--resume")
        parser.add_argument("--init")
        parser.add_argument("--anchor")
        args = parser.parse_args(argv)
        for key, value in (("env.worlds", args.worlds), ("run.iterations", args.iterations)):
            if value is not None:
                args.overrides.append(f"{key}={value}")
        if args.resume and any((args.config, args.name, args.init, args.anchor, args.overrides)):
            parser.error("--resume uses the saved configuration")
        if not args.resume and not args.config:
            parser.error("give a config file or --resume")
        args.command = "resume" if args.resume else "fork" if args.init else "new"
        args.ref = args.resume or args.init
        return args

    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new")
    resume = commands.add_parser("resume")
    resume.add_argument("ref")
    fork = commands.add_parser("fork")
    fork.add_argument("ref")
    fork.add_argument("--keep", type=runs.parse_keep, default=set(), metavar="optimizer,counters,league")
    fork.add_argument("--anchor")
    for command in (new, fork):
        command.add_argument("config")
        command.add_argument("--name")
    for command in (new, fork, resume):
        command.add_argument("--set", dest="overrides", action="extend", default=[], nargs="+", metavar="section.key=value")
        if queued:
            budget = command.add_mutually_exclusive_group()
            budget.add_argument("--hours", type=float)
            budget.add_argument("--iterations", type=int)
    return parser.parse_args(argv)


def launch(args, trainer):
    import torch

    resume = args.command == "resume"
    state = {}
    parent = source = parent_config = None
    diff = {}
    if args.ref:
        ref = runs.resolve(args.ref)
        if resume and ref.path != ref.folder / "checkpoints/latest.pt":
            raise ValueError("resume needs a run or its latest.pt, use fork for earlier checkpoints")
        saved = torch.load(ref.path, map_location="cpu", weights_only=False)
        if resume:
            if "env_steps" not in saved:
                raise ValueError("checkpoint lacks schedule counters, use fork for compatible weights")
            state = saved
            cfg = saved["config"]
            for section in ("run", "ppo", "supervisor", "log"):
                cfg[section] = config.DEFAULTS[section] | cfg.get(section, {})
            for key, value in runs.overrides(args.overrides).items():
                if key not in ("run.hours", "run.iterations"):
                    raise ValueError("resume only accepts run.hours and run.iterations")
                cfg["run"][key.split(".")[1]] = value
            config.validate(cfg)
            folder = ref.folder
            run_id = ref.id if folder.is_relative_to(runs.RUNS) else folder.name
            parent = saved.get("parent")
        else:
            state = runs.fork_state(saved, args.keep)
            parent = ref.parent(saved)
            source = ref.folder
            parent_config = saved.get("config") or ref.metadata().get("config")
            if "iteration" in state:
                # Preserve an in-progress warm-up, including the absence of one.
                state["init"] = saved.get("init")
            else:
                with Path(parent["checkpoint"]).open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                state["init"] = dict(path=parent["checkpoint"], sha256=digest)
                if "transfer" in saved:
                    state["init"]["transfer"] = saved["transfer"]
    if not resume:
        cfg = config.load(args.config, runs.overrides(args.overrides))
        if args.name is not None:
            cfg["run"]["name"] = args.name
        if args.anchor:
            anchor = runs.resolve(args.anchor)
            if source and anchor == ref:
                state["anchor"] = {"path": parent["checkpoint"]}
            elif anchor.path.name == "latest.pt":
                latest = torch.load(anchor.path, map_location="cpu", weights_only=False)
                state["anchor"] = {"path": anchor.parent(latest)["checkpoint"]}
                del latest
            else:
                state["anchor"] = {"path": str(anchor.path)}
        total = cfg["run"]["iterations"]
        if total and total <= state.get("iteration", 0):
            raise ValueError("run.iterations must exceed the starting iteration or be zero")
        folder = runs.create(cfg, args.config)
        run_id = folder.relative_to(runs.RUNS).as_posix()
        if parent_config is not None:
            diff = runs.config_diff(parent_config, cfg)

    if args.ref:
        del saved
    # Legacy flat runs continue in place without migrating the registry.
    tracked = folder.is_relative_to(runs.RUNS) and "/" in run_id
    if os.getenv("FPS_SUPERVISED"):
        print("FPS_RUN " + str(folder.resolve()), flush=True)
    if tracked:
        runs.register(run_id, "running", args.config, parent)
    try:
        with console.capture(folder):
            try:
                instance = trainer(cfg, folder, run_id, state, resume=resume, parent=parent, diff=diff, source=source)
            except BaseException:
                start = state.get("iteration", 0)
                status.Progress(folder, run_id, cfg["run"], start, resume).update(start, "failed")
                raise
            del state
            args.training = True
            with robust.awake():
                instance.run()
    except BaseException:
        if tracked:
            runs.register(run_id, "failed")
        raise
    if tracked:
        runs.register(run_id, "stopped" if instance.stop else "finished")


def main(trainer):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = arguments(sys.argv[1:])
    try:
        robust.faults(os.getenv("FPS_FAULT", ""))
        launch(args, trainer)
    except (ValueError, FileNotFoundError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        if getattr(args, "training", False):
            raise
        print(f"fps-train: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
