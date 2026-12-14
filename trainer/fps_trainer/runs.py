"""Run identities, checkpoint references and lineage. Standard library only."""

import argparse
import datetime as dt
import itertools
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .robust import write_text

RUNS = Path(__file__).resolve().parents[1] / "runs"
PROGRAMS = ("foundation", "selfplay", "exp", "bc", "misc")
PARTS = {"optimizer": ("optimizer",), "counters": ("iteration", "decisions", "episodes", "env_steps"),
         "league": ("league",)}


def model_id(run, iteration, stage=None):
    return f"{run}@{stage + '.' if stage else ''}it{iteration}"


def parse_keep(value):
    parts = set(value.split(","))
    if not parts <= PARTS.keys():
        raise ValueError("expected comma-separated optimizer,counters,league")
    return parts


def fork_state(source, keep):
    state = {"model": source["model"], "spec": source.get("spec")}
    for part in keep:
        for key in PARTS[part]:
            if key not in source:
                raise ValueError(f"cannot keep {part}: checkpoint lacks {key}")
            state[key] = source[key]
    return state


def overrides(items):
    result = {}
    for item in items:
        key, _, literal = item.partition("=")
        if not re.fullmatch(r"\w+(?:\.\w+)+", key):
            raise ValueError(f"expected section.key=value: {item}")
        parsed = tomllib.loads("value = " + literal)
        if parsed.keys() != {"value"}:
            raise ValueError(f"expected one TOML value: {item}")
        result[key] = parsed["value"]
    return result


def config_diff(before, after, prefix=""):
    diff = {}
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key), after.get(key)
        if isinstance(a, (dict, type(None))) and isinstance(b, (dict, type(None))) and (a or b):
            diff.update(config_diff(a or {}, b or {}, prefix + key + "."))
        elif a != b or type(a) != type(b):
            diff[prefix + key] = {"before": a, "after": b}
    return diff


def check_name(name):
    if not re.fullmatch(r"[\w-][\w.-]*", name) or name.endswith("."):
        raise ValueError(f"invalid name: {name!r}")


def create(cfg, config_path):
    run = cfg["run"]
    folder = RUNS / run["program"]
    for n in itertools.count(1):
        name = run["name"] or f"{Path(config_path).stem}-{n}"
        check_name(name)
        path = folder / name
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            if run["name"]:
                raise ValueError(f"run already exists: {path}") from None
            continue
        run["name"] = name
        return path


@dataclass(frozen=True)
class Reference:
    folder: Path
    path: Path
    milestone: str | None = None

    @property
    def id(self):
        if self.folder.is_relative_to(RUNS):
            return self.folder.relative_to(RUNS).as_posix()
        return str(self.folder)

    def metadata(self):
        file = self.folder / "run.json"
        return json.loads(file.read_text(encoding="utf8")) if file.is_file() else {}

    def parent(self, state):
        path = self.path
        if self.milestone is None and path.name == "latest.pt" and "iteration" in state:
            numbered = path.with_name(f"it{state['iteration']:06d}.pt")
            if numbered.is_file():
                path = numbered
        return dict(run=state.get("training", {}).get("run_id", self.id),
                    checkpoint=str(path), milestone=self.milestone)


def resolve(ref, *, show=False):
    raw = Path(ref)
    if raw.suffix == ".pt" and not raw.is_dir() and not (RUNS / raw).is_dir():
        path = raw.resolve()
        folder = path.parent
        milestone = path.stem if folder.name == "milestones" else None
        if folder.name in ("checkpoints", "milestones"):
            folder = folder.parent
    else:
        base, sep, target = str(ref).partition("@")
        folder = Path(base)
        if not folder.is_absolute() and (RUNS / folder).is_dir():
            folder = RUNS / folder
        if not folder.is_dir():
            raise FileNotFoundError(f"missing run: {base}")
        folder = folder.resolve()
        milestone = None
        if not sep:
            path = folder / "checkpoints/latest.pt"
            if show and (folder / "run.json").is_file():
                return Reference(folder, path)
        elif re.fullmatch(r"it[0-9]+", target):
            path = folder / "checkpoints" / f"it{int(target[2:]):06d}.pt"
        else:
            check_name(target)
            milestone = target
            path = folder / "milestones" / f"{target}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    return Reference(folder, path, milestone)


def registry():
    file = RUNS / "registry.jsonl"
    if not file.exists():
        return {}
    rows = map(json.loads, file.read_text(encoding="utf8").splitlines())
    return {row["id"]: row for row in rows}


def register(run_id, status, config=None, parent=None):
    rows = registry()
    if isinstance(parent, str):
        parent = dict(run=parent, checkpoint="latest.pt", milestone=None)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    row = rows.setdefault(run_id, dict(id=run_id, program=run_id.split("/")[0],
                                      parent=parent and parent["run"],
                                      fork_point=parent and (parent["milestone"] or Path(parent["checkpoint"]).stem),
                                      config_path=str(Path(config).resolve()) if config else None,
                                      started_at=now))
    row.update(status=status, updated_at=now, ended_at=None if status == "running" else now)
    write_text(RUNS / "registry.jsonl", "".join(json.dumps(r) + "\n" for r in rows.values()))


def tree(rows):
    def visit(row, indent):
        edge = f" (from {row['parent']}@{row['fork_point']})" if row["parent"] else ""
        print(indent + row["id"] + edge)
        for child in rows.values():
            if child["parent"] == row["id"]:
                visit(child, indent + "  ")

    for row in rows.values():
        if row["parent"] not in rows:
            visit(row, "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("tree")
    commands.add_parser("show").add_argument("ref")
    args = parser.parse_args()
    rows = registry()
    if args.command == "list":
        for row in rows.values():
            print(row["id"], row["status"], row["updated_at"], row["config_path"])
    elif args.command == "tree":
        tree(rows)
    else:
        try:
            ref = resolve(args.ref, show=True)
            info = ref.metadata()
            print(json.dumps(dict(id=ref.id, registry=rows.get(ref.id), checkpoint=str(ref.path),
                                  parent=info.get("parent", info.get("training", {}).get("parent")),
                                  config_diff=info.get("config_diff"),
                                  commit=info.get("trainer_commit"), config=info.get("config")), indent=2))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
