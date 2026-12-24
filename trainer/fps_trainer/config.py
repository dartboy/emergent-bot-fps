"""Run configuration: a TOML file, merged over the defaults below.

Sections:

- `[run]`: name, seed, iterations, device, checkpoint cadence.
- `[ppo]`: recurrent PPO hyperparameters.
- `[record]`: how often sample episodes are saved for the game's viewer.
- `[env]`: passed to arena-env verbatim (crates/arena-env/src/config.rs:
  worlds, threads, match_seconds, actors, map, tuning, jitter, reward).
- `[[opponents]]`: the opponent pool. Each world draws an opponent per
  episode by weight (preset, temperature, jitter and optional knobs).
- `[shaping]`, `[anchor]` and `[league]`: world-step fades and frozen opponents.

Every key is optional; unknown keys are an error, so a typo cannot silently
fall back to a default.
"""

from __future__ import annotations

import copy
import math
import tomllib
from pathlib import Path
from typing import Any

from . import curriculum
from .runs import PROGRAMS

PRESETS = ("classic", "hesitant", "overcorrector", "tagger", "camper", "parkour")
DEFAULTS: dict[str, Any] = {
    "curriculum": {"file": "", "iteration_scale": 1.0},
    "shaping": {"no_target_shot": 0.0, "explore": 0.0, "fade_steps": 50_000_000},
    "anchor": {"beta": 0.5, "fade_steps": 30_000_000},
    "league": {
        "enabled": False, "snapshot_every": 25, "active_snapshots": 4,
        "league_fraction": 0.5, "uniform": 0.1, "hard": 0.1,
        "recent": 16, "top": 4, "weaknesses": 4, "milestone_every": 500,
        "calibration": "",
    },
    "supervisor": {"max_restarts_per_hour": 6},
    "log": {"every": 1, "summary_every": 25},
    "run": {
        "checkpoint_minutes": 10,
        "keep_checkpoints": 10,
        "keep_every": 500,
        "env_retries": 5,
        "name": "",
        "program": "misc",
        "seed": 1,
        # Training iterations (one rollout + one update each); 0 = until stopped.
        "iterations": 0,
        "hours": 0.0,
        "hourly_milestones": False,
        "device": "cuda",
        "checkpoint_every": 50,
        # Export ONNX + manifest with every checkpoint.
        "export": True,
        "torch_threads": 4,
    },
    "ppo": {
        "max_bad_updates": 3,
        "rollback_cooldown": 50,
        # Decision periods per rollout (20 per second); also the BPTT window.
        "rollout_steps": 128,
        "epochs": 4,
        # Learner slots are split into this many minibatches (whole sequences).
        "minibatches": 4,
        "lr": 2.5e-4,
        "anneal_lr": False,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip": 0.2,
        "value_clip": 0.2,
        "value_coef": 0.5,
        "entropy_coef": 0.002,
        "max_grad_norm": 0.5,
        # Stop an update's epochs early once approx KL passes this (0 = never).
        "target_kl": 0.05,
        # With --init: train only the value head for this many iterations
        # (policy and trunk frozen; fades don't advance) so the critic of a
        # BC-initialised policy catches up before PPO moves the policy.
        "critic_warmup_iters": 5,
    },
    "record": {
        # Save one sample episode every N iterations (0 = off) ...
        "every": 25,
        # ... and one at each checkpoint.
        "at_checkpoint": True,
    },
    "env": {
        "worlds": 96,
        "threads": 0,
        "match_seconds": 120,
        "actors": [
            {"policy": "external", "temperature": 1.0},
            {"policy": "scripted", "temperature": 0.5},
        ],
        "jitter": {"fraction": 0.1},
    },
    "opponents": [
        {"policy": "scripted", "temperature": 0.5, "weight": 3.0},
        {"policy": "random", "temperature": 1.0, "weight": 1.0},
    ],
}

# Sections checked key by key (env is checked by Rust).
_CHECKED = ("curriculum", "supervisor", "log", "run", "ppo", "record", "shaping", "anchor", "league")


def load(path: str | Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    user: dict[str, Any] = {}
    if path is not None:
        try:
            with open(path, "rb") as f:
                user = tomllib.load(f)
        except OSError as exc:
            raise ValueError(f"cannot read config {path}: {exc}") from exc
    for key, value in user.items():
        if key not in cfg:
            raise ValueError(f"unknown config section [{key}]")
        if key in _CHECKED:
            for k in value:
                if k not in cfg[key]:
                    raise ValueError(f"unknown key {key}.{k}")
            cfg[key].update(value)
        elif key == "env":
            cfg["env"].update(value)
        else:
            cfg[key] = value
    for dotted, value in (overrides or {}).items():
        section, *keys, k = dotted.split(".")
        if section not in (*_CHECKED, "env") or (section != "env" and keys):
            raise ValueError(f"unknown key {dotted}")
        if section in _CHECKED and k not in cfg[section]:
            raise ValueError(f"unknown key {dotted}")
        target = cfg[section]
        for key in keys:
            target = target.setdefault(key, {})
            if not isinstance(target, dict):
                raise ValueError(f"expected table in {dotted}")
        target[k] = value
    options = cfg.pop("curriculum")
    file = options["file"]
    if "curriculum" in user or any(k.startswith("curriculum.") for k in overrides or {}):
        if not isinstance(file, str) or not file:
            raise ValueError("expected curriculum.file")
        if "scenarios" in cfg["env"]:
            raise ValueError("cannot combine curriculum and env.scenarios")
        plan = curriculum.load((Path(path).parent if path else Path.cwd()) / file, options["iteration_scale"])
        cfg["curriculum"] = plan
        cfg["env"]["scenarios"] = curriculum.Curriculum(plan).scenarios()
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    if cfg["run"].get("program", "misc") not in PROGRAMS or not isinstance(cfg["run"]["name"], str):
        raise ValueError(f"expected string run.name and run.program in {PROGRAMS}")
    for section in ("run", "ppo", "record", "supervisor", "log"):
        for key, default in DEFAULTS[section].items():
            value = cfg[section][key]
            if key == "checkpoint_minutes" or type(default) is float:
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {section}.{key}")
            elif type(value) is not type(default) or (type(value) is int and value < 0):
                raise ValueError(f"invalid {section}.{key}")
    if not cfg["run"]["torch_threads"] or not cfg["run"]["keep_checkpoints"]:
        raise ValueError("torch_threads and keep_checkpoints must be positive")
    actors = cfg["env"]["actors"]
    scenarios = cfg["env"].get("scenarios", [])
    if not isinstance(scenarios, list) or any(not isinstance(s, dict) or "kind" not in s for s in scenarios):
        raise ValueError("env.scenarios must be a list of scenario tables with a kind")
    if any(s["kind"] != "match" for s in scenarios) and (not actors or actors[0]["policy"] != "external"):
        raise ValueError("curriculum drills require an external learner in slot 0")
    if cfg["run"]["program"] == "selfplay" and any(s["kind"] != "match" for s in scenarios):
        raise ValueError("selfplay requires match scenarios")
    if any(s["kind"] == "match" and s.get("reward") for s in scenarios):
        raise ValueError("match inherits the run reward")
    if any(cfg["env"].get("reward", {}).get(k) for k in ("goal_reached", "goal_approach")):
        raise ValueError("goal rewards belong in drill overrides")
    learners = [a for a in actors if a["policy"] == "external"]
    if not learners:
        raise ValueError("env.actors needs at least one external (learning) actor")
    for a in learners:
        if not a.get("temperature", 1.0) > 0:
            raise ValueError("a learning actor needs a temperature > 0 (PPO scores sampled actions)")
    league = cfg["league"]
    if type(league["enabled"]) is not bool or not isinstance(league["calibration"], str):
        raise ValueError("league.enabled must be boolean and league.calibration a path string")
    if league["enabled"] and (actors[0]["policy"] != "external" or len(learners) != 1
                              or not cfg["opponents"]):
        raise ValueError("league requires learner 0, an internal opponent and a nonempty pool")
    for key in ("snapshot_every", "active_snapshots", "recent", "top", "weaknesses", "milestone_every"):
        if type(league[key]) is not int or league[key] < int(key in ("snapshot_every", "active_snapshots", "recent")):
            raise ValueError(f"invalid league.{key}")
    if any(not 0 <= league[k] <= 1 for k in ("league_fraction", "uniform", "hard")) or league["uniform"] + league["hard"] > 1:
        raise ValueError("invalid league sampling fractions")
    for section in ("shaping", "anchor"):
        fade = cfg[section]["fade_steps"]
        if type(fade) is not int or fade < 0 or not all(map(math.isfinite, cfg[section].values())):
            raise ValueError(f"invalid {section} schedule")
    if cfg["anchor"]["beta"] < 0:
        raise ValueError("anchor.beta must be nonnegative")
    for o in cfg["opponents"]:
        extra = o.keys() - {"policy", "temperature", "weight", "jitter", "knobs"}
        if extra:
            raise ValueError(f"unknown opponent keys {extra}")
        if not 0 <= o.get("jitter", 0) <= 1 or not 0 <= o.get("temperature", 1) < math.inf:
            raise ValueError("invalid opponent jitter or temperature")
        if not isinstance(o.get("knobs", {}), dict) or not all(map(math.isfinite, o.get("knobs", {}).values())):
            raise ValueError("knobs must be a flat numeric table")
        if o.get("policy") not in {"scripted", "random", *("scripted:" + s for s in PRESETS)}:
            raise ValueError(f"opponent policy must be scripted or random, got {o.get('policy')!r}")
        if not 0 < o.get("weight", 1.0) < math.inf:
            raise ValueError("opponent weights must be > 0")
    p = cfg["ppo"]
    if type(p["critic_warmup_iters"]) is not int or p["critic_warmup_iters"] < 0:
        raise ValueError("ppo.critic_warmup_iters must be a nonnegative integer")
    if p["rollout_steps"] < 1 or p["epochs"] < 1 or p["minibatches"] < 1:
        raise ValueError("rollout_steps, epochs and minibatches must be >= 1")
