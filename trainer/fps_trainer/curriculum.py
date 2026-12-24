"""Resolved curricula, progression and live control. No tensor or simulator dependencies."""

import argparse
import json
import math
import re
import statistics
import tomllib
import uuid
from pathlib import Path

from . import robust, runs

METRICS = set("""
success goals_reached time_to_goal dummy_kills time_to_first_hit placement_miss
kills deaths damage_dealt damage_taken shots accuracy reward base_return shaping_return
duration_s visible_s distance_moved moving_share sprinting_share crouching_share
sliding_share jumps mean_engagement_distance cells_explored no_target_shots kills_per_minute
""".split())


def require(ok, message):
    if not ok:
        raise ValueError(f"curriculum: {message}")


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def load(path, iteration_scale=1.0):
    require(number(iteration_scale) and iteration_scale > 0, "iteration_scale must be finite and positive")
    try:
        with Path(path).open("rb") as f:
            plan = tomllib.load(f)
    except OSError as exc:
        raise ValueError(f"cannot read curriculum {path}: {exc}") from exc
    validate(plan)
    for stage in plan["stage"]:
        if "max_iters" in stage:
            high = max(1, round(stage["max_iters"] * iteration_scale))
            stage["max_iters"] = high
            stage["min_iters"] = min(high, round(stage.get("min_iters", 0) * iteration_scale))
    return plan


def validate(plan):
    require(plan.keys() == {"curriculum", "scenarios", "stage"}, "expected curriculum, scenarios and stage")
    opts, definitions, stages = plan["curriculum"], plan["scenarios"], plan["stage"]
    defaults = dict(name="curriculum", focus_share=.7, review_minutes=30, review_episodes=64,
                    regress_boost=2., blend_after_unlock=True)
    require(opts.keys() <= defaults.keys(), "unknown setting")
    for key, value in defaults.items():
        opts.setdefault(key, value)
    for key in ("focus_share", "review_minutes", "regress_boost"):
        require(number(opts[key]) and opts[key] > 0, key)
    require(opts["focus_share"] <= 1 and opts["regress_boost"] >= 1, "invalid share or boost")
    require(type(opts["review_episodes"]) is int and opts["review_episodes"] > 0, "review_episodes")
    require(opts["blend_after_unlock"] is True, "blend_after_unlock must be true")
    require(isinstance(stages, list) and stages, "no stages")
    for name, spec in definitions.items():
        require(name and spec.keys() <= {"kind", "params", "reward"}, f"invalid scenario {name}")
        require(spec["kind"] in ("move_goal", "navigate_goal", "explore", "dummy", "bot", "chase", "match"), name)
        require(spec["kind"] != "match" or "reward" not in spec, "match inherits game rewards")
    seen = set()
    for stage in stages:
        name, mix = stage["id"], stage["scenarios"]
        runs.check_name(name)
        require(name.casefold() not in seen | {"final", "blend"} and not re.fullmatch(r"it\d+", name),
                f"duplicate or reserved stage {name}")
        seen.add(name.casefold())
        require(stage.keys() <= {"id", "scenarios", "gate", "min_iters", "max_iters", "blend_weight"},
                f"unknown key in {name}")
        require(mix and mix.keys() <= definitions.keys(), f"empty mix or unknown scenario in {name}")
        stage.setdefault("blend_weight", 1.)
        require(all(number(x) and x > 0 for x in [*mix.values(), stage["blend_weight"]]), f"weights in {name}")
        low, high = stage.get("min_iters", 0), stage.get("max_iters", 0)
        require(type(low) is type(high) is int and 0 <= low <= high, f"iteration limits in {name}")
        if stage is stages[-1]:
            require("gate" not in stage, "last stage must be ungated")
            continue
        require(high > 0 and "gate" in stage, f"need max_iters and gate in {name}")
        stage.setdefault("min_iters", 0)
        gate = stage["gate"]
        require(type(gate.get("window")) is int and gate["window"] > 0, f"window in {name}")
        ids = gate.setdefault("scenarios", [s for s in mix if definitions[s]["kind"] != "explore"])
        require(isinstance(ids, list) and ids and set(ids) <= mix.keys(), f"gate scenarios in {name}")
        if "conditions" not in gate:
            gate["conditions"] = [{k: gate.pop(k) for k in list(gate) if k not in ("window", "scenarios")}]
        require(gate.keys() == {"window", "scenarios", "conditions"} and gate["conditions"], f"gate in {name}")
        for c in gate["conditions"]:
            require(c.get("metric") in METRICS, f"unknown metric in {name}")
            require(c.setdefault("aggregation", "mean") in ("mean", "median", "rate"), "aggregation")
            limits = c.keys() & {"min", "max"}
            require(len(limits) == 1 and len(c) == 3 and number(c[next(iter(limits))]), f"threshold in {name}")


def evaluate(gate, episodes, window=None):
    """Review samples have their own required size. Missing measurements never pass alone."""
    rows = []
    for c in gate["conditions"]:
        key = c["metric"]
        values = [e[key] for e in episodes if e.get(key) is not None]
        agg = c["aggregation"]
        value = None
        if values:
            if agg == "median":
                value = statistics.median(values)
            elif agg == "rate":
                value = statistics.fmean(map(bool, values))
            else:
                value = statistics.fmean(values)
        lower = "max" in c
        threshold = c["max" if lower else "min"]
        passed = value is not None and (value <= threshold if lower else value >= threshold)
        rows.append(dict(metric=key, aggregation=agg, value=value, threshold=threshold,
                         lower_is_better=lower, passed=passed))
    return len(episodes) >= (window or gate["window"]) and all(r["passed"] for r in rows), rows


def episode_info(e, tick_rate):
    actor = e["actors"][0]
    seconds = e["elapsed_ticks"] / tick_rate
    return {**actor, **{k: e[k] for k in ("scenario", "success", "goals_reached", "time_to_goal",
                                          "dummy_kills", "placement_miss")},
            "duration_s": seconds, "visible_s": actor["visible_ticks"] / tick_rate,
            "kills_per_minute": actor["kills"] * 60 / seconds if seconds else None,
            "accuracy": actor["hits"] / actor["shots"] if actor["shots"] else 0.}


def summary(name, episodes, gates):
    means = {k: statistics.fmean(e[k] for e in episodes) for k in ("reward", "kills", "deaths", "accuracy")} if episodes else {}
    return dict(scenario=name, count=len(episodes), gates=gates, **means)


class Curriculum:
    def __init__(self, plan, state=None):
        self.opts = plan["curriculum"]
        self.stages = {s["id"]: s for s in plan["stage"]}
        self.ids = list(self.stages)
        self.specs = {s: plan["scenarios"][s] for stage in self.stages.values() for s in stage["scenarios"]}
        self.state = state or dict(statuses={self.ids[0]: "active"}, ages=dict.fromkeys(self.ids, 0),
                                   windows={s: [] for s in self.ids}, hold=None, last_control=None,
                                   last_review=None, next_review=self.opts["review_minutes"] * 60)
        self.statuses = self.state["statuses"]

    @property
    def frontier(self):
        return self.ids[len(self.statuses) - 1]

    @property
    def focus(self):
        return self.state["hold"] or self.frontier

    @property
    def blend(self):
        return len(self.statuses) == len(self.ids) and not self.state["hold"]

    def adjust_aim(self, episodes):
        accuracy = sum(e["hits"] for e in episodes) / max(1, sum(e["shots"] for e in episodes))
        self.state["aim_accuracy"] = accuracy
        self.state["aim_share"] = 0. if accuracy > .45 else .05 if accuracy >= .30 else .25
        return accuracy

    def chase_weights(self):
        # Arena draws episodes, so divide desired decision shares by observed lengths.
        lengths = self.state.setdefault("lengths", {s: self.specs[s].get("params", {}).get("seconds", 60)
                                                    for s in self.specs})
        aim = self.state.get("aim_share", 0.)
        chase, match = (.40, .20) if aim == .25 else (.60 - aim, .25)
        mix = self.stages["pursuit"]["scenarios"]
        pursuit = {s: w for s, w in mix.items() if s == "recall" or self.specs[s]["kind"] == "chase"}
        shares = {s: chase * w / sum(pursuit.values()) for s, w in pursuit.items()}
        shares.update(aim_visible=aim * .4, strafe=aim * .6, navigate=.15, match=match)
        return {s: shares[s] / lengths[s] for s in self.specs}

    def weights(self):
        if self.opts["name"] == "chase":
            return self.chase_weights()
        shares = {}
        for name, status in self.statuses.items():
            boost = self.opts["regress_boost"] if status in ("regressed", "timed_out") else 1
            shares[name] = self.stages[name]["blend_weight"] * boost
        fixed = 0.
        if not self.blend:
            shares.pop(self.focus)
            fixed = self.opts["focus_share"] if shares else 1.
        total = sum(shares.values())
        shares = {s: v / total * (1 - fixed) for s, v in shares.items()}
        if fixed:
            shares[self.focus] = fixed
        weights = dict.fromkeys(self.specs, 0.)
        for name, share in shares.items():
            mix = self.stages[name]["scenarios"]
            for s, w in mix.items():
                weights[s] += share * w / sum(mix.values())
        return weights

    def scenarios(self):
        return [dict(self.specs[s], id=s, weight=w) for s, w in self.weights().items()]

    def observe(self, episode):
        if self.opts["name"] == "chase":
            s = episode["scenario"]
            lengths = self.state["lengths"]
            lengths[s] += .02 * (max(.05, episode["decisions"] / 20) - lengths[s])
            if s == "strafe":
                window = self.state.setdefault("aim_window", [])
                window.append((episode["hits"], episode["shots"]))
                if len(window) >= 64:
                    self.adjust_aim([dict(hits=h, shots=n) for h, n in window])
                    window.clear()
        gate = self.stages[self.focus].get("gate")
        if gate and episode["scenario"] in gate["scenarios"]:
            window = self.state["windows"][self.focus]
            window.append({c["metric"]: episode[c["metric"]] for c in gate["conditions"]})
            del window[:-gate["window"]]

    def metrics(self):
        gate = self.stages[self.focus].get("gate")
        return evaluate(gate, self.state["windows"][self.focus]) if gate else (False, [])

    def unlock(self, result):
        self.statuses[self.frontier] = result
        self.statuses[self.ids[len(self.statuses)]] = "active"

    def tick(self, command=None):
        name = self.focus
        stage = self.stages[name]
        self.state["ages"][name] += 1
        age = self.state["ages"][name]
        if command:
            action, target = command.get("action"), command.get("stage") or name
            self.state["last_control"] = command["id"]
            if action == "hold" and isinstance(target, str) and target in self.statuses:
                self.state["hold"] = target
            elif action == "release":
                self.state["hold"] = None
            elif action == "advance":
                self.state["hold"] = None
                if name == self.frontier and name != self.ids[-1]:
                    self.unlock("advanced")
            else:
                return "control_rejected"
            return "control_" + action
        if not self.state["hold"] and "gate" in stage:
            if age >= stage["min_iters"] and self.metrics()[0]:
                self.unlock("passed")
                return "stage_passed"
            if age >= stage["max_iters"]:
                self.unlock("timed_out")
                return "stage_timed_out"

    def reviewed(self, results, iteration):
        for row in results:
            name = row["scenario"]
            if self.statuses[name] in ("passed", "regressed"):
                self.statuses[name] = "passed" if row["passed"] else "regressed"
        self.state["last_review"] = dict(iteration=iteration, rows=results)

    def progress(self):
        return dict(stage=self.focus, stage_age=self.state["ages"][self.focus], blend=self.blend,
                    unlocked_stages=[dict(id=k, status=v) for k, v in self.statuses.items()],
                    gate_metrics=self.metrics()[1], gate_count=len(self.state["windows"][self.focus]),
                    **{k: self.state[k] for k in ("last_review", "hold", "last_control")})

    def poll(self, folder):
        try:
            cmd = json.loads((folder / "control.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            return
        if isinstance(cmd, dict) and isinstance(cmd.get("id"), str) and cmd["id"] and cmd["id"] != self.state["last_control"]:
            return cmd


def return_scales(stats, labels, returns):
    """Merge batch moments by scenario and return a divisor per valid transition."""
    groups = {}
    for name, value in zip(labels, returns, strict=True):
        if math.isfinite(value):
            groups.setdefault(name, []).append(value)
    scales = {}
    for name, values in groups.items():
        n, mean, m2 = stats.get(name, (0, 0., 0.))
        count = len(values)
        avg = statistics.fmean(values)
        delta = avg - mean
        total = n + count
        m2 += math.fsum((v - avg) ** 2 for v in values) + delta ** 2 * n * count / total
        stats[name] = (total, mean + delta * count / total, m2)
        std = math.sqrt(m2 / total)
        scales[name] = std if std > 1e-8 else 1.
    return [scales.get(name, 1.) for name in labels]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fps-curriculum")
    parser.add_argument("action", choices=("advance", "hold", "release"))
    parser.add_argument("ref")
    parser.add_argument("stage", nargs="?")
    args = parser.parse_args(argv)
    if args.stage and args.action != "hold":
        parser.error("only hold accepts a stage")
    try:
        ref = runs.resolve(args.ref)
        if ref.path != ref.folder / "checkpoints/latest.pt":
            parser.error("control needs a run or latest.pt")
        if not ref.metadata().get("config", {}).get("curriculum"):
            parser.error("expected a curriculum run")
        cmd = dict(id=uuid.uuid4().hex, action=args.action, stage=args.stage)
        robust.write_text(ref.folder / "control.json", json.dumps(cmd) + "\n")
        print(f"Queued {args.action} {cmd['id']}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
