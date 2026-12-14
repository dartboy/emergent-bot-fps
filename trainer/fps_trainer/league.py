"""Match assignments and ratings for local frozen snapshots and scripted opponents."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import PRESETS
from .robust import atomic
from .runs import model_id


def fade(steps, duration):
    return max(0.0, 1 - steps / duration) if duration else 1.0


def schedule(env, cfg, steps, anchored):
    shaping, anchor = cfg["shaping"], cfg["anchor"]
    factor = fade(steps, shaping["fade_steps"])
    weights = {k: shaping[k] * factor for k in ("explore", "no_target_shot")}
    beta = anchor["beta"] * fade(steps, anchor["fade_steps"]) if anchored else 0.
    env.set_reward_weights(weights)
    return weights, beta


def settle(pending, rewards, terminals, out, slots):
    """Close only on reward delivery. Remaining indices cross the rollout boundary."""
    done = out.done[slots].astype(bool)
    cols = np.flatnonzero(pending >= 0)
    rewards[pending[cols], cols] += out.reward[slots[cols]]
    terminals[pending[cols], cols] = done[cols]
    pending[done | out.valid[slots].astype(bool)] = -1
    return done.any()


def rate(ratings, a, b, score, fixed):
    ra, rb = ratings.setdefault(a, 1000.), ratings.setdefault(b, 1000.)
    delta = 16 * (score - 1 / (1 + 10 ** ((rb - ra) / 400)))
    if a not in fixed:
        ratings[a] += delta
    if b not in fixed:
        ratings[b] -= delta


def learner_slots(actors, worlds):
    return np.array([w * len(actors) + i for w in range(worlds)
                     for i, actor in enumerate(actors) if actor["policy"] == "external"])


def snapshot_file(name):
    # Legacy snapshots use decimal filenames. Full ids include directory separators.
    return (name if name.isdecimal() else hashlib.sha256(name.encode()).hexdigest()) + ".pt"


def snapshot_iteration(name):
    return int(name.rsplit("it", 1)[-1])


class League:
    def __init__(self, cfg, folder, rng, state=None, *, promote=False, run_id=None):
        self.cfg = cfg["league"]
        self.pool = cfg["opponents"]
        self.folder = folder
        self.run_id = run_id
        self.rng = rng
        self.fixed = {"scripted:" + s for s in PRESETS} | {"random"}
        fresh = state is None
        if fresh:
            ratings = dict.fromkeys(sorted(self.fixed | {"learner"}), 1000.)
            state = {"elo": ratings, "games": {}, "snapshots": [], "serial": 0, "calibration": None}
        if (promote or fresh) and self.cfg["calibration"]:
            path = Path(self.cfg["calibration"])
            table = json.loads(path.read_text(encoding="utf8"))["elo"]
            for key in self.fixed - {"random"}:
                state["elo"][key] = float(table[key])
            if state["elo"]["scripted:classic"] != 1000 or not all(map(math.isfinite, state["elo"].values())):
                raise ValueError("expected finite calibration with classic at 1000")
            state["calibration"] = str(path.resolve())
        self.state = state
        self.elo = state["elo"]
        self.games = state["games"]
        self.snapshots = state["snapshots"]
        self.saved = set(self.snapshots)
        self.active = {}
        self.queued = {}
        self.selected = []
        self.models = {}

    def path(self, name):
        return self.folder / snapshot_file(name)

    def snapshot(self, iteration, net, stage=None):
        import torch

        self.folder.mkdir(parents=True, exist_ok=True)
        name = model_id(self.run_id, iteration, stage) if self.run_id else str(iteration)
        with atomic(self.path(name)) as stream:
            torch.save({"model": net.state_dict(), "model_id": name}, stream)
        self.snapshots.append(name)
        self.elo[name] = self.elo["learner"]
        self.prune()

    def pinned(self):
        return {name for _, name in (*self.active.values(), *self.queued.values())
                if name in self.snapshots or name.isdecimal()}

    def prune(self):
        c = self.cfg
        keep = set(self.snapshots[-c["recent"]:]) | self.pinned()
        if period := c["milestone_every"]:
            keep.update(n for n in self.snapshots if snapshot_iteration(n) % period == 0)
        keep.update(sorted(self.snapshots, key=self.elo.get, reverse=True)[:c["top"]])
        difficult = [n for n in self.snapshots if self.games.get(n, [0, 0])[1] >= 5 and self.p(n) < .5]
        keep.update(sorted(difficult, key=self.p)[:c["weaknesses"]])
        for name in set(self.snapshots) - keep:
            self.snapshots.remove(name)
            if name not in self.saved:
                self.path(name).unlink(missing_ok=True)

    def committed(self):
        # The previous latest.pt must stay resumable until its replacement exists.
        # Pruned snapshots are deleted, so `--keep league` works from recent
        # checkpoints only; older ones fail with "missing league snapshot".
        for name in self.saved - set(self.snapshots):
            self.path(name).unlink(missing_ok=True)
        self.saved = set(self.snapshots)

    def p(self, name):
        score, games = self.games.get(name, (0, 0))
        return (score + 1) / (games + 2)

    def select(self):
        self.selected = []
        candidates = self.snapshots.copy() if self.cfg["enabled"] else []
        u, hard = self.cfg["uniform"], self.cfg["hard"]
        while candidates and len(self.selected) < self.cfg["active_snapshots"]:
            p = np.array([self.p(n) for n in candidates])
            w = p * (1 - p)
            prob = (1 - u - hard) * w / w.sum() + u / len(p) + hard * (1 - p) / (1 - p).sum()
            self.selected.append(candidates.pop(self.rng.choice(len(p), p=prob)))

    def queue(self, env, world, actor):
        if not self.pool:
            return
        pinned = self.pinned()
        choices = [n for n in self.selected if n in pinned or len(pinned) < self.cfg["active_snapshots"]]
        if choices and self.rng.random() < self.cfg["league_fraction"]:
            name = choices[self.rng.integers(len(choices))]
            entry = {"policy": "external"}
        else:
            weights = np.array([o.get("weight", 1.) for o in self.pool])
            entry = self.pool[self.rng.choice(len(weights), p=weights / weights.sum())]
            name = entry["policy"]
            if name == "scripted":
                name = "scripted:classic"
        self.state["serial"] += 1
        serial = self.state["serial"]
        env.set_policy(world, actor, entry["policy"], entry.get("temperature", 1.),
                       jitter=entry.get("jitter", 0.), knobs=entry.get("knobs"), assignment_id=serial)
        self.queued[world] = (serial, name)

    def start(self, env, out, actor):
        self.select()
        initial = env.spec["config"]["actors"][actor]["policy"]
        for w in range(env.worlds):
            if out.assignment_id[w] != 0:
                raise RuntimeError("expected configured episode zero")
            self.active[w] = (0, "scripted:classic" if initial == "scripted" else initial)
            self.queue(env, w, actor)

    def finish(self, env, out, episode, actor):
        w = episode["world"]
        serial, name = self.active[w]
        if serial != episode["assignment_id"] or episode["episode_id"] == out.episode_id[w]:
            raise RuntimeError("completed episode does not match active assignment")
        if w in self.queued:
            self.active[w] = self.queued.pop(w)
        if self.active[w][0] != out.assignment_id[w]:
            raise RuntimeError("queued assignment did not become active")
        # Assignment ids still rotate on auto-reset. Only a match actually
        # used the queued policy, so drills must never give it an Elo result.
        if episode.get("scenario_kind", "match") != "match":
            self.queue(env, w, actor)
            return None
        score = .5 if episode["winner"] == -1 else float(episode["winner"] != actor)
        rate(self.elo, "learner", name, score, self.fixed)
        record = self.games.setdefault(name, [0., 0])
        record[0] += score
        record[1] += 1
        self.queue(env, w, actor)
        return name

    def batches(self, out):
        groups = defaultdict(list)
        for w, (serial, name) in self.active.items():
            if out.assignment_id[w] != serial:
                raise RuntimeError("unexpected active assignment")
            if (name in self.snapshots or name.isdecimal()) and out.valid[2*w + 1]:
                groups[name].append(2*w + 1)
        return groups

    def infer(self, out, logits, hidden):
        import torch
        from .model import Policy

        for name in self.models.keys() - self.pinned():
            del self.models[name]
        device = hidden.device
        with torch.no_grad():
            for name, rows in self.batches(out).items():
                if name not in self.models:
                    model = Policy()
                    model.load_state_dict(torch.load(self.path(name), map_location="cpu", weights_only=True)["model"])
                    self.models[name] = model.to(device).eval().requires_grad_(False)
                h = hidden[rows]
                h[torch.as_tensor(out.first[rows], dtype=torch.bool, device=device)] = 0
                y, _, h = self.models[name].step(torch.as_tensor(out.vision[rows], device=device),
                                                 torch.as_tensor(out.state[rows], device=device), h)
                hidden[rows] = h
                logits[rows] = y.cpu().numpy()
