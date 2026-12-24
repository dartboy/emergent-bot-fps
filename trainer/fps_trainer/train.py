"""Headless recurrent PPO against a weighted pool and frozen snapshots.

    uv run fps-train new configs/fragger.toml
    uv run fps-train resume misc/fragger

A run folder `runs/<program>/<run>/` holds:

- `run.json`: the resolved config, the environment spec (SIM_VERSION,
  MAPGEN_VERSION, contract versions), the environment seed and the trainer
  commit (`run-resume-it<N>.json` for each resume);
- `metrics.jsonl`: one line per iteration (losses, throughput, episode stats);
- `checkpoints/`: `it<N>.pt` and `latest.pt` (model, optimizer, counters);
- `export/<model_id>/`: the ONNX model and its manifest, per checkpoint;
- `episodes/`: sample episodes (fps-recording-v1) for the game's viewer.

Rollouts are a [steps, learner slots] grid. A slot with no observation in a
step (its actor is dead) is masked: its GRU state is held, and it has no
transition. `first` zeroes the GRU state. A transition's reward is what the
environment delivers with the slot's next valid observation or with `done`;
`done` ends the match, so that transition is terminal.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from arena_env import ArenaEnv

from . import console, curriculum, robust, runs, status
from .robust import guarded
from .league import League, learner_slots, schedule, settle
from .model import MOVE_MEAN, MOVE_SPREAD, LOOK_X, LOOK_Y, BUTTONS, MARKER, LOG_SPREAD_MIN, LOG_SPREAD_MAX
from .export import export, trainer_commit
from .model import HIDDEN_SIZE, LOGITS_SIZE, STATE_SIZE, VISION_SHAPE, Policy, decode_vision, encode_vision, score


def policy_kl(logits, target, temperature):
    """KL(learner || anchor) of the independent pre-clamp action heads."""
    d = torch.distributions

    def distributions(x):
        std = x[:, MOVE_SPREAD].clamp(LOG_SPREAD_MIN, LOG_SPREAD_MAX).exp() * temperature
        return (
            d.Normal(x[:, MOVE_MEAN].tanh(), std),
            d.Categorical(logits=x[:, LOOK_X] / temperature),
            d.Categorical(logits=x[:, LOOK_Y] / temperature),
            d.Categorical(logits=x[:, MARKER] / temperature),
            d.Bernoulli(logits=x[:, BUTTONS] / temperature),
        )

    return sum(d.kl_divergence(a, b).reshape(len(logits), -1).sum(-1)
               for a, b in zip(distributions(logits), distributions(target)))


def check_contract(saved, spec):
    for key in ("policy_contract", "observation_format", "state_layout", "action_layout",
                "hidden_size", "state_size", "vision_shape", "logits_size", "decision_every",
                "marker_choices", "look_bins", "log_spread", "tick_rate"):
        # v5 adds a class only on curriculum maps. All v4 inputs retain their values.
        if key == "observation_format" and saved.get(key) == 4 and spec[key] == 5:
            continue
        if saved.get(key) != spec[key]:
            raise ValueError(f"incompatible {key}: checkpoint {saved.get(key)}, env {spec[key]}")


def load_weights(net, path, spec, expected=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"required checkpoint missing: {path}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if expected and digest != expected:
            raise ValueError(f"anchor hash mismatch: {path}")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=False)
    if "spec" in state:
        check_contract(state["spec"], spec)
    net.load_state_dict(state["model"])
    return {"path": str(path), "sha256": digest}


class Rollout:
    """GPU storage for one rollout of T steps over N learner slots."""

    def __init__(self, t: int, n: int, device: torch.device):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        self.vision = z(t, n, *VISION_SHAPE, dtype=torch.uint8)
        self.state = z(t, n, STATE_SIZE)
        self.valid = z(t, n, dtype=torch.bool)
        self.first = z(t, n, dtype=torch.bool)
        self.move = z(t, n, 2)
        self.look = z(t, n, 2, dtype=torch.int64)
        self.marker = z(t, n, dtype=torch.int64)
        self.buttons = z(t, n, 6)
        self.logp = z(t, n)
        self.value = z(t, n)
        self.reward = z(t, n)
        self.term = z(t, n)
        self.h0 = z(n, HIDDEN_SIZE)
        self.anchor = z(t, n, LOGITS_SIZE)
        self.adv = z(t, n)
        self.ret = z(t, n)


class EnvFailure(Exception):
    pass


class Rollback(Exception):
    pass


class Trainer:
    curriculum = None
    return_stats = None
    stage = None

    def __init__(self, cfg: dict[str, Any], run_dir: Path, run_id, state, *, resume=False,
                 parent=None, diff=None, source=None):
        self.cfg = cfg
        self.run_dir = run_dir
        self.run_id = run_id
        self.parent = parent
        self.diff = diff or {}
        r, p = cfg["run"], cfg["ppo"]
        torch.set_num_threads(r["torch_threads"])
        if r["device"].startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is not available: install the CUDA PyTorch build (uv sync) or set run.device = 'cpu'")
        try:
            self.device = torch.device(r["device"])
        except RuntimeError as exc:
            raise ValueError(f"invalid device: {r['device']}") from exc
        torch.manual_seed(r["seed"])
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Off: the batch (valid rows) changes size every step, and re-tuning per size costs more than it saves.
        torch.backends.cudnn.benchmark = False

        # A resumed run must not replay the episodes it already played: its
        # environment seed also depends on the iteration it resumes from.
        start = state.get("iteration", 0)
        self.recovery = robust.Recovery(run_dir, start, robust.faults(os.getenv("FPS_FAULT", "")))
        self.resume = resume
        self.metrics_size = state.get("metrics_size")
        self.cooldown = state.get("cooldown", 0)
        self.bad = state.get("bad", [])
        self.rollbacks = self.recovery.rollbacks
        self.env_errors = []
        self.env_seed = r["seed"] if start == 0 else (r["seed"] * 1_000_003 + start) % 2**53
        if cfg.get("curriculum"):
            self.curriculum = curriculum.Curriculum(cfg["curriculum"], state.get("curriculum"))
            self.review_envs = {}
            self.interval = defaultdict(list)
            self.previous_rewards = {}
            self.stage = state.get("model_stage", self.curriculum.focus)
        self.return_stats = state.get("return_stats", {})
        self.env = self.make_env()
        self.spec = self.env.spec
        actors = self.spec["config"]["actors"]
        self.n_actors = len(actors)
        self.learner_actors = [i for i, a in enumerate(actors) if a["policy"] == "external"]
        self.opponent_actors = [i for i, a in enumerate(actors) if a["policy"] != "external"]
        self.temperature = float(actors[self.learner_actors[0]]["temperature"])
        if any(float(actors[i]["temperature"]) != self.temperature for i in self.learner_actors):
            raise ValueError("every learning actor must use the same temperature")
        self.slots = learner_slots(actors, self.env.worlds)
        self.n = len(self.slots)

        self.net = Policy().to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], eps=1e-5)
        self.iteration = start
        self.decisions = state.get("decisions", 0)
        self.episodes = state.get("episodes", 0)
        self.env_steps = state.get("env_steps", 0)
        self.init_ref = state.get("init")
        self.anchor_ref = state.get("anchor")
        self.anchor = None
        if state.get("spec") is not None:
            check_contract(state["spec"], self.spec)
        if "model" in state:
            self.net.load_state_dict(state["model"])
        if "optimizer" in state:
            self.opt.load_state_dict(state["optimizer"])
            if not resume:
                for group in self.opt.param_groups:
                    group["lr"] = p["lr"]

        self.rng = np.random.default_rng(r["seed"] + 7919 * self.iteration)
        if self.anchor_ref:
            self.anchor = Policy().to(self.device).eval().requires_grad_(False)
            self.anchor_ref = load_weights(self.anchor, self.anchor_ref["path"], self.spec,
                                           self.anchor_ref.get("sha256"))
        if resume:
            self.restore_rng(state)
        self.league = League(cfg, run_dir / "league", self.rng, state.get("league"), run_id=run_id)
        self.visible = np.zeros(self.env.slots, np.int64)
        for name in self.league.snapshots:
            if source:
                self.league.folder.mkdir(parents=True, exist_ok=True)
                path = self.league.path(name)
                robust.copy(source / "league" / path.name, path)
            if not self.league.path(name).is_file():
                raise FileNotFoundError(f"missing league snapshot {name}")
        # Row zero is reserved for a previous rollout's unsettled decision.
        self.buf = Rollout(p["rollout_steps"] + 1, self.n, self.device)
        self.carry = Rollout(1, self.n, self.device)
        if cfg["env"].get("scenarios"):
            for buf in (self.buf, self.carry):
                buf.scenarios = np.empty(tuple(buf.valid.shape), dtype=object)
        self.anchor_h = torch.zeros(self.n, HIDDEN_SIZE, device=self.device)
        self.frozen_h = torch.zeros(self.env.slots, HIDDEN_SIZE, device=self.device)
        self.h = torch.zeros(self.n, HIDDEN_SIZE, device=self.device)
        self.logits_np = np.zeros((self.env.slots, LOGITS_SIZE), np.float32)
        self.pending_records: dict[int, int] = {}  # world -> iteration that asked for it
        self.next_record_world = 0
        self.episode_log: list[dict[str, Any]] = []
        self.stop = False

    def make_env(self):
        cfg = dict(self.cfg["env"], seed=self.env_seed)
        if self.curriculum:
            cfg["scenarios"] = self.curriculum.scenarios()
        return ArenaEnv(cfg)

    # -- opponents and recordings ------------------------------------------

    @guarded("record_request")
    def request_recording(self, reason: str) -> None:
        """Record some world's next episode (it plays out over the next iterations)."""
        if self.recovery.disabled.intersection(("record_save", "record_collect")):
            return
        for _ in range(self.env.worlds):
            w = self.next_record_world
            self.next_record_world = (w + 1) % self.env.worlds
            if w not in self.pending_records:
                self.env.record_next(
                    w,
                    {
                        "run": self.run_id,
                        "requested_at_iteration": self.iteration,
                        "reason": reason,
                        "decisions": self.decisions,
                        "learner_actors": self.learner_actors,
                        "trainer_commit": self.commit,
                    },
                )
                self.pending_records[w] = self.iteration
                return

    @guarded("record_collect")
    def save_recordings(self) -> None:
        for world, episode, text in self.env.take_recordings():
            it = self.pending_records.pop(world, self.iteration)
            self.save_episode(it, world, episode, text)

    @guarded("record_save")
    def save_episode(self, it, world, episode, text):
        folder = self.run_dir / "episodes"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"it{it:06d}_w{world:03d}_e{episode:05d}.json"
        robust.write_text(path, text)
        print(f"  episode saved: {path.relative_to(self.run_dir)}")

    # -- rollout -------------------------------------------------------------

    @torch.no_grad()
    def collect(self, out) -> Any:
        b, dev, t_steps = self.buf, self.device, self.cfg["ppo"]["rollout_steps"]
        self.weights, self.beta = schedule(self.env, self.cfg, self.env_steps, self.anchor is not None)
        cadence = self.spec["decision_every"]
        self.ticks = t_steps * self.env.worlds * cadence
        carry = self.carry
        fields = ("vision", "state", "first", "move", "look", "buttons", "marker", "logp", "value", "anchor")
        for key in fields:
            getattr(b, key)[0].copy_(getattr(carry, key)[0])
        mixed = bool(self.cfg["env"].get("scenarios"))
        if mixed:
            b.scenarios[0] = carry.scenarios[0]
        b.valid[0].copy_(carry.valid[0])
        b.h0.copy_(torch.where(b.valid[0, :, None], carry.h0, self.h))
        pending = np.where(b.valid[0].cpu().numpy(), 0, -1)
        reward_np = np.zeros((t_steps + 1, self.n), np.float32)
        reward_np[0] = carry.reward[0].cpu().numpy()
        term_np = np.zeros_like(reward_np)
        cols = np.arange(self.n)
        for k in range(1, t_steps + 1):
            valid = out.valid[self.slots].astype(bool)
            first = out.first[self.slots].astype(bool)
            idx = np.nonzero(valid)[0]
            rows = self.slots[idx]
            vt = torch.from_numpy(valid).to(dev)
            ft = torch.from_numpy(first).to(dev)
            b.valid[k] = vt
            b.first[k] = ft
            self.h[ft] = 0.0
            self.anchor_h[ft] = 0.0
            self.logits_np[:] = 0.0
            it = torch.from_numpy(idx).to(dev)
            if len(idx):
                vision = torch.from_numpy(out.vision[rows]).to(dev)
                state = torch.from_numpy(out.state[rows]).to(dev)
                b.vision[k, it] = encode_vision(vision)
                b.state[k, it] = state
                carry.h0[it] = self.h[it]
                if self.beta:
                    target, _, ah = self.anchor.step(vision, state, self.anchor_h[it])
                    self.anchor_h[it] = ah
                    b.anchor[k, it] = target
                logits, value, h = self.net.step(vision, state, self.h[it])
                self.h[it] = h
                b.value[k, it] = value
                self.logits_np[rows] = logits.float().cpu().numpy()

            if self.cfg["league"]["enabled"]:
                self.league.infer(out, self.logits_np, self.frozen_h)
            seen = out.vision[rows, 6].any(axis=(1, 2))
            self.visible[rows] += seen * cadence
            try:
                if k == 1 and self.recovery.fire("env"):
                    raise RuntimeError("injected env failure")
                if mixed:
                    # step can auto-reset, so label the observation before answering it.
                    b.scenarios[k] = np.repeat(self.env.active_scenarios(), len(self.learner_actors))
                out = self.env.step(self.logits_np)
            except Exception as exc:
                raise EnvFailure(str(exc)) from exc
            if not self.warming_up():
                self.env_steps += self.env.worlds
            if not (out.acted[rows] == 1).all():
                raise RuntimeError("the environment refused some logits")
            if len(idx):
                move = torch.from_numpy(out.act_move[rows]).to(dev)
                look = torch.from_numpy(out.act_look[rows].astype(np.int64)).to(dev)
                buttons = torch.from_numpy(out.act_buttons[rows].astype(np.float32)).to(dev)
                b.move[k, it], b.look[k, it], b.buttons[k, it] = move, look, buttons
                marker = torch.from_numpy(out.act_marker[rows].astype(np.int64)).to(dev)
                b.marker[k, it] = marker
                lp, _ = score(logits, move, look, buttons, marker, self.temperature)
                b.logp[k, it] = lp
                pending[idx] = k
                self.decisions += len(idx)

            # Rewards belong to each slot's open transition; done closes it.
            if settle(pending, reward_np, term_np, out, self.slots):
                self.on_episodes(out, rows[seen])
        b.reward.copy_(torch.from_numpy(reward_np))
        b.term.copy_(torch.from_numpy(term_np))

        # Exclude unclosed rows from this update. Bootstrap their predecessors
        # at the deferred action's value and replay that action exactly once.
        carry.valid.zero_()
        carry.reward.zero_()
        col = torch.as_tensor(cols[pending >= 0], device=dev)
        row = torch.as_tensor(pending[pending >= 0], device=dev)
        for key in (*fields, "reward"):
            getattr(carry, key)[0, col] = getattr(b, key)[row, col]
        if mixed:
            open_cols = cols[pending >= 0]
            carry.scenarios[0, open_cols] = b.scenarios[pending[open_cols], open_cols]
        carry.valid[0, col] = True
        b.valid[row, col] = False
        first = torch.from_numpy(out.first[self.slots].astype(bool)).to(dev)
        boot = torch.zeros(self.n, device=dev)
        idx = np.nonzero(out.valid[self.slots])[0]
        if len(idx):
            rows = self.slots[idx]
            it = torch.from_numpy(idx).to(dev)
            h = torch.where(first[it, None], torch.zeros_like(self.h[it]), self.h[it])
            _, value, _ = self.net.step(
                torch.from_numpy(out.vision[rows]).to(dev), torch.from_numpy(out.state[rows]).to(dev), h
            )
            boot[it] = value
        boot[col] = b.value[row, col]
        self.gae(boot)
        return out

    def gae(self, boot: torch.Tensor) -> None:
        b, p = self.buf, self.cfg["ppo"]
        gamma, lam = p["gamma"], p["gae_lambda"]
        next_v = boot
        next_a = torch.zeros_like(boot)
        for k in reversed(range(b.valid.shape[0])):
            m = b.valid[k]
            live = 1.0 - b.term[k]
            delta = b.reward[k] + gamma * next_v * live - b.value[k]
            a = delta + gamma * lam * live * next_a
            b.adv[k] = torch.where(m, a, 0.0)
            next_v = torch.where(m, b.value[k], next_v)
            next_a = torch.where(m, a, next_a)
        b.ret.copy_(b.adv + b.value)

    def on_episodes(self, out, seen_rows) -> None:
        for e in self.env.take_episodes():
            self.episodes += 1
            if self.curriculum:
                info = curriculum.episode_info(e, self.spec["tick_rate"])
                self.curriculum.observe(info)
                if self.cfg["log"]["summary_every"]:
                    self.interval[e["scenario"]].append(info)
            period = self.spec["decision_every"]
            self.ticks -= (-e["elapsed_ticks"]) % period
            opponent = None
            if self.opponent_actors:
                opponent = self.league.finish(self.env, out, e, self.opponent_actors[0])
                self.frozen_h[2 * e["world"] + 1].zero_()
            for a in self.learner_actors:
                if e.get("scenario_kind", "match") != "match" and a != 0:
                    continue
                opp = [e["policies"][o] for o in range(self.n_actors) if o != a]
                s = e["actors"][a]
                slot = e["world"] * self.n_actors + a
                visible = int(self.visible[slot])
                if slot in seen_rows:
                    visible -= (-e["elapsed_ticks"]) % period
                self.visible[slot] = 0
                self.episode_log.append(
                    {
                        "scenario": e["scenario"],
                        "placement_miss": e["placement_miss"],
                        "success": e["success"] if a == 0 else e["winner"] == a,
                        "goals_reached": e["goals_reached"],
                        "time_to_goal": e["time_to_goal"],
                        "dummy_kills": e["dummy_kills"],
                        **{k: s[k] for k in ("distance_moved", "moving_share", "sprinting_share",
                                            "crouching_share", "sliding_share", "jumps",
                                            "mean_engagement_distance", "time_to_first_hit")},
                        "base_return": s["base_return"],
                        "shaping_return": s["shaping_return"],
                        "duration_s": e["elapsed_ticks"] / self.spec["tick_rate"],
                        "visible_s": s.get("visible_seconds", s.get("visible_ticks", visible) / self.spec["tick_rate"]),
                        "no_target_shots": s["no_target_shots"],
                        "cells_explored": s["cells_explored"],
                        "opponent": opponent or "+".join(f"{o['policy']}@{o['temperature']:g}" for o in opp),
                        "reward": s["reward"],
                        "kills": s["kills"],
                        "deaths": s["deaths"],
                        "damage_dealt": s["damage_dealt"],
                        "damage_taken": s["damage_taken"],
                        "accuracy": s["hits"] / s["shots"] if s["shots"] else 0.0,
                        "shots": s["shots"],
                    }
                )
        self.save_recordings()

    # -- update --------------------------------------------------------------

    def sequence(self, mb: torch.Tensor):
        """Re-run the network over minibatch slots `mb`: (logits, value) of their valid steps, and the mask."""
        b = self.buf
        valid = b.valid[:, mb]
        k, j = valid.nonzero(as_tuple=True)
        slot = mb[j]
        x_valid = self.net.features(decode_vision(b.vision[k, slot]), b.state[k, slot])
        t, m = valid.shape
        x = torch.zeros(t, m, x_valid.shape[-1], device=self.device, dtype=x_valid.dtype)
        x[k, j] = x_valid
        h = b.h0[mb]
        first = b.first[:, mb]
        hs = []
        for step in range(t):
            h = torch.where(first[step, :, None], torch.zeros_like(h), h)
            h = torch.where(valid[step, :, None], self.net.gru(x[step], h), h)
            hs.append(h)
        hv = torch.stack(hs)[k, j]
        logits, value = self.net.heads(hv)
        return logits, value, k, slot

    def warming_up(self) -> bool:
        """Warm up the value head after loading initial weights."""
        return self.init_ref is not None and self.iteration < self.cfg["ppo"]["critic_warmup_iters"]

    def finite_weights(self):
        return bool(torch.stack([torch.isfinite(q.detach()).all() for q in self.net.parameters()]).all())

    def skip(self, reason):
        it = self.iteration + 1
        self.bad = [i for i in self.bad if i > it - 20] + [it]
        self.recovery.emit("bad_update", reason=reason, count=len(self.bad))
        if len(self.bad) > self.cfg["ppo"]["max_bad_updates"]:
            raise Rollback(reason)

    def update(self) -> dict[str, float]:
        b, p = self.buf, self.cfg["ppo"]
        warm = self.warming_up()
        valid = b.valid
        adv_all = b.adv[valid]
        if not adv_all.numel():
            return dict.fromkeys(("policy_loss", "value_loss", "entropy", "approx_kl",
                                  "clip_frac", "explained_var", "epochs"), 0.)
        if self.cfg["env"].get("scenarios"):
            labels = b.scenarios[valid.cpu().numpy()].tolist()
            scales = curriculum.return_scales(self.return_stats, labels, b.ret[valid].tolist())
            adv_all = adv_all / adv_all.new_tensor(scales)
            b.adv[valid] = adv_all
        adv_mean, adv_std = adv_all.mean(), adv_all.std(unbiased=False).clamp_min(1e-8)
        stats: dict[str, list[float]] = defaultdict(list)
        perm_gen = torch.Generator(device="cpu").manual_seed(self.iteration)
        stop = False
        for epoch in range(p["epochs"]):
            perm = torch.randperm(self.n, generator=perm_gen).to(self.device)
            for mb in perm.chunk(p["minibatches"]):
                if not valid[:, mb].any():
                    continue
                logits, value, k, slot = self.sequence(mb)
                lp, ent = score(logits, b.move[k, slot], b.look[k, slot], b.buttons[k, slot], b.marker[k, slot], self.temperature)
                old_lp = b.logp[k, slot]
                adv = (b.adv[k, slot] - adv_mean) / adv_std
                log_ratio = lp - old_lp
                ratio = log_ratio.exp()
                pg = -torch.min(ratio * adv, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * adv).mean()
                ret, old_v = b.ret[k, slot], b.value[k, slot]
                v_loss = (value - ret) ** 2
                if p["value_clip"] > 0:
                    v_clipped = old_v + (value - old_v).clamp(-p["value_clip"], p["value_clip"])
                    v_loss = torch.max(v_loss, (v_clipped - ret) ** 2)
                v_loss = 0.5 * v_loss.mean()
                entropy = ent.mean()
                loss = pg + p["value_coef"] * v_loss - p["entropy_coef"] * entropy
                if warm:
                    loss = p["value_coef"] * v_loss
                elif self.beta:
                    kl = policy_kl(logits, b.anchor[k, slot], self.temperature).mean()
                    loss = loss + self.beta * kl

                self.opt.zero_grad(set_to_none=True)
                if self.recovery.fire("nan"):
                    loss = loss * float("nan")
                if not torch.isfinite(loss):
                    self.skip("loss")
                    continue
                loss.backward()
                if warm:
                    # Value head only: the policy and the shared trunk stay put.
                    for name, param in self.net.named_parameters():
                        if not name.startswith("v."):
                            param.grad = None
                grad_norm = nn.utils.clip_grad_norm_(
                    [q for q in self.net.parameters() if q.grad is not None], p["max_grad_norm"])
                if not torch.isfinite(grad_norm):
                    self.skip("grad_norm")
                    continue
                self.opt.step()
                if not self.finite_weights():
                    raise Rollback("weights")
                if self.beta and not warm:
                    stats["anchor_kl"].append(kl.item())
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    stats["policy_loss"].append(pg.item())
                    stats["value_loss"].append(v_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append(approx_kl.item())
                    stats["clip_frac"].append(((ratio - 1).abs() > p["clip"]).float().mean().item())
                    stats["grad_norm"].append(float(grad_norm))
                if not warm and p["target_kl"] and approx_kl.item() > p["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        out = {key: float(np.mean(v)) for key, v in stats.items()}
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"):
            out.setdefault(key, 0.)
        out["epochs"] = epoch + 1
        out["critic_warmup"] = float(warm)
        with torch.no_grad():
            y, v = b.ret[valid], b.value[valid]
            var = y.var(unbiased=False)
            out["explained_var"] = float(1 - (y - v).var(unbiased=False) / var) if var > 0 else 0.0
        return out

    # -- checkpoints ---------------------------------------------------------

    def model_id(self) -> str:
        return runs.model_id(self.run_id, self.iteration, self.stage)

    def training_info(self) -> dict[str, Any]:
        return {
            "env_steps": self.env_steps,
            "init": self.init_ref,
            "anchor": self.anchor_ref,
            "anchor_schedule": self.cfg["anchor"],
            "shaping": self.cfg["shaping"],
            "league": self.cfg["league"],
            "calibration": self.league.state["calibration"],
            "parent": self.parent,
            "learner_elo": self.league.elo["learner"],
            "algorithm": "recurrent PPO",
            "run_id": self.run_id,
            "iteration": self.iteration,
            "decisions": self.decisions,
            "episodes": self.episodes,
            "reward": self.spec["config"]["reward"],
            "opponents": self.cfg["opponents"],
            "temperature": self.temperature,
        }

    def checkpoint(self, baseline=False, milestone=None) -> None:
        folder = self.run_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        state = {
            "curriculum": self.curriculum.state if self.curriculum else None,
            "model_stage": self.stage,
            "return_stats": self.return_stats,
            "metrics_size": (self.run_dir / "metrics.jsonl").stat().st_size,
            "cooldown": self.cooldown,
            "bad": self.bad,
            "env_steps": self.env_steps,
            "init": self.init_ref,
            "anchor": self.anchor_ref,
            "parent": self.parent,
            "league": self.league.state,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "model": self.net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "iteration": self.iteration,
            "decisions": self.decisions,
            "episodes": self.episodes,
            "model_id": self.model_id(),
            "spec": self.spec,
            "training": self.training_info(),
            "config": self.cfg,
        }
        path = folder / f"it{self.iteration:06d}.pt"
        with robust.atomic(path) as stream:
            torch.save(state, stream)
        if milestone:
            self.milestone(milestone, path)
        robust.copy(path, folder / "latest.pt")
        self.last_save = time.monotonic()
        self.saved_iteration = self.iteration
        self.progress.data["last_checkpoint"] = path.relative_to(self.run_dir).as_posix()
        self.cleanup(folder)
        print(f"  checkpoint: {path.relative_to(self.run_dir)}")
        if not baseline:
            if self.cfg["run"]["export"]:
                self.export_model()
            if self.cfg["record"]["at_checkpoint"]:
                self.request_recording("checkpoint")

    @guarded("cleanup")
    def cleanup(self, folder):
        self.league.committed()
        pinned = {row["fork_point"] for row in runs.registry().values() if row["parent"] == self.run_id}
        r = self.cfg["run"]
        robust.prune(folder, r["keep_checkpoints"], r["keep_every"], pinned)

    @guarded("export")
    def export_model(self):
        if self.recovery.fire("export"):
            raise RuntimeError("injected export failure")
        net = Policy()
        net.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
        path = export(net, self.run_dir / "export" / self.model_id(), self.spec,
                      self.model_id(), self.training_info())
        print(robust.short(f"  export: {path.relative_to(self.run_dir)}"))

    @guarded("snapshot")
    def snapshot(self):
        self.league.snapshot(self.iteration, self.net, self.stage)

    @guarded("elo")
    def save_elo(self):
        self.league.folder.mkdir(parents=True, exist_ok=True)
        robust.write_text(self.league.folder / "elo.json", json.dumps(self.league.elo, indent=2))

    def restore_rng(self, state):
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def rollback(self, reason):
        state = torch.load(self.run_dir / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
        self.net.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.opt.zero_grad(set_to_none=True)
        self.restore_rng(state)
        self.return_stats = state.get("return_stats", {})
        self.bad.clear()
        self.cooldown = self.cfg["ppo"]["rollback_cooldown"]
        now = time.time()
        self.rollbacks = robust.recent(self.rollbacks, now) + [now]
        self.recovery.emit("rollback", reason=reason, checkpoint=state["iteration"],
                           cooldown=self.cooldown, count=len(self.rollbacks))
        if len(self.rollbacks) >= 3:
            raise SystemExit(3)

    def reset_env(self, failure=None):
        while True:
            if failure is not None:
                now = time.monotonic()
                self.env_errors = robust.recent(self.env_errors, now) + [now]
                self.recovery.emit("env_failure", error=str(failure), count=len(self.env_errors))
                if len(self.env_errors) > self.cfg["run"]["env_retries"]:
                    raise SystemExit(4)
                self.env_seed = (self.env_seed + 1) % 2**53
                self.league.active.clear()
                self.league.queued.clear()
                self.pending_records.clear()
                self.visible.fill(0)
                for tensor in (self.h, self.anchor_h, self.frozen_h, self.carry.valid, self.carry.reward,
                               self.carry.h0):
                    tensor.zero_()
            try:
                if failure is not None:
                    self.env = self.make_env()
                out = self.env.reset()
                break
            except Exception as exc:
                failure = str(exc)
        if self.opponent_actors:
            self.league.start(self.env, out, self.opponent_actors[0])
        return out

    # -- curriculum ----------------------------------------------------------

    def milestone(self, name, source=None):
        folder = self.run_dir / "milestones"
        folder.mkdir(exist_ok=True)
        robust.copy(source or self.run_dir / "checkpoints/latest.pt", folder / f"{name}.pt")

    def scenario_summary(self):
        c = self.curriculum
        rows = {}
        for name in c.statuses:
            stage = c.stages[name]
            gate = stage.get("gate")
            for scenario in stage["scenarios"]:
                episodes = self.interval[scenario]
                if scenario not in rows:
                    row = rows[scenario] = curriculum.summary(scenario, episodes, [])
                    if episodes:
                        reward = row["reward"]
                        if scenario in self.previous_rewards:
                            row["change"] = reward - self.previous_rewards[scenario]
                        self.previous_rewards[scenario] = reward
                if gate and scenario in gate["scenarios"]:
                    rows[scenario]["gates"].extend(curriculum.evaluate(gate, episodes)[1])
        self.interval.clear()
        return list(rows.values())

    def step_curriculum(self):
        c = self.curriculum
        before = c.weights()
        event = c.tick(c.poll(self.run_dir))
        review_due = (self.progress.elapsed >= c.state["next_review"]
                      or ("review", self.iteration) in self.recovery.pending)
        if review_due and not self.stop:
            self.review()
            c.state["next_review"] = self.progress.elapsed + 60 * c.opts["review_minutes"]
        if before != c.weights() or (c.opts["name"] == "chase" and self.iteration % 5 == 0):
            self.env.set_scenario_weights(c.weights())
        self.progress.data.update(c.progress())
        return event, review_due

    @guarded("review")
    def review(self):
        c = self.curriculum
        self.banner("review")
        if self.recovery.fire("review"):
            raise RuntimeError("injected review failure")
        rows = []
        training = self.net.training
        try:
            self.net.eval()
            devices = [self.device] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                if c.opts["name"] == "chase":
                    # Continue measuring on separate validation seeds even after removing aim.
                    episodes = self.review_stage("pursuit", {"scenarios": ["strafe"]}, c.opts["review_episodes"])
                    if not self.stop:
                        accuracy = c.adjust_aim(episodes)
                        rows.append(dict(curriculum.summary("pursuit", episodes, []), passed=.30 <= accuracy <= .45,
                                         strafe_accuracy=accuracy))
                for name in c.statuses:
                    gate = c.stages[name].get("gate")
                    if not gate:
                        continue
                    count = c.opts["review_episodes"]
                    episodes = self.review_stage(name, gate, count)
                    if self.stop:
                        return
                    passed, metrics = curriculum.evaluate(gate, episodes, count)
                    rows.append(dict(curriculum.summary(name, episodes, metrics), passed=passed))
        except Exception:
            self.review_envs.clear()
            raise
        finally:
            self.net.train(training)
        print(console.table(rows), flush=True)
        self.recovery.emit("review", rows=rows)
        c.reviewed(rows, self.iteration)

    def review_stage(self, name, gate, count):
        c = self.curriculum
        if name not in self.review_envs:
            mix = c.stages[name]["scenarios"]
            scenarios = [dict(c.specs[s], id=s, weight=mix[s]) for s in gate["scenarios"]]
            actors = [dict(a, temperature=1.) if a["policy"] == "external" else a
                      for a in self.cfg["env"]["actors"]]
            cfg = dict(self.cfg["env"], worlds=min(32, count), threads=4, actors=actors,
                       seed=731001 + c.ids.index(name), scenarios=scenarios)
            env = ArenaEnv(cfg)
            out = env.reset()
            skip = set()
        else:
            env, out, skip = self.review_envs[name]
        # A fast world can have started another episode under the previous policy.
        # Drop that partial episode and take a fixed quota per world to avoid length bias.
        quota = [count // env.worlds + int(i < count % env.worlds) for i in range(env.worlds)]
        episodes = []
        h = torch.zeros(env.slots, HIDDEN_SIZE, device=self.device)
        logits = np.zeros((env.slots, LOGITS_SIZE), np.float32)
        while len(episodes) < count and not self.stop:
            rows = np.flatnonzero(out.valid)
            if len(rows):
                idx = torch.as_tensor(rows, device=self.device)
                h[torch.as_tensor(np.flatnonzero(out.first), device=self.device)] = 0
                pred, _, hidden = self.net.step(torch.from_numpy(out.vision[rows]).to(self.device),
                                                torch.from_numpy(out.state[rows]).to(self.device), h[idx])
                h[idx] = hidden
                logits[rows] = pred.float().cpu().numpy()
            out = env.step(logits)
            finished = set()
            for e in env.take_episodes():
                w = e["world"]
                finished.add(w)
                if w in skip:
                    skip.remove(w)
                elif quota[w]:
                    episodes.append(curriculum.episode_info(e, self.spec["tick_rate"]))
                    quota[w] -= 1
        if not self.stop:
            self.review_envs[name] = env, out, set(range(env.worlds)) - finished
        return episodes

    # -- main loop -----------------------------------------------------------

    def run(self) -> None:
        self.progress = status.Progress(self.run_dir, self.run_id, self.cfg["run"], self.iteration, self.resume)
        self.console = console.Console(self.cfg["log"])
        try:
            self.train()
        except BaseException:
            self.progress.update(self.iteration, "failed")
            raise
        self.progress.update(self.iteration, "finished")

    def banner(self, reason, stage=None):
        console.banner(reason, self.run_id, self.iteration, self.progress.elapsed,
                       self.progress.data["decisions_per_s"], stage or (self.curriculum.focus if self.curriculum else None))

    def train(self) -> None:
        r, p = self.cfg["run"], self.cfg["ppo"]
        self.commit = trainer_commit()
        info = {
            "id": self.run_id,
            "parent": self.parent,
            "config_diff": self.diff,
            "config": self.cfg,
            "spec": self.spec,
            "env_seed": self.env_seed,
            "training": self.training_info(),
            "start_iteration": self.iteration,
            "trainer_commit": self.commit,
            "torch": torch.__version__,
        }
        name = "run.json" if not (self.run_dir / "run.json").exists() else f"run-resume-it{self.iteration:06d}.json"
        robust.write_text(self.run_dir / name, json.dumps(info, indent=2) + "\n")
        if self.curriculum:
            self.progress.data.update(self.curriculum.progress())
            self.progress.update(self.iteration)
        self.banner("resume" if self.resume else "start")
        print(
            f"{self.spec['sim_version']}, {self.env.worlds} worlds, {self.n} learner slots, "
            f"{self.spec['threads']} env threads, device {self.device}, T={self.temperature:g}"
        )
        for sig in {signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGINT)}:
            signal.signal(sig, lambda *_: setattr(self, "stop", True))
        if os.getenv("FPS_SUPERVISED"):
            print("FPS_READY", flush=True)
        if not self.finite_weights():
            self.recovery.emit("invalid_initial_weights")
            raise SystemExit(3)
        total = r["iterations"]
        self.last_save = time.monotonic()
        self.saved_iteration = self.iteration
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
            if self.resume:
                if self.metrics_size is None:
                    # Phase 1 checkpoints predate the metrics offset.
                    self.metrics_size = 0
                    with (self.run_dir / "metrics.jsonl").open("rb") as old:
                        for line in old:
                            if not line.endswith(b"\n") or json.loads(line)["iteration"] > self.iteration:
                                break
                            self.metrics_size += len(line)
                if metrics.tell() > self.metrics_size:
                    metrics.truncate(self.metrics_size)
                    metrics.seek(0, 2)
            else:
                self.checkpoint(baseline=True)
                self.progress.update(self.iteration)
            out = self.reset_env()
            while not self.stop and (total == 0 or self.iteration < total) and not self.progress.expired():
                self.recovery.iteration = self.iteration + 1
                if self.recovery.fire("crash"):
                    raise RuntimeError("injected crash")
                if self.curriculum:
                    self.stage = self.curriculum.focus
                lr = p["lr"]
                if p["anneal_lr"] and total:
                    lr *= 1 - self.iteration / total
                if self.cooldown:
                    lr *= .5
                for group in self.opt.param_groups:
                    group["lr"] = lr
                if self.cfg["record"]["every"] and self.iteration % self.cfg["record"]["every"] == 0:
                    self.request_recording("every")
                t0 = time.perf_counter()
                d0 = self.decisions
                self.net.eval()
                try:
                    out = self.collect(out)
                except EnvFailure as exc:
                    out = self.reset_env(exc)
                    continue
                t1 = time.perf_counter()
                self.net.train()
                try:
                    stats = self.update()
                    self.cooldown = max(0, self.cooldown - 1)
                except Rollback as exc:
                    self.rollback(str(exc))
                    stats = dict.fromkeys(("policy_loss", "value_loss", "entropy", "approx_kl",
                                           "clip_frac", "explained_var", "epochs"), 0.)
                    stats["rollback"] = True
                stats["lr"] = lr
                t2 = time.perf_counter()
                self.iteration += 1
                if self.cfg["league"]["enabled"] and self.iteration % self.cfg["league"]["snapshot_every"] == 0:
                    self.snapshot()
                self.league.select()
                self.log(metrics, stats, self.decisions - d0, t1 - t0, t2 - t1)
                due = (r["checkpoint_every"] and self.iteration % r["checkpoint_every"] == 0
                       or r["checkpoint_minutes"] and time.monotonic() - self.last_save >= 60 * r["checkpoint_minutes"])
                event, reviewed = self.step_curriculum() if self.curriculum else (None, False)
                hour = int(self.progress.elapsed // 3600)
                hourly = (r.get("hourly_milestones") and hour > 0 and
                          not (self.run_dir / "milestones" / f"hour-{hour}.pt").exists())
                regular = due or self.stop or self.iteration == total or hourly
                if regular or event or reviewed:
                    self.checkpoint(baseline=not regular,
                                    milestone=self.stage if event == "stage_passed" else None)
                    if hourly:
                        self.milestone(f"hour-{hour}")
                    if event:
                        details = dict(stage=self.stage, focus=self.curriculum.focus)
                        if event.startswith("control_"):
                            details["control"] = self.curriculum.state["last_control"]
                        else:
                            gate = self.curriculum.stages[self.stage]["gate"]
                            window = self.curriculum.state["windows"][self.stage]
                            details.update(count=len(window), gates=curriculum.evaluate(gate, window)[1])
                        self.recovery.emit(event, **details)
                        self.banner(event)
                if ("export", self.iteration) in self.recovery.pending:
                    self.export_model()
                self.progress.update(self.iteration)
            if self.saved_iteration != self.iteration:
                self.checkpoint()
            if self.curriculum:
                self.milestone("final")
            # Checkpoint/export itself can cross the hour boundary.
            hour = int(self.progress.elapsed // 3600)
            if r.get("hourly_milestones") and hour and not (self.run_dir / "milestones" / f"hour-{hour}.pt").exists():
                self.milestone(f"hour-{hour}")
            self.save_recordings()
            print("stopped" if self.stop else "done")

    def log(self, f, stats: dict[str, float], decisions: int, t_roll: float, t_upd: float) -> None:
        eps, self.episode_log = self.episode_log, []
        speed = self.ticks / self.spec["tick_rate"] / (t_roll + t_upd)
        if self.cfg["league"]["enabled"]:
            self.save_elo()
        row: dict[str, Any] = {
            "env_steps": self.env_steps,
            "sim_seconds_per_s": speed,
            "sim_seconds_per_s_per_world": speed / self.env.worlds,
            "shaping": self.weights,
            "anchor_beta": self.beta,
            "learner_elo": self.league.elo["learner"],
            "iteration": self.iteration,
            "decisions": self.decisions,
            "episodes": self.episodes,
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "rollout_s": t_roll,
            "update_s": t_upd,
            "decisions_per_s": decisions / (t_roll + t_upd),
            **stats,
        }
        if self.curriculum:
            row.update(stage=self.stage, blend=self.curriculum.blend)
            if self.curriculum.opts["name"] == "chase":
                row.update(aim_share=self.curriculum.state.get("aim_share", 0.),
                           strafe_accuracy=self.curriculum.state.get("aim_accuracy"))
        by_opp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            by_opp[e["opponent"]].append(e)
        if eps:
            def averages(items):
                result = {"count": len(items)}
                for key in items[0]:
                    values = [e[key] for e in items if isinstance(e[key], (int, float))]
                    if values:
                        result[key] = float(np.mean(values))
                return result

            row["episode"] = averages(eps)
            groups = defaultdict(list)
            for e in eps:
                groups[e["scenario"]].append(e)
            row["by_scenario"] = {name: averages(items) for name, items in groups.items()}
            if self.curriculum:
                classic = by_opp.get("scripted:classic", [])
                if classic:
                    kills = sum(e["kills"] for e in classic)
                    deaths = sum(e["deaths"] for e in classic)
                    row["classic"] = dict(kills=kills, deaths=deaths, kd=kills / deaths if deaths else None)
            row["by_opponent"] = {
                o: {"count": len(v), "kills": float(np.mean([e["kills"] for e in v])), "deaths": float(np.mean([e["deaths"] for e in v]))}
                for o, v in by_opp.items()
            }
        f.write(json.dumps(row) + "\n")
        f.flush()
        self.progress.data["decisions_per_s"] = row["decisions_per_s"]
        self.console.log(row, self.scenario_summary if self.curriculum else None)


def main() -> None:
    from .cli import main as launch

    # Gate tables print ✓/✗; a piped Windows console would otherwise use cp1252 and raise.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf8", errors="replace")
    launch(Trainer)


if __name__ == "__main__":
    main()
