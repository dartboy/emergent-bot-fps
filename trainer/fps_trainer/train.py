"""Headless recurrent PPO against a weighted pool and frozen snapshots.

    uv run python -m fps_trainer.train configs/fragger.toml [--name NAME] [--iterations N]
    uv run python -m fps_trainer.train --resume runs/<run>

A run folder `runs/<name>-<time>/` holds:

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

import argparse
import datetime as dt
import json
import hashlib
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

from . import config as config_mod
from .league import League, learner_slots, schedule, settle
from .model import MOVE_MEAN, MOVE_SPREAD, LOOK_X, LOOK_Y, BUTTONS, LOG_SPREAD_MIN, LOG_SPREAD_MAX
from .export import export, trainer_commit
from .model import HIDDEN_SIZE, LOGITS_SIZE, STATE_SIZE, VISION_SHAPE, Policy, decode_vision, encode_vision, score

RUNS = Path(__file__).resolve().parents[1] / "runs"


def policy_kl(logits, target, temperature):
    """KL(learner || anchor) of the independent pre-clamp action heads."""
    d = torch.distributions

    def distributions(x):
        std = x[:, MOVE_SPREAD].clamp(LOG_SPREAD_MIN, LOG_SPREAD_MAX).exp() * temperature
        return (
            d.Normal(x[:, MOVE_MEAN].tanh(), std),
            d.Categorical(logits=x[:, LOOK_X] / temperature),
            d.Categorical(logits=x[:, LOOK_Y] / temperature),
            d.Bernoulli(logits=x[:, BUTTONS] / temperature),
        )

    return sum(d.kl_divergence(a, b).reshape(len(logits), -1).sum(-1)
               for a, b in zip(distributions(logits), distributions(target)))


def check_contract(saved, spec):
    for key in ("policy_contract", "observation_format", "state_layout", "action_layout",
                "hidden_size", "state_size", "vision_shape", "logits_size", "decision_every",
                "look_bins", "log_spread", "tick_rate"):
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
        self.buttons = z(t, n, 6)
        self.logp = z(t, n)
        self.value = z(t, n)
        self.reward = z(t, n)
        self.term = z(t, n)
        self.h0 = z(n, HIDDEN_SIZE)
        self.anchor = z(t, n, LOGITS_SIZE)
        self.adv = z(t, n)
        self.ret = z(t, n)


class Trainer:
    def __init__(self, cfg: dict[str, Any], run_dir: Path, resume=None, *, init=None, anchor=None, promote=None):
        self.cfg = cfg
        self.run_dir = run_dir
        r, p = cfg["run"], cfg["ppo"]
        torch.set_num_threads(r["torch_threads"])
        if r["device"].startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit("CUDA is not available: install the CUDA PyTorch build (uv sync) or set run.device = 'cpu'")
        self.device = torch.device(r["device"])
        torch.manual_seed(r["seed"])
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Off: the batch (valid rows) changes size every step, and re-tuning per size costs more than it saves.
        torch.backends.cudnn.benchmark = False

        # A resumed run must not replay the episodes it already played: its
        # environment seed also depends on the iteration it resumes from.
        start = resume["iteration"] if resume else 0
        self.env_seed = r["seed"] if start == 0 else (r["seed"] * 1_000_003 + start) % 2**53
        env_cfg = dict(cfg["env"], seed=self.env_seed)
        self.env = ArenaEnv(env_cfg)
        self.spec = self.env.spec
        actors = self.spec["config"]["actors"]
        self.n_actors = len(actors)
        self.learner_actors = [i for i, a in enumerate(actors) if a["policy"] == "external"]
        self.opponent_actors = [i for i, a in enumerate(actors) if a["policy"] != "external"]
        self.temperature = float(actors[self.learner_actors[0]]["temperature"])
        if any(float(actors[i]["temperature"]) != self.temperature for i in self.learner_actors):
            raise SystemExit("every learning actor must use the same temperature")
        self.slots = learner_slots(actors, self.env.worlds)
        self.n = len(self.slots)

        self.net = Policy().to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], eps=1e-5)
        self.iteration = 0
        self.decisions = 0
        self.episodes = 0
        self.parent = str(Path(promote).resolve()) if promote else None
        self.env_steps = 0
        self.init_ref = load_weights(self.net, init, self.spec) if init else None
        self.anchor_ref = {"path": anchor} if anchor else None
        self.anchor = None
        if resume is not None:
            check_contract(resume["spec"], self.spec)
            self.parent = self.parent or resume.get("parent")
            self.env_steps = resume["env_steps"]
            self.init_ref = resume["init"]
            self.anchor_ref = resume["anchor"]
            self.net.load_state_dict(resume["model"])
            self.opt.load_state_dict(resume["optimizer"])
            self.iteration = resume["iteration"]
            self.decisions = resume["decisions"]
            self.episodes = resume["episodes"]

        self.rng = np.random.default_rng(r["seed"] + 7919 * self.iteration)
        if self.anchor_ref:
            self.anchor = Policy().to(self.device).eval().requires_grad_(False)
            self.anchor_ref = load_weights(self.anchor, self.anchor_ref["path"], self.spec,
                                           self.anchor_ref.get("sha256"))
        if resume:
            self.rng.bit_generator.state = resume["rng"]
            torch.set_rng_state(resume["torch_rng"])
            if self.device.type == "cuda" and resume.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(resume["cuda_rng"], self.device)
        self.league = League(cfg, run_dir / "league", self.rng, resume["league"] if resume else None,
                             promote=bool(promote))
        self.visible = np.zeros(self.env.slots, np.int64)
        if promote:
            self.league.snapshot(self.iteration, self.net)
        for name in self.league.snapshots:
            if not self.league.path(name).is_file():
                raise FileNotFoundError(f"missing league snapshot {name}")
        # Row zero is reserved for a previous rollout's unsettled decision.
        self.buf = Rollout(p["rollout_steps"] + 1, self.n, self.device)
        self.carry = Rollout(1, self.n, self.device)
        self.anchor_h = torch.zeros(self.n, HIDDEN_SIZE, device=self.device)
        self.frozen_h = torch.zeros(self.env.slots, HIDDEN_SIZE, device=self.device)
        self.h = torch.zeros(self.n, HIDDEN_SIZE, device=self.device)
        self.logits_np = np.zeros((self.env.slots, LOGITS_SIZE), np.float32)
        self.pending_records: dict[int, int] = {}  # world -> iteration that asked for it
        self.next_record_world = 0
        self.episode_log: list[dict[str, Any]] = []
        self.stop = False

    # -- opponents and recordings ------------------------------------------

    def request_recording(self, reason: str) -> None:
        """Record some world's next episode (it plays out over the next iterations)."""
        for _ in range(self.env.worlds):
            w = self.next_record_world
            self.next_record_world = (w + 1) % self.env.worlds
            if w not in self.pending_records:
                self.pending_records[w] = self.iteration
                self.env.record_next(
                    w,
                    {
                        "run": self.run_dir.name,
                        "requested_at_iteration": self.iteration,
                        "reason": reason,
                        "decisions": self.decisions,
                        "learner_actors": self.learner_actors,
                        "trainer_commit": self.commit,
                    },
                )
                return

    def save_recordings(self) -> None:
        folder = self.run_dir / "episodes"
        for world, episode, text in self.env.take_recordings():
            it = self.pending_records.pop(world, self.iteration)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"it{it:06d}_w{world:03d}_e{episode:05d}.json"
            path.write_text(text, encoding="utf-8")
            print(f"  episode saved: {path.relative_to(self.run_dir)}")

    # -- rollout -------------------------------------------------------------

    @torch.no_grad()
    def collect(self, out) -> Any:
        b, dev, t_steps = self.buf, self.device, self.cfg["ppo"]["rollout_steps"]
        self.weights, self.beta = schedule(self.env, self.cfg, self.env_steps, self.anchor is not None)
        cadence = self.spec["decision_every"]
        self.ticks = t_steps * self.env.worlds * cadence
        carry = self.carry
        fields = ("vision", "state", "first", "move", "look", "buttons", "logp", "value", "anchor")
        for key in fields:
            getattr(b, key)[0].copy_(getattr(carry, key)[0])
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
            if not self.warming_up():
                self.env_steps += self.env.worlds
            out = self.env.step(self.logits_np)
            if not (out.acted[rows] == 1).all():
                raise RuntimeError("the environment refused some logits")
            if len(idx):
                move = torch.from_numpy(out.act_move[rows]).to(dev)
                look = torch.from_numpy(out.act_look[rows].astype(np.int64)).to(dev)
                buttons = torch.from_numpy(out.act_buttons[rows].astype(np.float32)).to(dev)
                b.move[k, it], b.look[k, it], b.buttons[k, it] = move, look, buttons
                lp, _ = score(logits, move, look, buttons, self.temperature)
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
            period = self.spec["decision_every"]
            self.ticks -= (-e["elapsed_ticks"]) % period
            opponent = None
            if self.opponent_actors:
                opponent = self.league.finish(self.env, out, e, self.opponent_actors[0])
                self.frozen_h[2 * e["world"] + 1].zero_()
            for a in self.learner_actors:
                opp = [e["policies"][o] for o in range(self.n_actors) if o != a]
                s = e["actors"][a]
                slot = e["world"] * self.n_actors + a
                visible = int(self.visible[slot])
                if slot in seen_rows:
                    visible -= (-e["elapsed_ticks"]) % period
                self.visible[slot] = 0
                self.episode_log.append(
                    {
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
        """Critic warm-up: an --init run's first `ppo.critic_warmup_iters` iterations."""
        return self.init_ref is not None and self.iteration < self.cfg["ppo"]["critic_warmup_iters"]

    def update(self) -> dict[str, float]:
        b, p = self.buf, self.cfg["ppo"]
        warm = self.warming_up()
        valid = b.valid
        adv_all = b.adv[valid]
        if not adv_all.numel():
            return dict.fromkeys(("policy_loss", "value_loss", "entropy", "approx_kl",
                                  "clip_frac", "explained_var", "epochs"), 0.)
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
                lp, ent = score(logits, b.move[k, slot], b.look[k, slot], b.buttons[k, slot], self.temperature)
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
                    stats["anchor_kl"].append(kl.item())
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if warm:
                    # Value head only: the policy and the shared trunk stay put.
                    for name, param in self.net.named_parameters():
                        if not name.startswith("v."):
                            param.grad = None
                grad_norm = nn.utils.clip_grad_norm_(
                    [q for q in self.net.parameters() if q.grad is not None], p["max_grad_norm"])
                self.opt.step()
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
        out["epochs"] = epoch + 1
        out["critic_warmup"] = float(warm)
        with torch.no_grad():
            y, v = b.ret[valid], b.value[valid]
            var = y.var(unbiased=False)
            out["explained_var"] = float(1 - (y - v).var(unbiased=False) / var) if var > 0 else 0.0
        return out

    # -- checkpoints ---------------------------------------------------------

    def model_id(self) -> str:
        return f"{self.run_dir.name}-it{self.iteration:06d}"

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
            "run_id": self.run_dir.name,
            "iteration": self.iteration,
            "decisions": self.decisions,
            "episodes": self.episodes,
            "reward": self.spec["config"]["reward"],
            "opponents": self.cfg["opponents"],
            "temperature": self.temperature,
        }

    def checkpoint(self) -> None:
        folder = self.run_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        state = {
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
        torch.save(state, path)
        tmp = folder / "latest.tmp"
        torch.save(state, tmp)
        tmp.replace(folder / "latest.pt")
        self.league.committed()
        msg = f"  checkpoint: {path.relative_to(self.run_dir)}"
        if self.cfg["run"]["export"]:
            # The .pt above is the run's progress; a failed export must not end
            # the run (re-export later with `python -m fps_trainer.export`).
            try:
                net = Policy()
                net.load_state_dict({k: v.cpu() for k, v in self.net.state_dict().items()})
                onnx = export(net, self.run_dir / "export" / self.model_id(), self.spec, self.model_id(), self.training_info())
                msg += f", {onnx.relative_to(self.run_dir)}"
            except Exception as e:
                msg += f"\n  WARNING: ONNX export failed, training continues: {e}"
        print(msg)
        if self.cfg["record"]["at_checkpoint"]:
            self.request_recording("checkpoint")

    # -- main loop -----------------------------------------------------------

    def run(self) -> None:
        r, p = self.cfg["run"], self.cfg["ppo"]
        self.commit = trainer_commit()
        info = {
            "config": self.cfg,
            "spec": self.spec,
            "env_seed": self.env_seed,
            "training": self.training_info(),
            "start_iteration": self.iteration,
            "trainer_commit": self.commit,
            "torch": torch.__version__,
        }
        name = "run.json" if not (self.run_dir / "run.json").exists() else f"run-resume-it{self.iteration:06d}.json"
        (self.run_dir / name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(
            f"run {self.run_dir}\n{self.spec['sim_version']}, {self.env.worlds} worlds, {self.n} learner slots, "
            f"{self.spec['threads']} env threads, device {self.device}, T={self.temperature:g}"
        )
        out = self.env.reset()
        if self.opponent_actors:
            self.league.start(self.env, out, self.opponent_actors[0])
        metrics = (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        total = r["iterations"]
        try:
            while not self.stop and (total == 0 or self.iteration < total):
                if p["anneal_lr"] and total:
                    for g in self.opt.param_groups:
                        g["lr"] = p["lr"] * (1 - self.iteration / total)
                if self.cfg["record"]["every"] and self.iteration % self.cfg["record"]["every"] == 0:
                    self.request_recording("every")
                t0 = time.perf_counter()
                d0 = self.decisions
                self.net.eval()
                out = self.collect(out)
                t1 = time.perf_counter()
                self.net.train()
                stats = self.update()
                t2 = time.perf_counter()
                self.iteration += 1
                if self.cfg["league"]["enabled"] and self.iteration % self.cfg["league"]["snapshot_every"] == 0:
                    self.league.snapshot(self.iteration, self.net)
                self.league.select()
                self.log(metrics, stats, self.decisions - d0, t1 - t0, t2 - t1)
                if self.iteration % r["checkpoint_every"] == 0:
                    self.checkpoint()
        finally:
            if self.iteration % r["checkpoint_every"] != 0:
                self.checkpoint()
            metrics.close()
            self.save_recordings()
            print("stopped" if self.stop else "done")

    def log(self, f, stats: dict[str, float], decisions: int, t_roll: float, t_upd: float) -> None:
        eps, self.episode_log = self.episode_log, []
        speed = self.ticks / self.spec["tick_rate"] / (t_roll + t_upd)
        if self.cfg["league"]["enabled"]:
            self.league.folder.mkdir(parents=True, exist_ok=True)
            (self.league.folder / "elo.json").write_text(json.dumps(self.league.elo, indent=2), encoding="utf8")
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
        by_opp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            by_opp[e["opponent"]].append(e)
        if eps:
            row["episode"] = {k: float(np.mean([e[k] for e in eps])) for k in eps[0] if k != "opponent"}
            row["episode"]["count"] = len(eps)
            row["by_opponent"] = {
                o: {"count": len(v), "kills": float(np.mean([e["kills"] for e in v])), "deaths": float(np.mean([e["deaths"] for e in v]))}
                for o, v in by_opp.items()
            }
        f.write(json.dumps(row) + "\n")
        f.flush()
        line = (
            f"it {self.iteration:5d}  dec {self.decisions / 1e6:7.2f}M  {row['decisions_per_s']:5.0f}/s "
            f"(roll {t_roll:4.1f}s upd {t_upd:4.1f}s)  pi {stats['policy_loss']:+.3f} v {stats['value_loss']:.3f} "
            f"ent {stats['entropy']:6.2f} kl {stats['approx_kl']:.4f} clip {stats['clip_frac']:.2f} ev {stats['explained_var']:+.2f}"
        )
        if stats.get("critic_warmup"):
            line += "  [critic warm-up]"
        if eps:
            e = row["episode"]
            line += f" | {len(eps)} eps: R {e['reward']:+.2f} K {e['kills']:.2f} D {e['deaths']:.2f} acc {e['accuracy']:.2f}"
        print(line, flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="run config (TOML)")
    ap.add_argument("--name", help="run name (default: run.name from the config)")
    ap.add_argument("--iterations", type=int, help="override run.iterations")
    ap.add_argument("--worlds", type=int, help="override env.worlds")
    ap.add_argument("--resume", help="a run folder: continue from its checkpoints/latest.pt")
    ap.add_argument("--init", metavar="CKPT")
    ap.add_argument("--anchor", metavar="CKPT")
    ap.add_argument("--promote", metavar="POOL_RUN")
    args = ap.parse_args()
    if args.resume and any((args.promote, args.config, args.name, args.init, args.anchor,
                            args.iterations is not None, args.worlds is not None)):
        ap.error("--resume uses the exact saved configuration")
    if args.promote and (args.init or args.anchor):
        ap.error("--promote inherits weights and anchor")

    overrides: dict[str, Any] = {}
    if args.iterations is not None:
        overrides["run.iterations"] = args.iterations
    if args.worlds is not None:
        overrides["env.worlds"] = args.worlds

    resume = None
    if args.resume or args.promote:
        run_dir = Path(args.resume or args.promote)
        resume = torch.load(run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
        if "env_steps" not in resume:
            ap.error("pre-v3 checkpoint lacks schedule counters, use --init for compatible weights")
    if args.resume:
        cfg = resume["config"]
        config_mod.validate(cfg)
    else:
        if not args.config:
            ap.error("give a config file or --resume")
        cfg = config_mod.load(args.config, overrides)
        if args.name:
            cfg["run"]["name"] = args.name
        if args.promote:
            parent = resume["config"]
            if parent["league"]["enabled"] or not cfg["league"]["enabled"]:
                ap.error("--promote requires a pool parent and league destination")
            for section in ("anchor", "shaping"):
                if cfg[section] != parent[section]:
                    ap.error(f"keep the parent's {section} schedule for continuous promotion")
            if cfg["run"]["iterations"] and cfg["run"]["iterations"] <= resume["iteration"]:
                ap.error("iterations must exceed the parent's global iteration")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = RUNS / f"{cfg['run']['name']}-{stamp}"
        run_dir.mkdir(parents=True)
    Trainer(cfg, run_dir, resume, init=args.init, anchor=args.anchor, promote=args.promote).run()


if __name__ == "__main__":
    main()
