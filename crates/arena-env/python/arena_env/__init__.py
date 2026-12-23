"""Batched, headless 1v1 arenas for training bots.

The heavy lifting is Rust (crates/arena-env); this wrapper allocates the
numpy buffers once and hands them to Rust, which writes into them with the
GIL released. The arrays returned by `reset` and `step` are those same
buffers: they are overwritten by the next call, so copy what you keep.

Contract: rebuild.md, "Training environment".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from ._native import SIM_VERSION, NativeEnv

__all__ = ["ArenaEnv", "Step", "SIM_VERSION"]


@dataclass
class Step:
    """One decision period's outputs, slot-major (slot = world * actors + actor)."""

    episode_id: np.ndarray  # uint64 [worlds], active observation
    assignment_id: np.ndarray  # uint64 [worlds], active opponent (actor 1)
    assignment_ids: np.ndarray  # uint64 [worlds, actors], per actor slot
    vision: np.ndarray  # float32 [S, 10, 96, 96], valid rows only
    state: np.ndarray  # float32 [S, 76], valid rows only
    valid: np.ndarray  # uint8 [S]: an observation to answer with logits next step
    first: np.ndarray  # uint8 [S]: first observation of a life (zero the GRU state)
    reward: np.ndarray  # float32 [S]: earned since the slot's previous valid observation
    done: np.ndarray  # uint8 [S]: the match ended (the observation, if valid, is the next match's)
    acted: np.ndarray  # uint8 [S]: the logits given this step were accepted and sampled
    act_move: np.ndarray  # float32 [S, 2]: sampled move before the unit-disk clamp
    act_look: np.ndarray  # int32 [S, 2]: sampled look bins (x, y)
    act_marker: np.ndarray  # uint8 [S]: sampled guess choice
    act_buttons: np.ndarray  # uint8 [S, 6]: sampled presses
    diag: np.ndarray  # float32 [S, 4]: nearest opponent right/up/forward (m) and alive; never a policy input


class ActorStats(TypedDict):
    policy: str
    knobs: dict[str, float] | None
    reward: float
    base_return: float
    shaping_return: float
    kills: int
    deaths: int
    damage_dealt: float
    damage_taken: float
    shots: int
    no_target_shots: int
    cells_explored: int
    visible_ticks: int
    hits: int
    headshots: int
    pickups: int
    alive_ticks: int
    decisions: int
    accuracy: float
    distance_moved: float
    moving_share: float
    sprinting_share: float
    crouching_share: float
    sliding_share: float
    jumps: int
    visible_seconds: float
    mean_engagement_distance: float
    time_to_first_hit: float | None


class Episode(TypedDict):
    scenario: str
    scenario_kind: str
    success: bool
    goals_reached: int
    time_to_goal: float | None
    time_to_first_hit: float | None
    dummy_kills: int
    placement_miss: bool
    world: int
    episode: int
    episode_id: int
    assignment_id: int
    assignment_ids: list[int]
    world_seed: int
    level_id: str
    map: dict[str, Any]
    requested_band: str | None
    size_miss: bool
    side: str
    winner: int
    ticks: int
    elapsed_ticks: int
    policies: list[dict[str, Any]]
    actors: list[ActorStats]


class ArenaEnv:
    """`ArenaEnv(config)`: config is a dict (or JSON string) of crates/arena-env EnvConfig."""

    def __init__(self, config: dict[str, Any] | str | None = None):
        text = config if isinstance(config, str) else json.dumps(config or {})
        self._env = NativeEnv(text)
        self.spec: dict[str, Any] = json.loads(self._env.spec_json())
        s = self.slots = self.spec["slots"]
        self.worlds: int = self.spec["worlds"]
        self.actors: int = self.spec["actors"]
        c, h, w = self.spec["vision_shape"]
        self._out = Step(
            episode_id=np.zeros(self.worlds, np.uint64),
            assignment_id=np.zeros(self.worlds, np.uint64),
            assignment_ids=np.zeros((self.worlds, self.actors), np.uint64),
            vision=np.zeros((s, c, h, w), np.float32),
            state=np.zeros((s, self.spec["state_size"]), np.float32),
            valid=np.zeros(s, np.uint8),
            first=np.zeros(s, np.uint8),
            reward=np.zeros(s, np.float32),
            done=np.zeros(s, np.uint8),
            acted=np.zeros(s, np.uint8),
            act_move=np.zeros((s, 2), np.float32),
            act_look=np.zeros((s, 2), np.int32),
            act_marker=np.zeros(s, np.uint8),
            act_buttons=np.zeros((s, self.spec["buttons"]), np.uint8),
            diag=np.zeros((s, self.spec["diag_size"]), np.float32),
        )
        self._buffers = (
            self._out.vision,
            self._out.state,
            self._out.valid,
            self._out.first,
            self._out.reward,
            self._out.done,
            self._out.acted,
            self._out.act_move,
            self._out.act_look,
            self._out.act_marker,
            self._out.act_buttons,
            self._out.diag,
        )

    @property
    def look_bins(self) -> np.ndarray:
        return np.asarray(self.spec["look_bins"], np.float32)

    def reset(self) -> Step:
        """First observations of every world (tick 0)."""
        self._env.reset(*self._buffers)
        return self._active_step()

    def step(self, logits: np.ndarray) -> Step:
        """Answer the valid slots with float32 logits [S, 64] (other rows are ignored)."""
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        if logits.shape != (self.slots, self.spec["logits_size"]):
            raise ValueError(f"logits must be [{self.slots}, {self.spec['logits_size']}], got {logits.shape}")
        self._env.step(logits, *self._buffers)
        return self._active_step()

    def _active_step(self) -> Step:
        ids = self._env.active_ids()
        self._out.episode_id[:] = [e for e, _ in ids]
        self._out.assignment_ids[:] = [a for _, a in ids]
        self._out.assignment_id[:] = self._out.assignment_ids[:, 1]
        return self._out

    def set_scenario_weights(self, weights: dict[str, float]) -> None:
        """Replace the next-episode distribution. Omitted IDs receive zero."""
        self._env.set_scenario_weights(weights)
        self.spec = json.loads(self._env.spec_json())

    def active_scenarios(self) -> list[str]:
        """Scenario id per world for the current observation."""
        return self._env.active_scenarios()

    def set_reward_weights(self, weights: dict[str, float]) -> None:
        """Patch only the supplied reward terms for the next decision."""
        self._env.set_reward_weights(json.dumps(weights))
        self.spec = json.loads(self._env.spec_json())

    def record_next(self, world: int, meta: dict[str, Any] | None = None) -> None:
        """Record world `world`'s next episode (an fps-recording-v1 file the game can open)."""
        self._env.record_next(world, json.dumps(meta or {}))

    def set_policy(
        self, world: int, actor: int, policy: str, temperature: float = 1.0, *,
        knobs: dict[str, float] | None = None, jitter: float = 0.0, assignment_id: int | None = None,
    ) -> None:
        """Switch a slot to external, scripted or random from that world's next episode."""
        self._env.queue_policy(world, actor, policy, temperature, assignment_id, knobs, jitter)

    def take_episodes(self) -> list[Episode]:
        """Episodes finished since the last call (per-actor stats)."""
        return json.loads(self._env.take_episodes_json())

    def take_recordings(self) -> list[tuple[int, int, str]]:
        """Recordings finished since the last call: (world, episode, JSON text)."""
        return self._env.take_recordings()

    def save_recordings(self, folder: str | Path, prefix: str = "episode") -> list[Path]:
        """Write finished recordings to `folder`; returns the paths."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for world, episode, text in self.take_recordings():
            p = folder / f"{prefix}_w{world:03d}_e{episode:05d}.json"
            p.write_text(text, encoding="utf-8")
            paths.append(p)
        return paths
