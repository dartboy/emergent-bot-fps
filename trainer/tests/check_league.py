"""Focused C4 checks without native simulation or torch. Run from trainer/."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from fps_trainer import config, eval
from fps_trainer.league import League, learner_slots, schedule, settle


class Fake:
    worlds = 2

    def __init__(self, actors):
        self.spec = {"config": {"actors": actors}}
        self.next = {}
        self.out = SimpleNamespace(assignment_id=np.zeros(2, int), episode_id=np.zeros(2, int),
                                   valid=np.array([1, 0, 1, 0]), reward=np.zeros(4), done=np.zeros(4))

    def set_policy(self, world, actor, policy, temperature, **kwargs):
        assert actor == 1 and world not in self.next
        self.next[world] = (policy, kwargs)

    def complete(self, w, winner):
        out = self.out
        e = dict(world=w, winner=winner, episode_id=int(out.episode_id[w]),
                 assignment_id=int(out.assignment_id[w]))
        policy, kw = self.next.pop(w)
        out.episode_id[w] += 1
        out.assignment_id[w] = kw["assignment_id"]
        out.valid[2*w+1] = policy == "external"
        return e

    def set_reward_weights(self, weights):
        self.patch = weights


def check():
    for file in Path("configs").glob("*.toml"):
        config.load(file)
    pool, cfg = config.load("configs/pool.toml"), config.load("configs/league.toml")
    actors = cfg["env"]["actors"]
    slots = learner_slots(actors, 2)
    env = Fake(actors)
    cfg["league"].update(league_fraction=1., active_snapshots=1)
    league = League(cfg, None, np.random.default_rng(12))
    league.snapshots.append("25")
    league.elo["25"] = 1000.
    league.start(env, env.out, 1)
    assert not league.batches(env.out) and league.pinned() == {"25"}
    league.selected = ["50"]
    for w in range(2):
        assert league.finish(env, env.out, env.complete(w, 0), 1) == "scripted:hesitant"
        assert env.next[w][0] != "external"  # cap occupied until the last release
    assert league.batches(env.out) == {"25": [1, 3]}
    assert slots.tolist() == [0, 2] and league.elo["scripted:hesitant"] == 1000.
    env.out.valid[1] = 0
    assert league.batches(env.out) == {"25": [3]}
    for w in range(2):
        assert league.finish(env, env.out, env.complete(w, 1), 1) == "25"
    assert league.pinned() == {"50"} and league.p("25") == .25
    assert league.elo["25"] > 1000 and league.p("50") == .5

    # A drill rotates assignments but contributes no game or Elo update.
    before = json.dumps([league.games, league.elo])
    drill = dict(env.complete(0, -1), scenario_kind="explore")
    env.out.valid[1] = 0
    assert league.finish(env, env.out, drill, 1) is None
    assert json.dumps([league.games, league.elo]) == before
    assert all(1 not in rows for rows in league.batches(env.out).values())
    assert 0 in env.next

    saved = json.loads(json.dumps(dict(env_steps=15_000_000, league=league.state)))
    restored = League(cfg, None, np.random.default_rng(11), saved["league"])
    assert restored.games == league.games and restored.elo == league.elo and not restored.pinned()
    restored.snapshots[:] = ["25", "50", "75", "100", "125", "150", "175", "200"]
    restored.elo.update(dict.fromkeys(restored.snapshots, 1000))
    restored.elo["75"] = 1200
    restored.games["50"] = [1, 10]
    restored.cfg.update(active_snapshots=2, recent=1, top=1, weaknesses=1, milestone_every=125)
    restored.select()
    assert len(set(restored.selected)) == 2
    restored.active[0] = (1, "25")
    restored.queued[0] = (2, "100")
    restored.folder = MagicMock()
    restored.prune()
    assert restored.snapshots == ["25", "50", "75", "100", "125", "200"]
    cfg["league"]["calibration"] = "ratings.json"
    elo = {"scripted:" + p: 900 for p in config.PRESETS}
    elo[eval.CLASSIC] = 1000
    with patch.object(Path, "read_text", return_value=json.dumps({"elo": elo})):
        calibrated = League(cfg, None, league.rng, promote=True)
        assert calibrated.elo["scripted:hesitant"] == 900
    assert schedule(env, pool, 15_000_000, True) == schedule(env, cfg, saved["env_steps"], True)
    assert env.patch == {"explore": .003 * .7, "no_target_shot": -.02 * .7}
    assert schedule(env, cfg, 50_000_000, True) == ({"explore": 0., "no_target_shot": 0.}, 0.)
    cfg["anchor"]["fade_steps"] = 0
    assert schedule(env, cfg, 50_000_000, True)[1] == .5

    pending = np.array([1, 1])
    rewards, terms = np.zeros((2, 2)), np.zeros((2, 2))
    env.out.valid[0] = 0
    env.out.reward[:] = [0, 99, .5, 99]
    assert not settle(pending, rewards, terms, env.out, slots)
    assert pending.tolist() == [1, -1] and rewards.sum() == .5
    pending = np.where(pending >= 0, 0, -1)
    env.out.done[0] = 1
    env.out.reward[0] = -2
    assert settle(pending, rewards, terms, env.out, slots)
    assert terms[0, 0] == 1 and rewards[0, 0] == -2 and pending[0] == -1

    def match(pair, models, seed, side, record):
        actor = dict(no_target_shots=2, cells_explored=7)
        return dict(world_seed=seed, level_id="test", side=side, winner=0, elapsed_ticks=1800,
                    actors=[actor, actor]), 60

    folder = MagicMock()
    with patch.object(eval, "match", match):
        eval.tournament([eval.CLASSIC, "model"], {}, 2, folder)
    data = json.loads((folder / "results.json").write_text.call_args_list[0].args[0])
    assert data["win_rate"][eval.CLASSIC]["model"] == 1 and data["elo"][eval.CLASSIC] == 1000
    assert data["means"]["model"] == {"no_target_shots_per_min": 4., "cells_per_match": 7.}
    print("league checks passed")


if __name__ == "__main__":
    check()
