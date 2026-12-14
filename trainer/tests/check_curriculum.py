"""Run from trainer/ with python tests/check_curriculum.py. Standard library only."""

import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fps_trainer import config, console, curriculum, robust, runs, status

SMOKE = ROOT / "configs/curriculum-smoke.toml"


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(args)


def check_config():
    cfg = config.load(SMOKE)
    scenarios = cfg["env"]["scenarios"]
    assert len(scenarios) == 12 and sum(s["weight"] for s in scenarios) == 1
    assert scenarios[0]["weight"] == 1 and scenarios[-1] == dict(kind="match", id="match", weight=0)
    rejects(config.load, SMOKE, {"env.scenarios": []})
    rejects(config.load, SMOKE, {"run.program": "selfplay"})
    rejects(config.load, SMOKE, {"curriculum.file": "missing.toml"})
    for update in [dict(scenarios={}), dict(scenarios={"missing": 1}), dict(scenarios={"visible": 0}),
                   dict(id="move_search"), dict(min_iters=41), dict(id="it123"), dict(id="../escape"),
                   dict(gate=dict(window=1, metric="typo", min=1)),
                   dict(gate=dict(window=1, metric="success", min=1, max=2))]:
        plan = deepcopy(cfg["curriculum"])
        plan["stage"][0].update(update)
        rejects(curriculum.validate, plan)
    plan = cfg["curriculum"]
    plan["scenarios"]["match"]["reward"] = dict(explore=.1)
    rejects(curriculum.validate, plan)


def check_gates():
    plan = curriculum.load(ROOT / "configs/curricula/foundation.toml")
    assert plan["scenarios"]["static"]["params"]["seconds"] == 6
    c = curriculum.Curriculum(plan)
    c.unlock("passed")
    c.unlock("timed_out")
    gate = c.stages["navigate"]["gate"]
    gate["window"] = 4
    gate["conditions"][0]["aggregation"] = "rate"
    c.observe(dict(scenario="survey", success=True))
    c.observe(dict(scenario="visible", success=True))
    for t in (10, 25, 39):
        c.observe(dict(scenario="hidden", success=True, time_to_goal=t))
    assert not c.metrics()[0] and c.progress()["gate_count"] == 3
    c.observe(dict(scenario="hidden", success=False, time_to_goal=None))
    passed, rows = c.metrics()
    assert passed and [r["value"] for r in rows] == [.75, 25]
    c.observe(dict(scenario="hidden", success=True, time_to_goal=26))
    assert not c.metrics()[0] and c.metrics()[1][1]["value"] == 26
    for _ in range(4):
        c.observe(dict(scenario="hidden", success=True, time_to_goal=None))
    assert not c.metrics()[0] and c.metrics()[1][1]["value"] is None
    table = console.table([curriculum.summary("navigate", [], c.metrics()[1])])
    assert "time_to_goal" in table and "success" in table
    actor = dict(kills=2, visible_ticks=5, shots=0)
    e = dict(actors=[actor], scenario="strafe", success=False, goals_reached=0, dummy_kills=2,
             placement_miss=False, time_to_goal=None, elapsed_ticks=1200)
    assert curriculum.episode_info(e, 60)["kills_per_minute"] == 6


def check_engine():
    plan = config.load(SMOKE)["curriculum"]
    c = curriculum.Curriculum(plan)
    assert c.weights()["visible"] == 1 and c.weights()["match"] == 0
    for _ in range(16):
        c.observe(dict(scenario="visible", success=False))
    for _ in range(9):
        assert c.tick() is None
    assert c.tick() == "stage_passed"
    assert c.weights()["search"] == .7
    for _ in range(39):
        assert c.tick() is None
    assert c.tick() == "stage_timed_out"
    w = c.weights()
    assert math.isclose(w["visible"], .1) and math.isclose(w["search"], .2)
    assert math.isclose(w["hidden"], .49) and math.isclose(w["survey"], .21)
    c.reviewed([dict(scenario="move", passed=False), dict(scenario="move_search", passed=True)], 50)
    assert c.statuses["move"] == "regressed" and c.statuses["move_search"] == "timed_out"
    assert c.weights()["visible"] == c.weights()["search"]
    c.reviewed([dict(scenario="move", passed=True)], 51)
    assert c.weights() == w
    for _ in range(16):
        c.observe(dict(scenario="hidden", success=False))
    twin = curriculum.Curriculum(plan, json.loads(json.dumps(c.state)))
    for _ in range(10):
        assert c.tick() == twin.tick() and c.state == twin.state
    assert c.focus == "aim_static"
    while not c.blend:
        gate = c.stages[c.focus]["gate"]
        for _ in range(gate["window"]):
            c.observe(dict(scenario=gate["scenarios"][0], success=False, kills_per_minute=0))
        for _ in range(10):
            event = c.tick()
        assert event == "stage_passed"
    assert c.focus == "full_game" and c.tick() is None
    w = c.weights()
    assert math.isclose(sum(w.values()), 1) and math.isclose(w["match"], 6 * w["visible"])
    assert math.isclose(w["match"], 3 * w["search"])
    c.reviewed([dict(scenario="move", passed=False)], 100)
    assert c.weights()["visible"] == c.weights()["search"]
    assert runs.model_id("foundation/x", 100, c.focus) == "foundation/x@full_game.it100"


def check_control(folder):
    cfg = config.load(SMOKE)
    (folder / "run.json").write_text(json.dumps(dict(config=cfg)))
    (folder / "checkpoints").mkdir()
    (folder / "checkpoints/latest.pt").touch()
    c = curriculum.Curriculum(cfg["curriculum"])

    def send(action, *args):
        curriculum.main([action, str(folder), *args])
        assert c.tick(c.poll(folder)) == "control_" + action
        assert c.poll(folder) is None

    send("hold")
    c = curriculum.Curriculum(cfg["curriculum"], json.loads(json.dumps(c.state)))
    assert c.poll(folder) is None
    for _ in range(50):
        assert c.tick() is None
    send("advance")
    assert c.focus == "move_search" and c.statuses["move"] == "advanced"
    send("hold", "move")
    assert c.focus == "move" and c.weights()["visible"] == .7
    send("release")
    assert c.focus == "move_search" and not c.state["hold"]
    assert c.tick(dict(id="bad", action="hold", stage="track")) == "control_rejected"


def check_scales():
    stats = {}
    labels = ["a", "b", "a", "b"]
    scales = curriculum.return_scales(stats, labels, [-1, -100, 1, 100])
    adv = [v / s for v, s in zip([-2, -200, 2, 200], scales)]
    assert adv == [-2, -2, 2, 2]
    restored = json.loads(json.dumps(stats))
    assert curriculum.return_scales(restored, ["a", "a"], [3, 5]) == [math.sqrt(5)] * 2
    assert curriculum.return_scales(restored, ["b", "c"], [math.nan, 0]) == [1, 1]
    assert restored["b"][0] == 2


def check_loop(folder):
    """Exercise the trainer's real checkpoint, review scheduling and resume paths."""
    torch = MagicMock()
    torch.__version__ = "stub"
    torch.save.side_effect = lambda state, stream: stream.write(json.dumps(
        state, default=lambda _: None).encode())
    stubs = {key: MagicMock() for key in ("numpy", "arena_env", "fps_trainer.model", "fps_trainer.export")}
    stubs["fps_trainer.export"].trainer_commit.return_value = "test"
    with patch.dict(sys.modules, torch=torch, **stubs), patch("signal.signal"):
        from fps_trainer.train import Trainer

        t = Trainer.__new__(Trainer)
        t.cfg = config.load(SMOKE, {"run.iterations": 12, "run.checkpoint_every": 0})
        t.run_dir, t.run_id = folder, "foundation/test"
        t.parent = t.init_ref = t.anchor_ref = None
        t.bad, t.diff, t.review_envs = [], {}, {}
        t.spec = dict(sim_version="stub", threads=1)
        t.env_seed = t.n = t.temperature = 1
        t.stop = t.resume = False
        t.iteration = t.decisions = t.env_steps = t.episodes = t.cooldown = 0
        t.opt, t.net, t.league, t.rng, t.env, t.device = (MagicMock() for _ in range(6))
        t.opt.param_groups = [{}]
        t.reset_env = t.save_recordings = MagicMock()
        t.training_info = t.update = dict
        t.log = MagicMock()
        t.curriculum = curriculum.Curriculum(t.cfg["curriculum"])
        t.return_stats = {"visible": [3, 1, 2]}
        t.stage = t.curriculum.focus
        t.recovery = robust.Recovery(folder, 0, robust.faults("review@it:2,crash@it:11"))

        def collect(out):
            for _ in range(2):
                t.curriculum.observe(dict(scenario="visible", success=True))
            return out

        t.collect = collect
        try:
            t.run()
        except RuntimeError as exc:
            assert "injected crash" in str(exc)
        else:
            raise AssertionError("missed crash")
        saved = json.loads((folder / "checkpoints/latest.pt").read_bytes())
        assert saved == json.loads((folder / "milestones/move.pt").read_bytes())
        assert saved["iteration"] == 10 and saved["model_id"] == "foundation/test@move.it10"
        assert saved["return_stats"] == t.return_stats
        assert saved["curriculum"]["statuses"] == {"move": "passed", "move_search": "active"}
        assert t.recovery.failures["review"] == 1
        assert t.env.set_scenario_weights.call_args.args[0]["search"] == .7
        t.resume, t.metrics_size = True, saved["metrics_size"]
        t.curriculum = curriculum.Curriculum(t.cfg["curriculum"], saved["curriculum"])
        t.recovery = robust.Recovery(folder, 10, set())
        t.curriculum.state["next_review"] = 0
        t.review_stage = MagicMock(return_value=[dict(success=False, reward=0, kills=0, deaths=0,
                                                       accuracy=0)] * 8)
        t.run()
        assert t.review_stage.call_count == 2 and t.net.train.called
        final = json.loads((folder / "milestones/final.pt").read_bytes())
        assert final["model_id"] == "foundation/test@move_search.it12"
        progress = status.read(folder)
        assert progress["stage_age"] == 2 and progress["last_review"]["iteration"] == 11
        assert progress["last_review"] == final["curriculum"]["last_review"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")  # as fps-train main does
    check_config()
    check_gates()
    check_engine()
    with TemporaryDirectory() as folder:
        check_control(Path(folder))
    check_scales()
    with TemporaryDirectory() as folder:
        check_loop(Path(folder))
    print("curriculum checks passed")
