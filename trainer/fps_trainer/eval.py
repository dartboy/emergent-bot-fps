"""Paired, fixed-seed evaluation. Run from trainer with python -m fps_trainer.eval."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .config import PRESETS
from .league import rate
from .runs import resolve

CLASSIC = "scripted:classic"


def match(pair, models, seed, side, record):
    import torch
    from arena_env import ArenaEnv
    from .model import HIDDEN_SIZE, LOGITS_SIZE
    from .train import check_contract

    actors = [{"policy": "external" if x in models else x, "temperature": 1.} for x in pair]
    env = ArenaEnv(dict(worlds=1, threads=1, actors=actors, seed=seed, match_seconds=60, kill_limit=5,
                        map=dict(profile="training", seed=seed, pair_mode="mirrored", side=side)))
    for name in pair:
        if name in models and models[name][1] is not None:
            check_contract(models[name][1], env.spec)
    out = env.reset()
    logits = np.zeros((2, LOGITS_SIZE), np.float32)
    h = torch.zeros(2, HIDDEN_SIZE)
    # record_next starts on episode one. Use the same episode index for both
    # sides and all pairs. Episode zero has independent RNG and is discarded.
    if record:
        env.record_next(0, {"pair": pair, "side": side, "map_seed": seed})
    with torch.no_grad():
        for episode in range(2):
            h.zero_()
            while True:
                for i, name in enumerate(pair):
                    if not out.valid[i]:
                        continue
                    if out.first[i]:
                        h[i].zero_()
                    y, _, memory = models[name][0].step(torch.from_numpy(out.vision[i:i+1]),
                                                       torch.from_numpy(out.state[i:i+1]), h[i:i+1])
                    logits[i] = y[0].numpy()
                    h[i] = memory[0]
                out = env.step(logits)
                if out.done[0]:
                    result, = env.take_episodes()
                    break
    if record:
        (_, _, data), = env.take_recordings()
        record.write_text(data, encoding="utf8")
    return result, env.spec["tick_rate"]


def tournament(names, models, matches, folder):
    folder.mkdir(parents=True, exist_ok=False)
    ratings = dict.fromkeys(names, 1000.)
    fixed = {CLASSIC}
    wins = {a: {b: 0 for b in names if b != a} for a in names}
    totals = {a: np.zeros(4) for a in names}
    games = []
    for index, pair in enumerate(itertools.combinations(names, 2)):
        a, b = pair
        for k in range(matches // 2):
            seed = 8_000_000_000_000_000 + k
            for side in ("A", "B"):
                record = folder / f"pair-{index:03}-{side}.json" if k == 0 else None
                e, hz = match(pair, models, seed, side, record)
                identity = (e["world_seed"], e["level_id"])
                if side == "A":
                    first = identity
                elif first != identity:
                    raise RuntimeError("paired sides used different seeds")
                if e["side"] != side:
                    raise RuntimeError("incorrect side for paired match")
                winner = e["winner"]
                if winner != -1:
                    wins[pair[winner]][pair[1-winner]] += 1
                rate(ratings, a, b, .5 if winner == -1 else float(winner == 0), fixed)
                for name, s in zip(pair, e["actors"]):
                    totals[name] += [s["no_target_shots"], e["elapsed_ticks"] / hz,
                                     s["cells_explored"], 1]
                games.append(dict(pair=pair, map_seed=seed, world_seed=e["world_seed"],
                                  side=side, winner=winner))
    matrix = {a: {b: n / matches for b, n in row.items()} for a, row in wins.items()}
    stats = {a: dict(no_target_shots_per_min=shots * 60 / seconds, cells_per_match=cells / count)
             for a, (shots, seconds, cells, count) in totals.items()}
    data = dict(elo=ratings, win_rate=matrix, means=stats, games=games)
    (folder / "results.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    lines = ["| Player | Elo | No-target shots/min | Cells/match |", "|---|---:|---:|---:|"]
    for name in sorted(names, key=ratings.get, reverse=True):
        s = stats[name]
        lines.append(f"| {name} | {ratings[name]:.1f} | {s['no_target_shots_per_min']:.2f} | {s['cells_per_match']:.2f} |")
    lines += ["", "Win rate by row (draws count as games)", "",
              "| Player | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for name, row in matrix.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[b]:.1%}" if b in row else "-" for b in names) + " |")
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    import torch
    from .model import Policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*")
    parser.add_argument("--presets", nargs="*", choices=PRESETS, default=PRESETS)
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    names = ["scripted:" + p for p in args.presets]
    models = {}
    for ref in args.checkpoints:
        path = resolve(ref).path
        state = torch.load(path, map_location="cpu", weights_only=False)
        name = state.get("model_id", str(path))
        net = Policy().eval().requires_grad_(False)
        net.load_state_dict(state["model"])
        models[name] = (net, state.get("spec"))
        names.append(name)
    if len(names) < 2 or len(set(names)) != len(names) or args.matches < 2 or args.matches % 2:
        parser.error("need distinct players, at least two, and a positive even match count")
    tournament(names, models, args.matches, args.out)


if __name__ == "__main__":
    main()
