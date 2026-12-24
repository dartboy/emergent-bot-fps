"""Held-out first episodes. Diagnostic geometry is never passed to the network."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from arena_env import ArenaEnv
from fps_trainer.config import load, PRESETS
from fps_trainer.model import Policy
from hour_zero import fixed

CHASE = ("run", "hide", "double_back", "fight_back", "long_hide")


def median(values):
    return statistics.median(values) if values else None


def marker_error(row, target, index):
    sine, cosine, elevation, distance = row[index:index+4]
    elevation *= np.pi / 2
    flat = np.cos(elevation)
    return float(np.linalg.norm(target - distance * 100 *
                                np.array([sine * flat, np.sin(elevation), cosine * flat])))


@torch.inference_mode()
def probe(net, name, count, mode="normal", dest=None):
    cfg = load("configs/chase.toml")["env"]
    scenario = "match" if name in PRESETS else name
    spec = next(s for s in cfg["scenarios"] if s["id"] == scenario)
    spec["weight"] = 1.
    cfg.update(worlds=count, threads=min(count, 12), scenarios=[spec], seed=910771,
               actors=[dict(policy="external", temperature=0),
                       dict(policy="scripted:" + (name if name in PRESETS else "classic"), temperature=0)])
    env = ArenaEnv(cfg)
    out = env.reset()
    if dest and name == "run" and mode == "normal":
        for w in range(min(4, count)):
            env.record_next(w, {"review": name})
    device = next(net.parameters()).device
    hidden = torch.zeros(count, 256, device=device)
    logits = np.zeros((env.slots, 64), np.float32)
    first = np.full(count, -1)
    last = np.full(count, -1)
    lost = np.zeros(count, bool)
    found = np.zeros(count)
    away = np.zeros(count)
    wrong = np.zeros(count, int)
    actions = np.zeros(12, int)
    errors = []
    results = {}
    for tick in range(1202):
        active = np.flatnonzero((out.episode_id == 0) & out.valid[::2].astype(bool))
        visible = out.vision[::2, 6].any(axis=(1, 2))
        for i in active:
            if visible[i]:
                if first[i] < 0:
                    first[i] = tick
                if lost[i] and not found[i]:
                    found[i] = (tick - last[i] - 1) / 20
                last[i] = tick
                away[i] = 0
            elif name in CHASE and last[i] >= 0:
                row = out.state[2*i]
                target = out.diag[2*i, :3]
                if tick - last[i] >= 20:
                    lost[i] = True
                if row[61] and row[70]:
                    errors.append([marker_error(row, target, k) for k in (66, 72)])
                # Wrong-exit proxy: two metres of sustained motion away while unseen.
                direction = target[[0, 2]]
                away[i] = max(0., away[i] - .5 * np.dot(row[[0, 2]], direction)
                              / max(.01, np.linalg.norm(direction)))
                if away[i] >= 2:
                    wrong[i] += 1
                    away[i] = 0
        rows = np.flatnonzero(out.valid[::2])
        if len(rows):
            state = out.state[2*rows].copy()
            if mode == "zero":
                state[:, 61:] = 0
            elif mode == "locked":
                state[:, 70:] = state[:, [61, 64, 66, 67, 68, 69]]
            hidden[out.first[::2].astype(bool)] = 0
            pred, _, memory = net.step(torch.from_numpy(out.vision[2*rows]).to(device),
                                       torch.from_numpy(state).to(device), hidden[rows])
            hidden[rows] = memory
            logits[2*rows] = pred.cpu().numpy()
        out = env.step(logits)
        actions += np.bincount(out.act_marker[2*active], minlength=12)
        for e in env.take_episodes():
            results.setdefault(e["world"], e)
        if dest:
            for w, ep, raw in env.take_recordings():
                (dest / f"run-{w}-{ep}.json").write_text(raw)
        if len(results) == count:
            break
    assert len(results) == count
    actors = [e["actors"][0] for e in results.values()]
    hits = [e["time_to_first_hit"] - first[i]/20 for i, e in results.items()
            if e["time_to_first_hit"] is not None and first[i] >= 0]
    summary = dict(n=count, success=sum(e["success"] for e in results.values())/count,
                   placement_misses=sum(e["placement_miss"] for e in results.values()),
                   timeouts=sum(e["elapsed_ticks"] >= 60*spec.get("params", {}).get("seconds", 60)
                                for e in results.values()),
                   accuracy=sum(a["hits"] for a in actors)/max(1, sum(a["shots"] for a in actors)),
                   first_hit_s=median(hits), missing_first_hits=count-len(hits),
                   sprint=statistics.mean(a["sprinting_share"] for a in actors),
                   crouch=statistics.mean(a["crouching_share"] for a in actors))
    if name in CHASE:
        summary.update(hidden=int(lost.sum()), found=int((found > 0).sum()),
                       refind=float((found > 0).sum()/lost.sum()) if lost.any() else None,
                       find_s=median(found[found > 0].tolist()), wrong_exit_proxy=int(wrong[lost].sum()),
                       abandoned=float((lost & (found == 0)).sum()/lost.sum()) if lost.any() else None,
                       marker_actions=actions.tolist(),
                       hidden_error_m=np.mean(errors, axis=0).tolist() if errors else None)
    if name in ("recall", "navigate"):
        summary.update(goal_s=median([e["time_to_goal"] for e in results.values() if e["success"]]),
                       path_ratio=median([e["actors"][0]["distance_moved"]/e["shortest_path"]
                                          for e in results.values() if e["success"] and e["shortest_path"]]))
    print(name, mode, summary, flush=True)
    if name in CHASE:
        summary["marker_moves"] = int(actions[1:9].sum())
        summary["marker_places"] = int(actions[9])
        summary["marker_clears"] = int(actions[11])
        summary["no_qualifying_loss"] = count - int(lost.sum())
    return summary


@torch.no_grad()
def review(checkpoint, dest, small=False):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = Policy().eval()
    net.load_state_dict(ck["model"])
    net.cuda()
    report = {}
    for mode in ("normal", "zero", "locked"):
        for name in (("run",) if small else CHASE):
            key = name if mode == "normal" else name + "_" + mode
            report[key] = probe(net, name, 8 if small else 48 if name == "run" else 12, mode, dest)
    for name in ("recall", "navigate", "strafe", "aim_visible", *PRESETS):
        report[name] = probe(net, name, 2 if small else 6 if name in PRESETS else 32)
    fixed(net.cpu(), dest, "--inertia-only")
    with (dest / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    for probe_name in ("rear80", "rear100", "reversal", "door"):
        batch = [r for r in rows if r["probe"] == probe_name and r["mode"] == "inertia"]
        report[probe_name] = {key: sum(int(r[key]) for r in batch) for key in list(batch[0])[3:]}
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    review(args.checkpoint, args.dest, args.small)
