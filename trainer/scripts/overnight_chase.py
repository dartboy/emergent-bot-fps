"""Unattended course. Start once from trainer/ after the recovery run has started."""
from pathlib import Path
import json
import secrets
import shutil
import statistics
import subprocess
import sys
import time

from fps_trainer import robust

RUN = "foundation/pursuit"
ROOT = Path("runs") / RUN
SMOKE = Path("runs/foundation/pursuit-smoke")
BASE = Path("../target/chase-start/hour-0.pt")
PY = sys.executable


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def recovery():
    while True:
        state = read(SMOKE / "status.json")
        if state["state"] == "finished":
            break
        if state["state"] == "failed":
            raise RuntimeError("Smoke training failed")
        time.sleep(3)
    if state["elapsed_s"] < 900 or not list((SMOKE / "export").rglob("*.onnx")):
        raise RuntimeError("Missing smoke budget or ONNX")
    rows = [json.loads(line) for line in (SMOKE / "metrics.jsonl").read_text().splitlines()]
    def success(batch):
        values = [r["by_scenario"]["aim_visible"] for r in batch if "aim_visible" in r.get("by_scenario", {})]
        return sum(v["success"]*v["count"] for v in values)/sum(v["count"] for v in values)
    before, after = success(rows[:5]), success(rows[-25:])
    print("Smoke", before, after, statistics.mean(r["decisions_per_s"] for r in rows))
    if after < .80 and after <= before:
        raise RuntimeError("No visible aim recovery. Compare fresh weights before proceeding.")


def train(hour):
    args = ["fork", str(BASE), "configs/chase.toml"] if hour == 1 else ["resume", RUN]
    for attempt in range(3):
        result = subprocess.run([PY, "-u", "-m", "fps_trainer.train", *args, "--set", f"run.hours={hour}"])
        if result.returncode == 0:
            break
        if not (ROOT / "checkpoints/latest.pt").exists():
            result.check_returncode()
        args = ["resume", RUN]
        time.sleep(10)
    result.check_returncode()
    if read(ROOT / "status.json")["elapsed_s"] < hour*3600:
        raise RuntimeError("Trainer stopped early")


def publish(checkpoint, folder, label):
    import torch
    torch.set_num_threads(2)
    from fps_trainer.export import export
    from fps_trainer.model import Policy
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = Policy().eval()
    net.load_state_dict(ck["model"])
    export(net, folder, ck["spec"], label, ck["training"])


def blind(hours):
    order = list(hours)
    secrets.SystemRandom().shuffle(order)
    dest = ROOT / "playtest-B"
    dest.mkdir()
    for letter, hour in zip("ABC", order):
        folder = dest / letter
        folder.mkdir()
        source = ROOT / "export" / f"hour-{hour}"
        meta = read(source / "manifest.json")
        shutil.copyfile(source / meta["onnx_file"], folder / "bot.onnx")
        meta.update(model_id="blind-" + letter, onnx_file="bot.onnx", training={})
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    (dest / "reveal.txt").write_text(str(dict(zip("ABC", order))))


def main():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    print("Waiting for smoke gate", flush=True)
    recovery()
    rows = ["# Pursuit review", "", "Rates use the same held-out seeds each hour. Refind requires at least one second unseen.",
            "", "|Hour|Run found / hidden|Navigation|Recall|Strafe accuracy|Rear attacker wins / 60|Bot head wins / 60|Reversal miss / 60|",
            "|---|---|---|---|---|---|---|---|"]
    previous = None
    first_run = None
    stale = 0
    for hour in range(1, 7):
        print(f"Starting hour {hour}", flush=True)
        train(hour)
        label = f"hour-{hour}"
        ck = ROOT / "milestones" / (label + ".pt")
        dest = ROOT / "reviews" / label
        print(f"Publishing and reviewing {label}", flush=True)
        publish(ck, ROOT / "export" / label, label)
        for attempt in range(2):
            result = subprocess.run([PY, "-u", "scripts/review_chase.py", str(ck), str(dest)])
            if result.returncode == 0:
                break
            dest = dest.with_name(label + "-retry")
        result.check_returncode()
        data = read(dest / "report.json")
        run = data["run"]
        nav, recall = [data[k]["success"] for k in ("navigate", "recall")]
        aim = data["strafe"]["accuracy"]
        rear = data["rear80"]
        rows.append(f"|[{hour}](reviews/{dest.name}/report.json)|{run['found']} / {run['hidden']}|{nav:.1%}|"
                    f"{recall:.1%}|{aim:.1%}|{rear['attacker']}|{rear['bot_head']}|{data['reversal']['trials_with_miss']}|")
        robust.write_text(ROOT / "review.md", "\n".join(rows) + "\n")
        score = (run["refind"], nav, recall)
        if score[0] is None:
            raise RuntimeError("No hidden run trials")
        if hour == 1:
            first_run = score[0]
        improved = previous is None or any(x > y for x, y in zip(score, previous))
        stale = 0 if improved else stale + 1
        previous = score
        if stale >= 2 or (hour == 1 and not run["found"] and not recall):
            rows.append("\nStopped after hour " + str(hour) + " for lack of progress.")
            break
    rows.extend(["", "## Latest checks", ""])
    checks = [
        ("Run refind at least 60%", score[0] >= .60),
        ("Run refind above hour one", score[0] > first_run),
        ("Navigation at least 70%", nav >= .70),
        ("Rear attacker wins at least 85%", rear["attacker"] >= .85 * rear["n"]),
        ("Rear bot headshot wins at most 5%", rear["bot_head"] <= .05 * rear["n"]),
        ("Strafe accuracy 30–45%", .30 <= aim <= .45),
    ]
    for title, passed in checks:
        rows.append(f"- {title} — " + ("pass" if passed else "miss"))
    if aim > .45:
        rows.append("- Aim exceeds the band. Consider testing a 50–100 ms delay after playing. No delay was applied.")
    rows.extend(["", "## Playtest", "", "Score fairness, readability and rematch interest from 1 to 5. Note pursuit after hiding, believable searches, deception, surprise attacks and strafe reversals.", ""])
    if hour == 6:
        blind([1, 3, 6])
        rows.append("\nAll six hours completed. Use playtest-B for blind review.")
    robust.write_text(ROOT / "review.md", "\n".join(rows) + "\n")


if __name__ == "__main__":
    with robust.awake():
        main()
