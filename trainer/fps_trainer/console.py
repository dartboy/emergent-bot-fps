"""Trainer console output, independent of torch and the environment."""

import os
import sys
import traceback
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout

from .robust import plain, short


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(plain(text))
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def capture(folder):
    def warning(message, category, *args, **kwargs):
        print(short(f"! {category.__name__} {message}"), file=sys.stderr, flush=True)

    with warnings.catch_warnings():
        warnings.showwarning = warning
        if os.getenv("FPS_SUPERVISED"):
            yield
            return
        with (folder / "train.log").open("a", encoding="utf8", buffering=1) as log, \
                redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                yield
            except Exception:
                # The interpreter prints the traceback after redirection ends.
                traceback.print_exc(file=log)
                raise


def duration(seconds):
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours:02}:{rest // 60:02}:{rest % 60:02}"


def banner(reason, run, iteration, elapsed, rate, stage=None):
    print(f"== {reason}  {run:.42}  stage {stage or '-':.20}  it {iteration}  "
          f"elapsed {duration(elapsed)}  {rate:.0f} dec/s ==", flush=True)


def table(rows):
    """One row per scenario. Gates default to a minimum threshold."""
    def line(name, values, gate=""):
        fields = "".join(f"{v:>9}" for v in values)
        return short(f"{name:24.24}{fields}  {gate}".rstrip())

    columns = ("episodes", "reward", "change", "kills", "deaths", "accuracy")
    lines = [line("scenario", columns, "gate" if any(r.get("gate") or r.get("gates") for r in rows) else "")]
    for row in rows:
        values = (0, "-", "-", "-", "-", "-")
        if row["count"]:
            trend = row.get("change")
            values = (row["count"], f"{row['reward']:+.2f}", "-" if trend is None else f"{trend:+.2f}",
                      f"{row['kills']:.2f}", f"{row['deaths']:.2f}", f"{row['accuracy']:.1%}")
        gates = row.get("gates", []) or ([row["gate"]] if row.get("gate") else [])
        if not gates:
            lines.append(line(row["scenario"], values))
        for i, g in enumerate(gates):
            value, target = g["value"], g["threshold"]
            lower = g.get("lower_is_better", False)
            passed = value is not None and (value <= target if lower else value >= target)
            display = "-" if value is None else f"{value:.3g}"
            gate = (f"{g['metric']:.22} {display} {'<=' if lower else '>='} {target:.3g} "
                    f"{'✓' if passed else '✗'}")
            lines.append(line("", ("",) * 6, gate) if i else line(row["scenario"], values, gate))
    return "\n".join(lines)


class Console:
    def __init__(self, cfg):
        self.every = cfg["every"]
        self.period = cfg["summary_every"]
        self.previous = None
        self.count = 0
        self.sums = dict.fromkeys(("reward", "kills", "deaths", "accuracy"), 0.)

    def log(self, row, scenarios=None):
        it = row["iteration"]
        if self.every and it % self.every == 0:
            line = (f"it {it:6}  {row['decisions'] / 1e6:.2f}M  {row['decisions_per_s']:.0f} dec/s  "
                    f"roll {row['rollout_s']:.1f}s upd {row['update_s']:.1f}s  "
                    f"pi {row['policy_loss']:+.3f} v {row['value_loss']:.3f} ent {row['entropy']:.2f} "
                    f"kl {row['approx_kl']:.4f} ev {row['explained_var']:+.2f}")
            if row.get("critic_warmup"):
                line += "  [critic warm-up]"
            if e := row.get("episode"):
                line += f"  {e['count']} eps R {e['reward']:+.2f}"
            print(short(line), flush=True)
        if not self.period:
            return
        if scenarios is not None:
            if it % self.period == 0:
                print(table(scenarios()), flush=True)
            return
        if e := row.get("episode"):
            self.count += e["count"]
            for key in self.sums:
                self.sums[key] += e[key] * e["count"]
        if it % self.period == 0:
            means = {k: v / self.count for k, v in self.sums.items()} if self.count else {}
            reward = means.get("reward")
            change = reward - self.previous if reward is not None and self.previous is not None else None
            print(table([dict(scenario="match", count=self.count, change=change, **means)]), flush=True)
            self.previous = reward
            self.count = 0
            self.sums = dict.fromkeys(self.sums, 0.)
