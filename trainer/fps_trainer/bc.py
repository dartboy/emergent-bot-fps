"""Pretrain the arena policy from verified recordings with truncated BPTT."""

import argparse
import json
import math
import random
from pathlib import Path

import arena_env
import torch
from torch.nn import functional as F

from . import dataset, model


def soft_bins(values, bins):
    """Linear interpolation on the contract's nonuniform grid, saturating at both ends."""
    values = values.clamp(bins[0], bins[-1])
    hi = torch.searchsorted(bins, values.contiguous()).clamp(1, len(bins) - 1)
    lo = hi - 1
    weight = (values - bins[lo]) / (bins[hi] - bins[lo])
    target = values.new_zeros((*values.shape, len(bins)))
    target.scatter_(-1, lo.unsqueeze(-1), (1 - weight).unsqueeze(-1))
    return target.scatter_(-1, hi.unsqueeze(-1), weight.unsqueeze(-1))


def objective(logits, actions, bins, window):
    # At T=1 the applied unit-disk movement proxies the missing pre-clamp draw.
    move = actions[:, :2]
    mean = logits[:, model.MOVE_MEAN].tanh()
    spread = logits[:, model.MOVE_SPREAD].clamp(model.LOG_SPREAD_MIN, model.LOG_SPREAD_MAX)
    z = (move - mean) * (-spread).exp()
    movement = (0.5 * z.square() + spread + 0.5 * math.log(2 * math.pi)).sum(-1)
    look = torch.stack((logits[:, model.LOOK_X], logits[:, model.LOOK_Y]), dim=1)
    target = soft_bins(actions[:, 2:4] / window, bins)
    turn = -(target * look.log_softmax(-1)).sum(-1)
    buttons = F.binary_cross_entropy_with_logits(
        logits[:, model.BUTTONS], actions[:, 4:], reduction="none").sum(-1)
    # No guess labels in human demonstrations. Leave the marker head at its Keep prior.
    loss = movement + turn.sum(-1) + buttons
    with torch.no_grad():
        distance = (look.argmax(-1) - target.argmax(-1)).abs()
        fired = logits[:, model.BUTTONS.start] > 0
        actual = actions[:, 4].bool()
        moving = move.norm(dim=-1) > 0
        stats = torch.stack([
            loss.sum(), movement.sum(), turn[:, 0].sum(), turn[:, 1].sum(), buttons.sum(),
            (distance == 0).sum(), (distance <= 1).sum(), (fired & actual).sum(),
            fired.sum(), actual.sum(), (F.cosine_similarity(mean, move) * moving).sum(),
            moving.sum(),
        ])
    return loss.mean(), stats


def unroll(net, batch, burn):
    planes, state, actions, valid = batch
    h = state.new_zeros((len(state), net.hidden))

    def features(sl):
        vision = dataset.decode(planes[:, sl].flatten(0, 1))
        return net.features(vision, state[:, sl].flatten(0, 1)).view(len(state), -1, net.hidden)

    # The loader cuts at every first flag. Left padding must leave h at zero.
    if burn:
        with torch.no_grad():
            for i, x in enumerate(features(slice(0, burn)).unbind(1)):
                h = torch.where(valid[:, i, None], net.gru(x, h), h)
    hidden = []
    for x in features(slice(burn, None)).unbind(1):
        h = net.gru(x, h)
        hidden.append(h)
    mask = valid[:, burn:]
    return net.pi(torch.stack(hidden, 1)[mask]).float(), actions[:, burn:][mask]


def epoch(net, items, args, bins, window, optimizer=None, rng=None):
    train = optimizer is not None
    net.train(train)
    total = torch.zeros(12, device=bins.device)
    n = 0
    with torch.set_grad_enabled(train):
        for batch in dataset.batches(args.data, items, args.batch, args.burn, rng):
            batch = tuple(x.to(bins.device) for x in batch)
            # Don't reuse weight casts made under no_grad during burn-in.
            with torch.autocast(bins.device.type, dtype=torch.bfloat16, enabled=bins.is_cuda,
                                cache_enabled=False):
                logits, actions = unroll(net, batch, args.burn)
            loss, stats = objective(logits, actions, bins, window)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            total += stats
            n += len(actions)
    loss, move, x, y, buttons, top, near, tp, positive, actual, cosine, moving = total.tolist()
    return dict(nll=loss/n, move_nll=move/n, look_x_nll=x/n, look_y_nll=y/n,
                buttons_nll=buttons/n, look_top1=top/(2*n), look_within_one=near/(2*n),
                fire_precision=tp/max(positive, 1), fire_recall=tp/max(actual, 1),
                move_cosine=cosine/max(moving, 1), decisions=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--input-device", choices=["mouse", "gamepad", "mixed"])
    parser.add_argument("--smoke", action="store_true", help="one match, no validation")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--burn", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch, args.length, args.epochs, args.patience, args.lr) <= 0 or args.burn < 0:
        parser.error("need positive training parameters and nonnegative burn-in")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    spec = arena_env.ArenaEnv({"worlds": 1}).spec
    manifest, train, val = dataset.split(args.data, spec, args.seed, args.smoke, args.input_device)
    train_items, val_items = [list(dataset.chunks(args.data, s, args.length, args.burn))
                              for s in (train, val)]
    net = model.Policy().to(args.device)
    net.v.requires_grad_(False)
    bins = torch.tensor(spec["look_bins"], device=args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "bc.pt"
    best, stale = math.inf, 0
    for i in range(1, args.epochs + 1):
        metrics = epoch(net, train_items, args, bins, manifest["window"], opt, rng)
        schedule.step()
        held = epoch(net, val_items, args, bins, manifest["window"]) if val else None
        print(json.dumps(dict(epoch=i, train=metrics, validation=held)), flush=True)
        if held and held["nll"] >= best:
            stale += 1
            if stale >= args.patience:
                break
            continue
        if held:
            best, stale = held["nll"], 0
        decisions = i * metrics["decisions"]
        training = dict(algorithm="bc", epochs=i, decisions=decisions)
        state = dict(model=net.state_dict(), iteration=i, decisions=decisions, episodes=i*len(train),
                     model_id=f"{args.out.name}-bc-{i}", spec=spec, training=training,
                     config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                     bc=dict(manifest=manifest, epochs=i, validation=held,
                             held_out=[s["id"] for s in val], train=metrics))
        temp = checkpoint.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(checkpoint)
    if args.export:
        from .export import export

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        export(net, args.out / "export", spec, state["model_id"], state["training"])


if __name__ == "__main__":
    main()
