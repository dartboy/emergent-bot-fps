"""The policy network and the action distribution of policy contract v3.

Inputs and outputs follow rebuild.md, "Policy contract v3": vision [B,10,96,96],
state [B,76], a 256-wide GRU memory, logits [B,64]. The value head is for
training only and is not exported.

The distribution must match what Rust samples (`sim::bot::action::sample`,
rebuild.md "Training environment", "Scoring an action"), or PPO's ratios are
wrong. With temperature T:

- move ~ Normal(tanh(mean), (T * exp(clamp(log spread, -5, 0.5)))^2) per axis,
  scored before the unit-disk clamp;
- look x and look y ~ softmax(logits / T);
- each button ~ Bernoulli(sigmoid(logit / T)).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

VISION_SHAPE = (10, 96, 96)
STATE_SIZE = 76
LOGITS_SIZE = 64
HIDDEN_SIZE = 256

MOVE_MEAN = slice(0, 2)
MOVE_SPREAD = slice(2, 4)
LOOK_X = slice(4, 25)
LOOK_Y = slice(25, 46)
BUTTONS = slice(46, 52)
MARKER = slice(52, 64)
LOOK_BINS = 21
LOOK_ZERO_BIN = 10
LOG_SPREAD_MIN, LOG_SPREAD_MAX = -5.0, 0.5
BUTTON_NAMES = ["fire", "ads", "jump", "crouch", "sprint", "reload"]

# Vision decode (rebuild.md, "Vision tensor"): float = byte * scale + offset.
# The trainer stores rollouts as these bytes (a quarter of the memory) and
# decodes them on the GPU; the decode is exact.
_SCALE = [1 / 255] + [1 / 127] * 5 + [1.0, 1.0] + [1 / 255] * 2
_OFFSET = [0.0] + [-128 / 127] * 5 + [0.0, 0.0] + [0.0, 0.0]


def _vision_affine(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    scale = torch.tensor(_SCALE, device=device).view(1, 10, 1, 1)
    offset = torch.tensor(_OFFSET, device=device).view(1, 10, 1, 1)
    return scale, offset


def encode_vision(v: torch.Tensor) -> torch.Tensor:
    """Decoded float vision [B,10,96,96] -> its observation bytes (uint8)."""
    scale, offset = _vision_affine(v.device)
    return torch.round((v - offset) / scale).clamp_(0, 255).to(torch.uint8)


def decode_vision(b: torch.Tensor) -> torch.Tensor:
    """Observation bytes [B,10,96,96] -> float vision, as Rust decodes it."""
    scale, offset = _vision_affine(b.device)
    return b.float() * scale + offset


class Policy(nn.Module):
    """CNN over vision + MLP over state -> GRU(256) -> logits and value."""

    def __init__(self, hidden: int = HIDDEN_SIZE):
        super().__init__()
        c = VISION_SHAPE[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 8, stride=4),  # 96 -> 23
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),  # 23 -> 10
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),  # 10 -> 8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(nn.Linear(STATE_SIZE, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(256 + 128, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.pi = nn.Linear(hidden, LOGITS_SIZE)
        self.v = nn.Linear(hidden, 1)
        self.hidden = hidden
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.orthogonal_(self.v.weight, 1.0)
        with torch.no_grad():
            b = self.pi.bias
            b.zero_()
            # Start with a modest move spread (sigma = e^-0.5 at T = 1), look
            # mostly small turns, and rarely crouch, jump or reload.
            b[MOVE_SPREAD] = -0.5
            bins = torch.arange(LOOK_BINS, dtype=torch.float32)
            b[LOOK_X] = -0.25 * (bins - LOOK_ZERO_BIN).abs()
            b[LOOK_Y] = -0.35 * (bins - LOOK_ZERO_BIN).abs()
            self.pi.weight[MARKER].zero_()
            b[MARKER.start] = math.log(99 * 11)  # 99% Keep at T=1
            b[BUTTONS] = torch.tensor([0.0, -1.5, -2.0, -3.0, 0.0, -3.0])

    def features(self, vision: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.cnn(vision), self.mlp(state)], dim=-1))

    def heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pi(h), self.v(h).squeeze(-1)

    def step(self, vision, state, h):
        """One decision: (logits, value, new hidden). `h` is already zeroed on a new life."""
        h = self.gru(self.features(vision, state), h)
        logits, value = self.heads(h)
        return logits, value, h


def gru_step(cell: nn.GRUCell, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """`nn.GRUCell` written out in plain ops, for a portable ONNX graph."""
    gi = F.linear(x, cell.weight_ih, cell.bias_ih)
    gh = F.linear(h, cell.weight_hh, cell.bias_hh)
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    return (1 - z) * n + z * h


class ExportPolicy(nn.Module):
    """The exported graph: (vision, state, hidden_in) -> (logits, hidden_out)."""

    def __init__(self, net: Policy):
        super().__init__()
        self.net = net

    def forward(self, vision, state, hidden_in):
        h = gru_step(self.net.gru, self.net.features(vision, state), hidden_in)
        return self.net.pi(h), h


_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def score(
    logits: torch.Tensor,
    move: torch.Tensor,
    look: torch.Tensor,
    buttons: torch.Tensor,
    marker: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probability of the sampled actions and the distribution's entropy.

    move float [B,2] (before the clamp), look int64 [B,2] bins, buttons float
    [B,6] 0/1. Returns (log_prob [B], entropy [B]).
    """
    t = temperature
    mean = torch.tanh(logits[:, MOVE_MEAN])
    log_std = logits[:, MOVE_SPREAD].clamp(LOG_SPREAD_MIN, LOG_SPREAD_MAX) + math.log(t)
    z = (move - mean) * torch.exp(-log_std)
    lp = (-0.5 * z * z - log_std - _LOG_SQRT_2PI).sum(-1)
    ent = (0.5 + _LOG_SQRT_2PI + log_std).sum(-1)

    for sl, axis in ((LOOK_X, 0), (LOOK_Y, 1)):
        lsm = F.log_softmax(logits[:, sl] / t, dim=-1)
        lp = lp + lsm.gather(1, look[:, axis : axis + 1]).squeeze(1)
        ent = ent - (lsm.exp() * lsm).sum(-1)

    b = logits[:, BUTTONS] / t
    on, off = F.logsigmoid(b), F.logsigmoid(-b)
    lp = lp + (buttons * on + (1 - buttons) * off).sum(-1)
    p = torch.sigmoid(b)
    ent = ent - (p * on + (1 - p) * off).sum(-1)
    # Score the sampled guess, but never encourage random changes via entropy.
    guess = F.log_softmax(logits[:, MARKER] / t, dim=-1)
    lp = lp + guess.gather(1, marker[:, None]).squeeze(1)
    return lp, ent
