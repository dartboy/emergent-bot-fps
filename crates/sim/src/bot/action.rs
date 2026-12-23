//! Action layout v2: turning a policy's logits into the ten-float command.
//!
//! | Index | Output | Decode |
//! | 0–1 | move mean (strafe, forward) | tanh |
//! | 2–3 | move log spread | exp(clamp(x, −5, 0.5)) |
//! | 4–24 | look x bins | `LOOK_BINS`, positive right |
//! | 25–45 | look y bins | `LOOK_BINS`, positive up |
//! | 46–51 | fire, ads, jump, crouch, sprint, reload | held press |
//!
//! | 52-63 | guess marker | single categorical, sampled last |
//! Sampling uses the actor's own seeded stream and a temperature; at
//! temperature 0 nothing is drawn. The draw order is fixed so a decision is
//! reproducible from the stream state.

use super::LOGITS_SIZE;
use crate::input::INPUT_FLOATS;
use crate::math::{cos, exp, ln, sin, tanh, TAU};
use crate::rng::Rng;

pub const MOVE_MEAN_AT: usize = 0;
pub const MOVE_SPREAD_AT: usize = 2;
pub const LOOK_X_AT: usize = 4;
pub const LOOK_Y_AT: usize = 25;
pub const BUTTONS_AT: usize = 46;
pub const LOOK_BIN_COUNT: usize = 21;
pub const MARKER_AT: usize = 52;
pub const MARKER_CHOICES: [&str; 12] = [
    "keep",
    "forward_1",
    "back_1",
    "left_1",
    "right_1",
    "forward_4",
    "back_4",
    "left_4",
    "right_4",
    "place",
    "reset",
    "clear",
];
pub const BUTTON_COUNT: usize = 6;
/// Clamp of the move log spread.
pub const LOG_SPREAD_MIN: f64 = -5.0;
pub const LOG_SPREAD_MAX: f64 = 0.5;

/// Look bins (both axes), desired rate as a fraction of `max_turn_rate` per tick.
pub const LOOK_BINS: [f64; LOOK_BIN_COUNT] = [
    -1.0, -0.55, -0.3, -0.17, -0.09, -0.05, -0.03, -0.017, -0.01, -0.005, 0.0, 0.005, 0.01, 0.017,
    0.03, 0.05, 0.09, 0.17, 0.3, 0.55, 1.0,
];
/// Index of the zero bin.
pub const LOOK_ZERO_BIN: usize = 10;

/// The bin whose value is nearest `v` (lower index on a tie).
pub fn nearest_look_bin(v: f64) -> usize {
    let mut best = LOOK_ZERO_BIN;
    for (i, b) in LOOK_BINS.iter().enumerate() {
        if (b - v).abs() < (LOOK_BINS[best] - v).abs() {
            best = i;
        }
    }
    best
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + exp(-x))
}

/// Pick a bin: argmax at temperature 0, otherwise one uniform draw against
/// softmax(logits / T).
fn pick_bin(logits: &[f64], temperature: f64, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
        let mut best = 0;
        for (i, &x) in logits.iter().enumerate() {
            if x > logits[best] {
                best = i;
            }
        }
        return best;
    }
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = logits.iter().map(|&x| exp((x - m) / temperature)).collect();
    let total: f64 = w.iter().sum();
    let u = rng.randf() * total;
    let mut acc = 0.0;
    for (i, &x) in w.iter().enumerate() {
        acc += x;
        if u < acc {
            return i;
        }
    }
    w.len() - 1
}

/// One sampled action: what the draws chose, before it becomes a command.
/// A trainer needs this to score the action it took (PPO log-probabilities):
///
/// - move: `move_raw` ~ Normal(tanh(mean), (T · exp(clamp(log spread)))²)
///   per axis, *before* the unit-disk clamp (the clamp is not invertible);
/// - look: bin index ~ softmax(logits / T) per axis;
/// - buttons: press ~ Bernoulli(sigmoid(logit / T)).
///
/// At T = 0 the move is the mean, bins are the argmax and buttons are
/// `logit > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampled {
    pub move_raw: [f64; 2],
    pub look_bins: [u8; 2],
    pub marker: u8,
    pub buttons: [bool; BUTTON_COUNT],
}

impl Sampled {
    /// The ten-float command (`InputState` order).
    pub fn command(&self) -> [f32; INPUT_FLOATS] {
        let mut mv = self.move_raw;
        let len = (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();
        if len > 1.0 {
            mv[0] /= len;
            mv[1] /= len;
        }
        let mut out = [0.0f32; INPUT_FLOATS];
        out[0] = mv[0] as f32;
        out[1] = mv[1] as f32;
        out[2] = LOOK_BINS[self.look_bins[0] as usize] as f32;
        out[3] = LOOK_BINS[self.look_bins[1] as usize] as f32;
        for (k, &b) in self.buttons.iter().enumerate() {
            out[4 + k] = b as u8 as f32;
        }
        out
    }
}

/// Sample `logits` (see [`Sampled`]). None when any logit is non-finite:
/// the decision is dropped.
pub fn sample(logits: &[f32], temperature: f64, rng: &mut Rng) -> Option<Sampled> {
    assert!(logits.len() >= LOGITS_SIZE);
    if logits[..LOGITS_SIZE].iter().any(|x| !x.is_finite()) {
        return None;
    }
    let l = |i: usize| logits[i] as f64;
    let t = temperature.max(0.0);

    // Move: mean, plus spread noise when sampling (one Box-Muller pair).
    let mut mv = [tanh(l(MOVE_MEAN_AT)), tanh(l(MOVE_MEAN_AT + 1))];
    if t > 0.0 {
        let u1 = rng.randf();
        let u2 = rng.randf();
        let r = (-2.0 * ln(1.0 - u1)).sqrt();
        let eps = [r * cos(TAU * u2), r * sin(TAU * u2)];
        for k in 0..2 {
            let spread = exp(l(MOVE_SPREAD_AT + k).clamp(LOG_SPREAD_MIN, LOG_SPREAD_MAX));
            mv[k] += t * spread * eps[k];
        }
    }

    // Look: one bin per axis.
    let bins = |at: usize| -> Vec<f64> { (at..at + LOOK_BIN_COUNT).map(l).collect() };
    let lx = pick_bin(&bins(LOOK_X_AT), t, rng) as u8;
    let ly = pick_bin(&bins(LOOK_Y_AT), t, rng) as u8;

    // Buttons, held.
    let mut buttons = [false; BUTTON_COUNT];
    for (k, b) in buttons.iter_mut().enumerate() {
        let x = l(BUTTONS_AT + k);
        *b = if t <= 0.0 {
            x > 0.0
        } else {
            rng.randf() < sigmoid(x / t)
        };
    }
    let marker = std::array::from_fn::<_, 12, _>(|i| l(MARKER_AT + i));
    Some(Sampled {
        marker: pick_bin(&marker, t, rng) as u8,
        move_raw: mv,
        look_bins: [lx, ly],
        buttons,
    })
}

/// Decode and sample `logits` into the ten-float command (`InputState`
/// order). None when any logit is non-finite: the decision is dropped.
pub fn decode(logits: &[f32], temperature: f64, rng: &mut Rng) -> Option<[f32; INPUT_FLOATS]> {
    sample(logits, temperature, rng).map(|s| s.command())
}

/// Logits that decode, at temperature 0, to exactly this intent: move mean
/// via atanh (|move| below 1), the nearest look bins and pressed buttons.
/// Used by the scripted policy and tests.
pub fn intent_logits(
    move_xy: [f64; 2],
    look_xy: [f64; 2],
    buttons: [bool; BUTTON_COUNT],
    out: &mut [f32; LOGITS_SIZE],
) {
    out.fill(0.0);
    out[MARKER_AT] = 7.0;
    for k in 0..2 {
        let m = move_xy[k].clamp(-0.999, 0.999);
        out[MOVE_MEAN_AT + k] = (0.5 * ln((1.0 + m) / (1.0 - m))) as f32;
        out[MOVE_SPREAD_AT + k] = LOG_SPREAD_MIN as f32;
    }
    out[LOOK_X_AT + nearest_look_bin(look_xy[0])] = 8.0;
    out[LOOK_Y_AT + nearest_look_bin(look_xy[1])] = 8.0;
    for (k, &b) in buttons.iter().enumerate() {
        out[BUTTONS_AT + k] = if b { 6.0 } else { -6.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::StreamKind;

    #[test]
    fn bins_are_symmetric_and_sorted() {
        for i in 0..LOOK_BIN_COUNT {
            assert_eq!(LOOK_BINS[i], -LOOK_BINS[LOOK_BIN_COUNT - 1 - i]);
        }
        assert!(LOOK_BINS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(LOOK_BINS[LOOK_ZERO_BIN], 0.0);
        assert_eq!(nearest_look_bin(0.0), LOOK_ZERO_BIN);
        assert_eq!(nearest_look_bin(0.29), 18);
        assert_eq!(nearest_look_bin(-5.0), 0);
    }

    #[test]
    fn temperature_zero_is_the_intent_and_draws_nothing() {
        let mut l = [0f32; LOGITS_SIZE];
        intent_logits(
            [0.3, -0.6],
            [0.17, -0.01],
            [true, false, true, false, false, true],
            &mut l,
        );
        let mut rng = Rng::stream(1, StreamKind::Policy, 0);
        let before = rng.clone();
        let c = decode(&l, 0.0, &mut rng).unwrap();
        assert_eq!(rng, before, "no draws at temperature 0");
        assert!(
            (c[0] - 0.3).abs() < 1e-5 && (c[1] + 0.6).abs() < 1e-5,
            "{c:?}"
        );
        assert_eq!(c[2], 0.17);
        assert_eq!(c[3], -0.01);
        assert_eq!(&c[4..], &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn sampling_is_seeded_and_bounded() {
        let l = [0.7f32; LOGITS_SIZE];
        let run = || {
            let mut rng = Rng::stream(9, StreamKind::Policy, 3);
            (0..200)
                .map(|_| decode(&l, 1.0, &mut rng).unwrap())
                .collect::<Vec<_>>()
        };
        let a = run();
        assert_eq!(a, run());
        for c in &a {
            assert!(c[0] * c[0] + c[1] * c[1] <= 1.0 + 1e-6);
            assert!(
                LOOK_BINS.contains(&(c[2] as f64)) || LOOK_BINS.iter().any(|b| *b as f32 == c[2])
            );
            assert!(c[4..].iter().all(|&b| b == 0.0 || b == 1.0));
        }
        // Uniform look logits spread over many bins.
        let distinct: std::collections::BTreeSet<_> = a.iter().map(|c| c[2].to_bits()).collect();
        assert!(distinct.len() > 10);
    }

    #[test]
    fn non_finite_logits_are_rejected() {
        let mut l = [0f32; LOGITS_SIZE];
        l[30] = f32::NAN;
        let mut rng = Rng::stream(1, StreamKind::Policy, 0);
        assert!(decode(&l, 1.0, &mut rng).is_none());
    }
}
