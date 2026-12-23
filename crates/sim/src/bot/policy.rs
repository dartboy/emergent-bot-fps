//! Stand-in policies. Both read only what a model reads (the decoded vision
//! tensor and the state vector) and return logits, so they go through the
//! same sampling and scheduling as a model. They are baselines and RL
//! opponents, not good players.

use super::action::{intent_logits, BUTTON_COUNT};
use super::features::HEARING_AT;
use super::senses::HEARING_SECTORS;
use super::{LOGITS_SIZE, STATE_SIZE, VISION_SIZE};
use crate::math::{atan, atan2, deg_to_rad, rad_to_deg, tan};
use crate::rng::Rng;
use crate::vision::{SENSOR_ADS_VFOV_DEG, SENSOR_SIZE, SENSOR_VFOV_DEG};

/// Degrees turned by one decision at look 1.0 with the default 1080°/s held
/// for three ticks. The scripted policy assumes the default turn rate.
const DEG_PER_DECISION: f64 = 54.0;
/// A body spot dimmer than this is ignored.
const SPOT_THRESHOLD: f32 = 0.3;
/// Fire when the aim error is under this many degrees on both axes.
const FIRE_CONE_DEG: f64 = 1.5;
/// Centre-of-view proximity above this (closer than ~4 m) means a wall ahead.
const WALL_AHEAD: f32 = 0.55;

const N: usize = SENSOR_SIZE;
const PLANE: usize = N * N;

/// Turn toward the body spot (the head spot when the body point is hidden
/// behind cover) and fire when a visible part of the opponent is under the
/// crosshair; otherwise turn
/// toward the last hit or the loudest sound, or wander forward and steer
/// away from walls. Reloads when empty, or below half when idle.
pub fn scripted_logits(vision: &[f32], state: &[f32; STATE_SIZE], out: &mut [f32; LOGITS_SIZE]) {
    scripted_logits_guided(vision, state, None, true, out)
}

/// [`scripted_logits`] with a search hint: when wandering (nothing seen,
/// felt or heard), steer toward `hint` (degrees, positive = right) and turn
/// away from walls on the hint's side. The scripted bots get the hint from
/// their search memory (`bot::search`).
pub fn scripted_logits_guided(
    vision: &[f32],
    state: &[f32; STATE_SIZE],
    hint: Option<f64>,
    inertia: bool,
    out: &mut [f32; LOGITS_SIZE],
) {
    assert!(vision.len() >= VISION_SIZE);
    let ads = state[60] as f64;
    let vfov = SENSOR_VFOV_DEG + (SENSOR_ADS_VFOV_DEG - SENSOR_VFOV_DEG) * ads;
    let focal = N as f64 * 0.5 / tan(deg_to_rad(vfov) * 0.5);
    let mag = (state[21] * 30.0).round();
    let reserve = (state[23] * 150.0).round();
    let mag_fraction = state[20];

    // Brightest body spot (first on a tie: top-left to bottom-right); when
    // its centre pixel shows no opponent (cover in the way), the head spot.
    let mask = &vision[6 * PLANE..7 * PLANE];
    let peak = |ch: usize| {
        let (mut best, mut at) = (0.0f32, 0usize);
        for (k, &v) in vision[ch * PLANE..(ch + 1) * PLANE].iter().enumerate() {
            if v > best {
                best = v;
                at = k;
            }
        }
        (best, at)
    };
    let (mut best, mut at) = peak(8);
    if best > SPOT_THRESHOLD && mask[at] < 0.5 {
        let (hb, ha) = peak(9);
        if hb > SPOT_THRESHOLD {
            (best, at) = (hb, ha);
        }
    }
    let mut buttons = [false; BUTTON_COUNT]; // fire, ads, jump, crouch, sprint, reload
    let mut mv = [0.0, 0.0];
    let mut look = [0.0, 0.0];
    if best > SPOT_THRESHOLD {
        let (i, j) = ((at % N) as f64 + 0.5, (at / N) as f64 + 0.5);
        let ax = rad_to_deg(atan((i - N as f64 * 0.5) / focal)) - state[58] as f64 * 180.;
        let ay = rad_to_deg(atan((N as f64 * 0.5 - j) / focal)) - state[59] as f64 * 180.;
        look = [ax / DEG_PER_DECISION, ay / DEG_PER_DECISION];
        buttons[0] =
            mag > 0.0 && mask[at] > 0.5 && ax.abs() < FIRE_CONE_DEG && ay.abs() < FIRE_CONE_DEG;
        buttons[1] = true;
        buttons[5] = mag <= 0.0 && reserve > 0.0;
    } else {
        // Level the view.
        look[1] = -(state[3] as f64 * 90.0) / DEG_PER_DECISION;
        let (ds, dc) = (state[32] as f64, state[33] as f64);
        let loud = (0..HEARING_SECTORS)
            .map(|k| (k, state[HEARING_AT + k]))
            .fold((0, 0.0f32), |b, x| if x.1 > b.1 { x } else { b });
        let turn_to = if ds * ds + dc * dc > 0.01 {
            Some(rad_to_deg(atan2(ds, dc)))
        } else if loud.1 > 0.05 {
            let deg = loud.0 as f64 * 45.0;
            Some(if deg > 180.0 { deg - 360.0 } else { deg })
        } else {
            None
        };
        let centre = proximity_ahead(vision);
        match turn_to {
            Some(deg) if deg.abs() > 10.0 => look[0] = deg / DEG_PER_DECISION,
            _ => {
                let wall = centre > WALL_AHEAD;
                look[0] = match hint {
                    // Facing the last hit or sound. Hold that heading: with
                    // delayed sight its source may not be in the image yet.
                    _ if turn_to.is_some() && !wall => 0.0,
                    Some(h) if wall => 0.17f64.copysign(h),
                    Some(h) => h.clamp(-30.0, 30.0) / DEG_PER_DECISION,
                    None if wall => 0.17,
                    None => 0.0,
                };
                mv = [0.0, 0.9];
                buttons[4] = !wall;
                // Bumping into something while walking: try to get over it.
                buttons[2] = state[12] > 0.5;
            }
        }
        buttons[5] = mag_fraction < 0.5 && reserve > 0.0;
    }
    brake(&mut look, state, inertia);
    intent_logits(mv, look, buttons, out);
}

// Allow for the tick before a decision starts and the distance covered
// braking at 180 deg/s per tick. Avoid full corrections on small errors.
// Without inertia a turn stops at once, so only that tick counts.
pub(super) fn brake(look: &mut [f64; 2], state: &[f32; STATE_SIZE], inertia: bool) {
    let [x, y] = [state[54] as f64, state[55] as f64];
    let speed = if inertia { (x * x + y * y).sqrt() } else { 0.0 };
    for (a, v) in look.iter_mut().zip([x, y]) {
        let coast = v * (1. / 3. + speed);
        *a = (*a - coast) * 0.75;
    }
}

/// Whether the central view shows a wall closer than ~4 m.
pub(super) fn wall_ahead(vision: &[f32]) -> bool {
    proximity_ahead(vision) > WALL_AHEAD
}

/// Mean proximity over the central part of the view.
fn proximity_ahead(vision: &[f32]) -> f32 {
    let mut sum = 0.0;
    let mut count = 0;
    for j in 30..66 {
        for i in 36..60 {
            sum += vision[j * N + i];
            count += 1;
        }
    }
    sum / count as f32
}

/// Uniform logits in [-3, 3) from the random policy's own stream.
pub fn random_logits(rng: &mut Rng, out: &mut [f32; LOGITS_SIZE]) {
    for x in out.iter_mut() {
        *x = rng.randf_range(-3.0, 3.0) as f32;
    }
}
