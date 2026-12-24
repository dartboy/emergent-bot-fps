//! The bot's state vector (state layout v2) and decoded vision tensor
//! (observation format v5 → `[10, 96, 96]`), as rebuild.md specifies.
//!
//! Each feature is `clip(raw / divisor, lo, hi)`; non-finite values become 0.
//! `STATE_FEATURES` is the single source of names, units, divisors and clips:
//! the manifest is written from it.

use super::senses::{yaw_axes, Senses, HEARING_SECTORS};
use super::{STATE_SIZE, VISION_SIZE};
use crate::input::INPUT_FLOATS;
use crate::math::{cos, rad_to_deg, sin, wrapf, PI};
use crate::traversal::TraversalKind;
use crate::tuning::Tuning;
use crate::vision::{PLANE_BYTES, SENSOR_SIZE};
use crate::world::{World, DT};

/// What a feature's raw value is divided by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Divisor {
    Const(f64),
    /// A tuning value; the feature is 0 while that value is 0.
    Tuning(&'static str),
    /// The pawn's own maximum health.
    MaxHealth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureSpec {
    pub name: &'static str,
    pub unit: &'static str,
    pub divisor: Divisor,
    pub lo: f64,
    pub hi: f64,
}

const fn f(name: &'static str, unit: &'static str, d: f64, lo: f64, hi: f64) -> FeatureSpec {
    FeatureSpec {
        name,
        unit,
        divisor: Divisor::Const(d),
        lo,
        hi,
    }
}
const fn flag(name: &'static str) -> FeatureSpec {
    f(name, "0/1", 1.0, 0.0, 1.0)
}
const fn tuned(name: &'static str, unit: &'static str, t: &'static str, hi: f64) -> FeatureSpec {
    FeatureSpec {
        name,
        unit,
        divisor: Divisor::Tuning(t),
        lo: 0.0,
        hi,
    }
}

/// State layout v2, in index order.
pub const STATE_FEATURES: [FeatureSpec; STATE_SIZE] = [
    f("velocity_right", "m/s", 10.0, -3.0, 3.0),
    f("velocity_up", "m/s", 10.0, -3.0, 3.0),
    f("velocity_forward", "m/s", 10.0, -3.0, 3.0),
    f("pitch", "rad", PI / 2.0, -1.0, 1.0),
    f("yaw_sin", "", 1.0, -1.0, 1.0),
    f("yaw_cos", "", 1.0, -1.0, 1.0),
    f("look_delta_x", "deg", 54.0, -2.0, 2.0),
    f("look_delta_y", "deg", 54.0, -2.0, 2.0),
    flag("grounded"),
    flag("crouched"),
    flag("sprinting"),
    flag("sliding"),
    flag("colliding"),
    flag("traversal_vault"),
    flag("traversal_mantle"),
    flag("traversal_climb"),
    f("traversal_progress", "fraction", 1.0, 0.0, 1.0),
    tuned("jump_held", "s", "traversal_hold_time", 2.0),
    flag("sprint_airborne"),
    FeatureSpec {
        name: "health",
        unit: "HP",
        divisor: Divisor::MaxHealth,
        lo: 0.0,
        hi: 1.0,
    },
    tuned("mag_fraction", "rounds", "mag_size", 1.0),
    f("mag_count", "rounds", 30.0, 0.0, 4.0),
    tuned("reserve_fraction", "rounds", "reserve_ammo", 1.0),
    f("reserve_count", "rounds", 150.0, 0.0, 4.0),
    f("reload_remaining", "s", 2.0, 0.0, 4.0),
    f("fire_cooldown", "s", 0.1, 0.0, 4.0),
    f("ads", "fraction", 1.0, 0.0, 1.0),
    f("bloom", "deg", 2.5, 0.0, 4.0),
    f("slide_remaining", "s", 1.0, 0.0, 4.0),
    f("slide_cooldown", "s", 1.0, 0.0, 4.0),
    f("obs_dt", "s", 0.05, 0.0, 10.0),
    f("damage_taken", "HP", 100.0, 0.0, 2.0),
    f("damage_dir_sin", "", 1.0, -1.0, 1.0),
    f("damage_dir_cos", "", 1.0, -1.0, 1.0),
    f("hearing_0", "loudness", 1.0, 0.0, 2.0),
    f("hearing_1", "loudness", 1.0, 0.0, 2.0),
    f("hearing_2", "loudness", 1.0, 0.0, 2.0),
    f("hearing_3", "loudness", 1.0, 0.0, 2.0),
    f("hearing_4", "loudness", 1.0, 0.0, 2.0),
    f("hearing_5", "loudness", 1.0, 0.0, 2.0),
    f("hearing_6", "loudness", 1.0, 0.0, 2.0),
    f("hearing_7", "loudness", 1.0, 0.0, 2.0),
    f("prev_move_x", "", 1.0, -1.0, 1.0),
    f("prev_move_y", "", 1.0, -1.0, 1.0),
    f("prev_look_x", "", 1.0, -1.0, 1.0),
    f("prev_look_y", "", 1.0, -1.0, 1.0),
    flag("prev_fire"),
    flag("prev_ads"),
    flag("prev_jump"),
    flag("prev_crouch"),
    flag("prev_sprint"),
    flag("prev_reload"),
    // Right and up, as fractions of max_turn_rate.
    f("requested_yaw", "fraction", 1.0, -1.0, 1.0),
    f("requested_pitch", "fraction", 1.0, -1.0, 1.0),
    f("velocity_yaw", "fraction", 1.0, -1.0, 1.0),
    f("velocity_pitch", "fraction", 1.0, -1.0, 1.0),
    flag("frame_valid"),
    f("frame_age", "s", 0.2, 0.0, 1.0),
    f("frame_delta_yaw", "deg", 180.0, -1.0, 1.0),
    f("frame_delta_pitch", "deg", 180.0, -1.0, 1.0),
    f("frame_ads", "fraction", 1.0, 0.0, 1.0),
    // Last delivered sighting and independently controlled guess.
    flag("marker_valid"),
    flag("marker_kind"),
    flag("marker_checked"),
    f("marker_age", "s", 60.0, 0.0, 1.0),
    f("marker_uncertainty", "m", 10.0, 0.0, 1.0),
    f("marker_bearing_sin", "", 1.0, -1.0, 1.0),
    f("marker_bearing_cos", "", 1.0, -1.0, 1.0),
    f("marker_elevation", "rad", PI / 2.0, -1.0, 1.0),
    f("marker_distance", "m", 100.0, 0.0, 1.0),
    flag("guess_valid"),
    f("guess_age", "s", 60.0, 0.0, 1.0),
    f("guess_bearing_sin", "", 1.0, -1.0, 1.0),
    f("guess_bearing_cos", "", 1.0, -1.0, 1.0),
    f("guess_elevation", "rad", PI / 2.0, -1.0, 1.0),
    f("guess_distance", "m", 100.0, 0.0, 1.0),
];

/// Index of the first hearing sector and of the previous input.
pub const HEARING_AT: usize = 34;
pub const PREV_INPUT_AT: usize = 42;

/// The previous observation, for the history features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrevObs {
    pub tick: u64,
    pub yaw: f64,
    pub pitch: f64,
}

/// Apply one feature's divisor and clip.
pub fn normalize(spec: &FeatureSpec, raw: f64, tuning: &Tuning, max_health: f64) -> f32 {
    let d = match spec.divisor {
        Divisor::Const(d) => d,
        Divisor::Tuning(name) => tuning.get(name).unwrap_or(0.0),
        Divisor::MaxHealth => max_health,
    };
    let v = raw / d;
    if !v.is_finite() || d == 0.0 {
        return 0.0;
    }
    v.clamp(spec.lo, spec.hi) as f32
}

/// Build actor `actor`'s state vector. `prev` is None on the first
/// observation of a life (history features are then zero); `prev_input` is
/// the previous tick's applied input (also zeroed on the first observation).
pub fn build_state(
    world: &World,
    actor: u32,
    senses: &Senses,
    prev: Option<PrevObs>,
    out: &mut [f32; STATE_SIZE],
) {
    let p = world.pawn(actor);
    let t = world.tuning();
    let (right, fwd) = yaw_axes(p.yaw);
    let v = p.body.velocity;
    let mut raw = [0.0f64; STATE_SIZE];
    raw[0] = v.dot(right);
    raw[1] = v.y;
    raw[2] = v.dot(fwd);
    raw[3] = p.pitch;
    raw[4] = sin(p.yaw);
    raw[5] = cos(p.yaw);
    if let Some(q) = prev {
        // Positive right and up, as the look outputs (yaw is positive left).
        raw[6] = -rad_to_deg(wrapf(p.yaw - q.yaw, -PI, PI));
        raw[7] = rad_to_deg(p.pitch - q.pitch);
        raw[30] = (world.tick() - q.tick) as f64 * DT;
    }
    let b = |x: bool| if x { 1.0 } else { 0.0 };
    raw[8] = b(p.is_on_floor());
    raw[9] = b(p.crouch_amount > 0.5);
    raw[10] = b(p.is_sprinting);
    raw[11] = b(p.is_sliding);
    raw[12] = b(p.body.state.wall);
    if let Some(tr) = &p.traversal {
        let k = match tr.kind {
            TraversalKind::Vault => 13,
            TraversalKind::Mantle => 14,
            TraversalKind::Climb => 15,
        };
        raw[k] = 1.0;
        raw[16] = if tr.duration > 0.0 {
            tr.elapsed / tr.duration
        } else {
            1.0
        };
    }
    raw[17] = p.jump_held;
    raw[18] = b(p.sprint_airborne);
    raw[19] = p.health;
    let w = &p.weapon;
    raw[20] = w.mag as f64;
    raw[21] = w.mag as f64;
    raw[22] = w.reserve as f64;
    raw[23] = w.reserve as f64;
    raw[24] = if w.reloading {
        w.reload_t.max(0.0)
    } else {
        0.0
    };
    raw[25] = w.cooldown.max(0.0);
    raw[26] = w.ads_amount;
    raw[27] = w.bloom;
    raw[28] = if p.is_sliding {
        (t.slide_max_time - p.slide_time).max(0.0)
    } else {
        0.0
    };
    raw[29] = p.slide_cooldown;
    raw[31] = senses.damage_since_obs;
    let (ds, dc) = senses.damage_feature(p.yaw);
    raw[32] = ds;
    raw[33] = dc;
    raw[HEARING_AT..HEARING_AT + HEARING_SECTORS].copy_from_slice(&senses.hearing_at(p.yaw));
    if prev.is_some() {
        let a = world.applied_inputs()[actor as usize].to_array();
        for (i, x) in a.iter().enumerate() {
            raw[PREV_INPUT_AT + i] = *x as f64;
        }
    }
    for (i, spec) in STATE_FEATURES.iter().enumerate() {
        out[i] = normalize(spec, raw[i], t, p.max_health);
    }
}

/// Decode observation format v5 planes into the `[10, 96, 96]` vision
/// tensor (channel-major, rows from the top).
pub fn decode_vision(planes: &[u8], out: &mut [f32]) {
    assert!(planes.len() >= 3 * PLANE_BYTES && out.len() >= VISION_SIZE);
    let n = SENSOR_SIZE * SENSOR_SIZE;
    let (a, rest) = planes.split_at(PLANE_BYTES);
    let (bp, c) = rest.split_at(PLANE_BYTES);
    let signed = |x: u8| (x as f32 - 128.0) / 127.0;
    for k in 0..n {
        let o = k * 4;
        out[k] = a[o] as f32 / 255.0;
        out[n + k] = signed(a[o + 1]);
        out[2 * n + k] = signed(a[o + 2]);
        out[3 * n + k] = signed(a[o + 3]);
        out[4 * n + k] = signed(bp[o]);
        out[5 * n + k] = signed(bp[o + 1]);
        out[6 * n + k] = (bp[o + 2] & crate::level::flags::OPPONENT != 0) as u8 as f32;
        out[7 * n + k] = (bp[o + 3]
            & (crate::level::object_class::AMMO | crate::level::object_class::OBJECTIVE))
            as f32;
        out[8 * n + k] = c[o] as f32 / 255.0;
        out[9 * n + k] = c[o + 1] as f32 / 255.0;
    }
}

// The previous input precedes the motor, in `InputState` order.
const _: () = assert!(PREV_INPUT_AT + INPUT_FLOATS == 52);
