//! Feel-tuning parameters.
//! Each world owns its own copy; changes are clamped to the declared range and
//! logged by tick in the world.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamMeta {
    pub name: &'static str,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub category: &'static str,
}

macro_rules! tuning {
    ($( $field:ident : $default:expr, $min:expr, $max:expr, $step:expr, $cat:expr; )*) => {
        /// All tuning values, in declaration order.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Tuning { $( pub $field: f64, )* }

        impl Default for Tuning {
            fn default() -> Self { Tuning { $( $field: $default, )* } }
        }

        /// Name, default, range, step and category for every parameter, in field order.
        pub const PARAMS: &[ParamMeta] = &[
            $( ParamMeta { name: stringify!($field), default: $default, min: $min, max: $max, step: $step, category: $cat }, )*
        ];

        impl Tuning {
            pub fn get(&self, name: &str) -> Option<f64> {
                match name { $( stringify!($field) => Some(self.$field), )* _ => None }
            }
            fn slot(&mut self, name: &str) -> Option<&mut f64> {
                match name { $( stringify!($field) => Some(&mut self.$field), )* _ => None }
            }
            /// Values in `PARAMS` order.
            pub fn values(&self) -> Vec<f64> { vec![ $( self.$field, )* ] }
        }
    };
}

tuning! {
    // Movement
    walk_speed: 5.0, 1.0, 12.0, 0.1, "Movement";
    sprint_speed: 7.5, 2.0, 16.0, 0.1, "Movement";
    crouch_speed: 2.6, 0.5, 8.0, 0.1, "Movement";
    // Crouch + sprint held: a faster crouch walk.
    crouch_sprint_speed: 5.0, 0.5, 10.0, 0.1, "Movement";
    ads_move_mult: 0.6, 0.2, 1.0, 0.05, "Movement";
    ground_accel: 70.0, 5.0, 200.0, 1.0, "Movement";
    ground_decel: 55.0, 5.0, 200.0, 1.0, "Movement";
    air_accel: 14.0, 0.0, 100.0, 0.5, "Movement";
    sprint_forward_threshold: 0.5, 0.0, 1.0, 0.05, "Movement";
    // Jump
    jump_height: 1.1, 0.2, 4.0, 0.05, "Jump";
    jump_peak_time: 0.33, 0.1, 1.0, 0.01, "Jump";
    jump_fall_time: 0.28, 0.1, 1.0, 0.01, "Jump";
    coyote_time: 0.1, 0.0, 0.4, 0.01, "Jump";
    jump_buffer_time: 0.12, 0.0, 0.4, 0.01, "Jump";
    // Crouch / slide
    stand_height: 1.8, 1.2, 2.4, 0.05, "Crouch";
    crouch_height: 1.1, 0.6, 1.6, 0.05, "Crouch";
    crouch_transition_speed: 10.0, 1.0, 30.0, 0.5, "Crouch";
    squish_bulge: 0.25, 0.0, 1.0, 0.05, "Crouch";
    slide_boost: 3.0, 0.0, 10.0, 0.1, "Crouch";
    slide_max_speed: 11.0, 4.0, 20.0, 0.1, "Crouch";
    slide_friction: 7.0, 0.5, 30.0, 0.5, "Crouch";
    slide_min_start_speed: 5.5, 1.0, 12.0, 0.1, "Crouch";
    slide_max_time: 1.0, 0.2, 3.0, 0.05, "Crouch";
    slide_cooldown: 0.4, 0.0, 2.0, 0.05, "Crouch";
    slide_steer: 2.0, 0.0, 20.0, 0.5, "Crouch";
    // Traversal: heights are measured from the feet when jump is pressed (or
    // held), so a jump or a raised floor extends the reach.
    traversal_min_height: 0.35, 0.1, 1.0, 0.05, "Traversal";
    vault_max_height: 1.2, 0.3, 2.0, 0.05, "Traversal";
    vault_max_depth: 0.5, 0.1, 1.5, 0.05, "Traversal";
    mantle_max_height: 1.6, 0.5, 2.5, 0.05, "Traversal";
    climb_max_height: 2.2, 0.5, 3.5, 0.05, "Traversal";
    traversal_reach: 0.6, 0.1, 1.5, 0.05, "Traversal";
    traversal_max_angle: 50.0, 5.0, 89.0, 1.0, "Traversal";
    traversal_hold_time: 0.2, 0.0, 1.0, 0.01, "Traversal";
    traversal_clearance: 0.06, 0.0, 0.5, 0.01, "Traversal";
    vault_time: 0.35, 0.1, 1.5, 0.01, "Traversal";
    mantle_time: 0.45, 0.1, 2.0, 0.01, "Traversal";
    climb_time: 0.8, 0.2, 3.0, 0.01, "Traversal";
    vault_min_exit_speed: 5.0, 0.0, 12.0, 0.1, "Traversal";
    mantle_exit_speed: 5.0, 0.0, 10.0, 0.1, "Traversal";
    // Camera
    max_turn_rate: 1080.0, 180.0, 3600.0, 10.0, "Camera";
    sprint_fov_add: 6.0, 0.0, 20.0, 0.5, "Camera";
    slide_fov_add: 10.0, 0.0, 25.0, 0.5, "Camera";
    ads_fov_mult: 0.72, 0.3, 1.0, 0.01, "Camera";
    fov_lerp_speed: 12.0, 1.0, 40.0, 0.5, "Camera";
    head_bob_amount: 0.035, 0.0, 0.15, 0.005, "Camera";
    head_bob_freq: 1.8, 0.5, 4.0, 0.05, "Camera";
    land_dip_scale: 0.012, 0.0, 0.05, 0.001, "Camera";
    traversal_cam_scale: 1.0, 0.0, 3.0, 0.05, "Camera";
    stick_look_rate: 200.0, 30.0, 600.0, 5.0, "Camera";
    stick_pitch_ratio: 0.7, 0.2, 1.5, 0.05, "Camera";
    // Gun
    fire_rate_rpm: 600.0, 60.0, 1500.0, 10.0, "Gun";
    damage: 20.0, 1.0, 100.0, 1.0, "Gun";
    headshot_mult: 2.0, 1.0, 5.0, 0.1, "Gun";
    mag_size: 30.0, 1.0, 100.0, 1.0, "Gun";
    reserve_ammo: 150.0, 0.0, 999.0, 1.0, "Gun";
    reload_time: 1.8, 0.2, 5.0, 0.05, "Gun";
    range: 200.0, 10.0, 1000.0, 5.0, "Gun";
    ads_time: 0.18, 0.02, 0.6, 0.01, "Gun";
    hip_spread: 1.2, 0.0, 8.0, 0.05, "Gun";
    ads_spread: 0.15, 0.0, 4.0, 0.05, "Gun";
    move_spread: 1.5, 0.0, 8.0, 0.05, "Gun";
    air_spread: 3.0, 0.0, 10.0, 0.1, "Gun";
    bloom_per_shot: 0.25, 0.0, 2.0, 0.01, "Gun";
    bloom_max: 2.5, 0.0, 10.0, 0.1, "Gun";
    bloom_recovery: 6.0, 0.0, 30.0, 0.5, "Gun";
    recoil_pitch: 0.55, 0.0, 4.0, 0.05, "Gun";
    recoil_yaw: 0.25, 0.0, 3.0, 0.05, "Gun";
    recoil_recovery: 9.0, 0.0, 40.0, 0.5, "Gun";
    recoil_return_fraction: 0.6, 0.0, 1.0, 0.05, "Gun";
    ads_recoil_mult: 0.6, 0.0, 1.0, 0.05, "Gun";
    // Aim assist (controller only)
    assist_radius: 0.9, 0.1, 3.0, 0.05, "Aim Assist";
    assist_max_distance: 45.0, 5.0, 150.0, 1.0, "Aim Assist";
    assist_falloff_start: 20.0, 1.0, 150.0, 1.0, "Aim Assist";
    assist_input_gate: 0.05, 0.0, 0.5, 0.01, "Aim Assist";
    assist_slowdown: 0.45, 0.0, 1.0, 0.05, "Aim Assist";
    assist_tracking: 0.65, 0.0, 1.5, 0.05, "Aim Assist";
    assist_magnetism: 2.0, 0.0, 15.0, 0.25, "Aim Assist";
    assist_max_correction: 120.0, 0.0, 720.0, 5.0, "Aim Assist";
    assist_ads_mult: 1.3, 0.0, 3.0, 0.05, "Aim Assist";
    // Health
    player_max_health: 100.0, 1.0, 500.0, 1.0, "Health";
    dummy_max_health: 100.0, 1.0, 1000.0, 1.0, "Health";
    // Players and bots heal once this many seconds pass without damage. A
    // rate of 0 turns healing off. Scripted target dummies never heal.
    health_regen_delay: 4.0, 0.0, 20.0, 0.5, "Health";
    health_regen_rate: 25.0, 0.0, 200.0, 5.0, "Health"; // health per second
    respawn_time: 2.0, 0.0, 10.0, 0.1, "Health";
    dummy_strafe_speed: 3.5, 0.0, 10.0, 0.1, "Health";
    // Pickups
    ammo_pickup_respawn: 10.0, 1.0, 60.0, 0.5, "Pickups";
}

impl Tuning {
    pub fn meta(name: &str) -> Option<&'static ParamMeta> {
        PARAMS.iter().find(|p| p.name == name)
    }

    /// Set a parameter, clamped to its range. Returns the stored value, or
    /// `None` for an unknown name or a non-finite value.
    pub fn set(&mut self, name: &str, value: f64) -> Option<f64> {
        let meta = Self::meta(name)?;
        if !value.is_finite() {
            return None;
        }
        let v = crate::math::clamp(value, meta.min, meta.max);
        *self.slot(name)? = v;
        Some(v)
    }

    /// Tuning as a JSON object (no external dependencies), in `PARAMS` order.
    pub fn to_json(&self) -> String {
        let mut s = String::from("{");
        for (i, (p, v)) in PARAMS.iter().zip(self.values()).enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("\"{}\":{}", p.name, json_f64(v)));
        }
        s.push('}');
        s
    }
}

pub(crate) fn json_f64(v: f64) -> String {
    if v.is_finite() {
        let s = format!("{v:?}");
        s
    } else {
        "null".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_clamp() {
        let mut t = Tuning::default();
        assert_eq!(t.walk_speed, 5.0);
        assert_eq!(PARAMS.len(), t.values().len());
        assert_eq!(t.set("walk_speed", 100.0), Some(12.0));
        assert_eq!(t.get("walk_speed"), Some(12.0));
        assert_eq!(t.set("nope", 1.0), None);
        assert_eq!(t.set("walk_speed", f64::NAN), None);
    }
}
