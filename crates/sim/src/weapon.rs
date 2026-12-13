//! Full-auto hitscan rifle state, ported from `scripts/combat/hitscan_weapon.gd`.
//! The per-tick update lives in `World` because shots query the whole scene.

use crate::math::{clamp, lerp};
use crate::rng::Rng;
use crate::tuning::Tuning;

#[derive(Clone, Debug, PartialEq)]
pub struct Weapon {
    pub mag: i32,
    pub reserve: i32,
    /// 0 = hip, 1 = fully aimed.
    pub ads_amount: f64,
    /// Extra spread in degrees.
    pub bloom: f64,
    pub reloading: bool,
    pub reload_t: f64,
    pub cooldown: f64,
    pub shots_fired: u32,
    pub rng: Rng,
}

impl Weapon {
    pub fn new(t: &Tuning, rng: Rng) -> Self {
        let mut w = Weapon {
            mag: 0,
            reserve: 0,
            ads_amount: 0.0,
            bloom: 0.0,
            reloading: false,
            reload_t: 0.0,
            cooldown: 0.0,
            shots_fired: 0,
            rng,
        };
        w.refill(t);
        w
    }

    pub fn refill(&mut self, t: &Tuning) {
        self.mag = t.mag_size as i32;
        self.reserve = t.reserve_ammo as i32;
        self.reloading = false;
        self.bloom = 0.0;
    }

    /// Current spread cone in degrees.
    pub fn spread(&self, t: &Tuning, horizontal_speed: f64, on_floor: bool) -> f64 {
        let mut spread = lerp(t.hip_spread, t.ads_spread, self.ads_amount);
        let move_t = clamp(horizontal_speed / t.walk_speed.max(0.01), 0.0, 1.0);
        spread += t.move_spread * move_t * (1.0 - 0.7 * self.ads_amount);
        if !on_floor {
            spread += t.air_spread;
        }
        spread + self.bloom
    }

    pub fn reload_progress(&self, t: &Tuning) -> f64 {
        if !self.reloading {
            0.0
        } else {
            1.0 - self.reload_t / t.reload_time.max(0.01)
        }
    }

    pub(crate) fn start_reload(&mut self, t: &Tuning) {
        self.reloading = true;
        self.reload_t = t.reload_time;
    }

    pub(crate) fn finish_reload(&mut self, t: &Tuning) {
        self.reloading = false;
        let need = t.mag_size as i32 - self.mag;
        let take = need.min(self.reserve);
        self.mag += take;
        self.reserve -= take;
    }
}
