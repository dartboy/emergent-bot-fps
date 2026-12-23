//! What a bot hears and feels between observations: eight hearing sectors
//! around its yaw and the direction of the last hit. Updated once per tick
//! from the world's events, so it is deterministic and replays exactly.

use crate::math::{atan2, floor, rad_to_deg, Vec3};
use crate::world::{EventKind, World, DT};

pub const HEARING_SECTORS: usize = 8;
/// A full-loudness sector falls to zero over this many seconds.
pub const HEARING_DECAY_TIME: f64 = 0.5;
/// The damage indicator fades from 1 to 0 over this many seconds.
pub const DAMAGE_DIR_TIME: f64 = 1.0;

/// Bot-frame right and forward (yaw only) of a world yaw.
pub fn yaw_axes(yaw: f64) -> (Vec3, Vec3) {
    (
        Vec3::X.rotated_y(yaw),
        Vec3::new(0.0, 0.0, -1.0).rotated_y(yaw),
    )
}

/// Angle (radians) of a horizontal world direction relative to `yaw`,
/// positive to the right, 0 straight ahead. None for a zero direction.
pub fn relative_angle(dir: Vec3, yaw: f64) -> Option<f64> {
    let d = dir.horizontal();
    if d.length_squared() < 1e-12 {
        return None;
    }
    let (right, fwd) = yaw_axes(yaw);
    Some(atan2(d.dot(right), d.dot(fwd)))
}

/// Hearing sector of a relative angle (radians, positive right): sector 0
/// is centred straight ahead, increasing clockwise.
pub fn sector_of(rel: f64) -> usize {
    let deg = rad_to_deg(rel);
    let k = floor((deg + 22.5) / 45.0) as i64;
    k.rem_euclid(HEARING_SECTORS as i64) as usize
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Senses {
    /// Loudness per sector, 0 when quiet.
    pub hearing: [f64; HEARING_SECTORS],
    // Keep world bearings and decay each sound independently.
    sounds: Vec<(f64, f64)>,
    /// Horizontal unit direction from the bot to its last attacker (world).
    damage_dir: Option<Vec3>,
    damage_intensity: f64,
    /// Damage taken since the last observation.
    pub damage_since_obs: f64,
}

impl Senses {
    pub fn reset(&mut self) {
        *self = Senses::default();
    }

    pub fn hearing_at(&self, yaw: f64) -> [f64; HEARING_SECTORS] {
        let mut sectors = [0.0; HEARING_SECTORS];
        for &(bearing, volume) in &self.sounds {
            sectors[sector_of(bearing + yaw)] += volume;
        }
        sectors
    }

    /// Advance one tick for listener `actor`, reading the events of the tick
    /// `world` just stepped.
    pub fn tick(&mut self, world: &World, actor: u32) {
        let fade = DT / HEARING_DECAY_TIME;
        let yaw = world.pawn(actor).yaw;
        self.sounds.retain_mut(|(_, volume)| {
            *volume -= fade;
            *volume > 0.0
        });
        self.damage_intensity = (self.damage_intensity - DT / DAMAGE_DIR_TIME).max(0.0);
        let me = world.pawn(actor);
        for e in world.events() {
            match e.kind {
                EventKind::Sound { kind, at } if e.actor != actor => {
                    let (base, reference) = kind.loudness();
                    let d = (at - me.eye_position()).length() / reference;
                    // A sound exactly at the listener counts as straight ahead.
                    let rel = relative_angle(at - me.position(), me.yaw).unwrap_or(0.0);
                    self.sounds.push((rel - yaw, base / (1.0 + d * d)));
                }
                EventKind::Damaged { amount, from, .. } if e.actor == actor => {
                    self.damage_since_obs += amount;
                    if let Some(f) = from {
                        let d = (f - me.eye_position()).horizontal();
                        if d.length_squared() > 1e-12 {
                            self.damage_dir = Some(d.normalized());
                            self.damage_intensity = 1.0;
                        }
                    }
                }
                _ => {}
            }
        }
        self.hearing = self.hearing_at(yaw);
    }

    /// (I sin θ, I cos θ): θ is the last hit's direction relative to `yaw`
    /// (positive right), I its fading intensity.
    pub fn damage_feature(&self, yaw: f64) -> (f64, f64) {
        match self.damage_dir.and_then(|d| relative_angle(d, yaw)) {
            Some(rel) if self.damage_intensity > 0.0 => (
                self.damage_intensity * crate::math::sin(rel),
                self.damage_intensity * crate::math::cos(rel),
            ),
            _ => (0.0, 0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{deg_to_rad, PI};

    #[test]
    fn sectors_turn_clockwise_from_ahead() {
        assert_eq!(sector_of(0.0), 0);
        assert_eq!(sector_of(deg_to_rad(22.4)), 0);
        assert_eq!(sector_of(deg_to_rad(-22.4)), 0);
        assert_eq!(sector_of(deg_to_rad(45.0)), 1);
        assert_eq!(sector_of(deg_to_rad(90.0)), 2);
        assert_eq!(sector_of(PI), 4);
        assert_eq!(sector_of(-PI), 4);
        assert_eq!(sector_of(deg_to_rad(-90.0)), 6);
        assert_eq!(sector_of(deg_to_rad(-45.0)), 7);
    }

    #[test]
    fn relative_angle_is_positive_right() {
        // Yaw 0 faces -Z; +X is to the right.
        let r = relative_angle(Vec3::X, 0.0).unwrap();
        assert!((r - PI / 2.0).abs() < 1e-12);
        // Turned left 90 degrees (yaw +pi/2) the bot faces -X; -Z is now right.
        let r = relative_angle(Vec3::new(0.0, 0.0, -1.0), PI / 2.0).unwrap();
        assert!((r - PI / 2.0).abs() < 1e-12, "{r}");
        assert!(relative_angle(Vec3::UP, 0.0).is_none());
    }
}
