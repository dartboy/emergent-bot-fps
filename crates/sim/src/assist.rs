//! Controller aim assist, ported from `scripts/input/aim_assist.gd`.
//!
//! Belongs to a human input source, not to the world: it reads the world but
//! never changes it. Its output is `look_assist`, stored apart from intent.
//! `tick` runs once per 60 Hz tick; `frame` runs every rendered frame with the
//! displayed (preview) view angles.

use crate::math::{atan2, clamp, lerp, rad_to_deg, wrapf, Vec3};
use crate::tuning::Tuning;
use crate::world::{World, DT};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AimAssist {
    pub target: Option<u32>,
    prev_angles: (f64, f64),
    have_prev: bool,
    /// deg/s of look needed to follow the target (x right, y up).
    track_rate: (f64, f64),
    pub strength: f64,
    pub in_radius: bool,
}

/// Result of a per-frame assist query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssistFrame {
    /// Multiplier for the stick look rate.
    pub slowdown: f64,
    /// Extra look in deg/s (x right, y up).
    pub correction: (f64, f64),
}

const NONE: AssistFrame = AssistFrame {
    slowdown: 1.0,
    correction: (0.0, 0.0),
};

/// Godot-convention yaw and pitch (degrees) of the direction eye -> p.
fn world_angles(eye: Vec3, p: Vec3) -> (f64, f64) {
    let d = p - eye;
    (
        rad_to_deg(atan2(-d.x, -d.z)),
        rad_to_deg(atan2(d.y, d.horizontal().length())),
    )
}

/// Angular error (degrees, x right, y up) from the view to a point.
fn angular_error(yaw: f64, pitch: f64, eye: Vec3, p: Vec3) -> (f64, f64) {
    let a = world_angles(eye, p);
    (
        -wrapf(a.0 - rad_to_deg(yaw), -180.0, 180.0),
        a.1 - rad_to_deg(pitch),
    )
}

impl AimAssist {
    pub fn reset(&mut self) {
        *self = AimAssist::default();
    }

    /// Choose a target, check line of sight and distance, update tracking.
    pub fn tick(&mut self, world: &World, actor: u32, ads: bool) {
        let t = world.tuning();
        let me = world.pawn(actor);
        let eye = me.eye_position();
        let max_dist = t.assist_max_distance;
        let mut best = None;
        let mut best_err = f64::INFINITY;
        if !me.dead {
            for p in world.pawns() {
                if p.id == actor || p.dead {
                    continue;
                }
                let aim = p.aim_point();
                let d = (aim - eye).length();
                if d > max_dist || d < 0.1 {
                    continue;
                }
                let e = angular_error(me.yaw, me.pitch, eye, aim);
                let ang = (e.0 * e.0 + e.1 * e.1).sqrt();
                let radius_ang = rad_to_deg((t.assist_radius / d).atan());
                if ang > radius_ang || ang >= best_err {
                    continue;
                }
                if !world.line_of_sight(eye, aim) {
                    continue;
                }
                best = Some(p.id);
                best_err = ang;
            }
        }
        if best != self.target {
            self.target = best;
            self.have_prev = false;
            self.track_rate = (0.0, 0.0);
        }
        let Some(target) = self.target else {
            self.strength = 0.0;
            self.in_radius = false;
            return;
        };
        let p2 = world.pawn(target).aim_point();
        let dist = (p2 - eye).length();
        let angles = world_angles(eye, p2);
        if self.have_prev {
            let dyaw = wrapf(angles.0 - self.prev_angles.0, -180.0, 180.0);
            let dpitch = angles.1 - self.prev_angles.1;
            // Turning right decreases yaw, so look.x = -dyaw.
            self.track_rate = (-dyaw / DT, dpitch / DT);
        }
        self.prev_angles = angles;
        self.have_prev = true;
        let fs = t.assist_falloff_start;
        let falloff = if dist > fs {
            1.0 - clamp((dist - fs) / (max_dist - fs).max(0.001), 0.0, 1.0)
        } else {
            1.0
        };
        self.strength = falloff * if ads { t.assist_ads_mult } else { 1.0 };
        self.in_radius = true;
    }

    /// Slowdown and correction for this frame. `yaw`/`pitch` are the displayed
    /// view angles (radians); `stick_mag` is the look stick after deadzone.
    pub fn frame(
        &self,
        world: &World,
        actor: u32,
        yaw: f64,
        pitch: f64,
        stick_mag: f64,
    ) -> AssistFrame {
        let Some(target) = self.target else {
            return NONE;
        };
        if self.strength <= 0.0 || world.pawn(target).dead {
            return NONE;
        }
        let t: &Tuning = world.tuning();
        let s = self.strength;
        let slowdown = lerp(1.0, 1.0 - t.assist_slowdown, clamp(s, 0.0, 1.0));
        if stick_mag < t.assist_input_gate {
            return AssistFrame {
                slowdown,
                correction: (0.0, 0.0),
            };
        }
        let eye = world.pawn(actor).eye_position();
        let err = angular_error(yaw, pitch, eye, world.pawn(target).aim_point());
        let mut c = (
            self.track_rate.0 * t.assist_tracking * s + err.0 * t.assist_magnetism * s,
            self.track_rate.1 * t.assist_tracking * s + err.1 * t.assist_magnetism * s,
        );
        let len = (c.0 * c.0 + c.1 * c.1).sqrt();
        if len > t.assist_max_correction && len > 0.0 {
            let k = t.assist_max_correction / len;
            c = (c.0 * k, c.1 * k);
        }
        AssistFrame {
            slowdown,
            correction: c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ControllerSpec, PawnKind, ScriptMode, WorldConfig};

    #[test]
    fn locks_visible_target_and_pulls_toward_it() {
        let mut w = World::new(WorldConfig {
            populate: false,
            ..Default::default()
        });
        let me = w.add_pawn(
            PawnKind::Player,
            ControllerSpec::External,
            Vec3::new(0.0, 0.05, 6.0),
            0.0,
        );
        let d = w.add_pawn(
            PawnKind::Dummy,
            ControllerSpec::Scripted(ScriptMode::Static),
            Vec3::new(0.3, 0.05, -2.0),
            0.0,
        );
        for _ in 0..5 {
            w.step(&[], &[]);
        }
        let mut a = AimAssist::default();
        a.tick(&w, me, false);
        assert_eq!(a.target, Some(d));
        let f = a.frame(&w, me, w.pawn(me).yaw, w.pawn(me).pitch, 0.5);
        assert!(f.slowdown < 1.0);
        assert!(
            f.correction.0 > 0.0,
            "target is to the right: {:?}",
            f.correction
        );
        // No stick input: slowdown only.
        assert_eq!(
            a.frame(&w, me, w.pawn(me).yaw, w.pawn(me).pitch, 0.0)
                .correction,
            (0.0, 0.0)
        );
    }

    #[test]
    fn walls_block_assist() {
        let mut w = World::new(WorldConfig {
            populate: false,
            ..Default::default()
        });
        // Full-height wall at z = -10 between the two pawns.
        let me = w.add_pawn(
            PawnKind::Player,
            ControllerSpec::External,
            Vec3::new(0.0, 0.05, -5.0),
            0.0,
        );
        w.add_pawn(
            PawnKind::Dummy,
            ControllerSpec::Scripted(ScriptMode::Static),
            Vec3::new(0.0, 0.05, -14.0),
            0.0,
        );
        for _ in 0..5 {
            w.step(&[], &[]);
        }
        let mut a = AimAssist::default();
        a.tick(&w, me, false);
        assert_eq!(a.target, None);
    }
}
