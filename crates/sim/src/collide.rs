//! Shape queries against the static level and other pawns, modelled on
//! Godot's Jolt `body_test_motion`: partial recovery from contacts within the
//! margin, a swept cast, then contact collection at the end position.

use crate::geom::{capsule_capsule, capsule_obb, Separation};
use crate::level::Obb;
use crate::math::Vec3;

/// Jolt `motion_queries/recovery_iterations`.
pub const RECOVERY_ITERATIONS: usize = 4;
/// Jolt `motion_queries/recovery_amount`.
pub const RECOVERY_AMOUNT: f64 = 0.4;
/// The cast stops when the gap falls below this.
const CAST_TOLERANCE: f64 = 1e-7;
const CAST_MAX_ITERATIONS: usize = 64;
pub const MAX_CONTACTS: usize = 8;

/// Upright capsule with its origin at the feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    pub radius: f64,
    pub height: f64,
}

impl Capsule {
    #[inline]
    pub fn segment(&self, feet: Vec3) -> (Vec3, Vec3) {
        let h = self.height.max(2.0 * self.radius);
        (
            feet + Vec3::UP * self.radius,
            feet + Vec3::UP * (h - self.radius),
        )
    }
}

/// Another pawn's movement capsule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PawnCollider {
    pub actor: u32,
    pub feet: Vec3,
    pub shape: Capsule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColliderRef {
    Static(u32),
    Pawn(u32),
}

/// Everything a moving pawn can collide with (itself excluded).
pub struct Scene<'a> {
    pub boxes: &'a [Obb],
    pub pawns: &'a [PawnCollider],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionCollision {
    pub normal: Vec3,
    pub position: Vec3,
    /// margin - distance; larger is deeper.
    pub depth: f64,
    pub collider: ColliderRef,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MotionResult {
    pub collided: bool,
    pub travel: Vec3,
    pub remainder: Vec3,
    pub safe_fraction: f64,
    pub unsafe_fraction: f64,
    pub collisions: Vec<MotionCollision>,
}

impl Scene<'_> {
    #[inline]
    fn count(&self) -> usize {
        self.boxes.len() + self.pawns.len()
    }

    #[inline]
    fn separation(&self, k: usize, shape: Capsule, feet: Vec3) -> (Separation, ColliderRef) {
        let (a, b) = shape.segment(feet);
        if k < self.boxes.len() {
            let o = &self.boxes[k];
            (
                capsule_obb(a, b, shape.radius, o),
                ColliderRef::Static(o.id),
            )
        } else {
            let p = &self.pawns[k - self.boxes.len()];
            let (c, d) = p.shape.segment(p.feet);
            (
                capsule_capsule(a, b, shape.radius, c, d, p.shape.radius),
                ColliderRef::Pawn(p.actor),
            )
        }
    }

    /// True when the capsule overlaps anything.
    pub fn intersects(&self, shape: Capsule, feet: Vec3) -> bool {
        (0..self.count()).any(|k| self.separation(k, shape, feet).0.distance < 0.0)
    }

    /// Godot `body_test_motion` with `recovery_as_collision = true`.
    pub fn test_motion(
        &self,
        shape: Capsule,
        from: Vec3,
        motion: Vec3,
        margin: f64,
        max_collisions: usize,
    ) -> MotionResult {
        // 1. Recovery: push out of every contact closer than the margin, 40% per iteration.
        let mut pos = from;
        let mut recovery = Vec3::ZERO;
        let mut recovered = false;
        for _ in 0..RECOVERY_ITERATIONS {
            let mut any = false;
            let mut step = Vec3::ZERO;
            for k in 0..self.count() {
                let (s, _) = self.separation(k, shape, pos);
                if s.distance < margin {
                    any = true;
                    let pen = (margin - s.distance) - s.normal.dot(step);
                    if pen > 0.0 {
                        step += s.normal * (pen * RECOVERY_AMOUNT);
                    }
                }
            }
            if !any {
                break;
            }
            recovered = true;
            if step == Vec3::ZERO {
                break;
            }
            recovery += step;
            pos += step;
        }

        // 2. Cast along the motion.
        let mut safe = 1.0;
        let mut hit = false;
        if motion != Vec3::ZERO {
            for k in 0..self.count() {
                if let Some(t) = self.time_of_impact(k, shape, pos, motion) {
                    if t < safe {
                        safe = t;
                    }
                    hit = true;
                }
            }
        }
        let unsafe_fraction = safe;

        // 3. Contacts at the end position.
        let mut collisions = Vec::new();
        if hit || recovered {
            let end = pos + motion * unsafe_fraction;
            for k in 0..self.count() {
                let (s, collider) = self.separation(k, shape, end);
                if s.distance < margin {
                    collisions.push(MotionCollision {
                        normal: s.normal,
                        position: s.point,
                        depth: margin - s.distance,
                        collider,
                    });
                }
            }
            // Deepest first; the sort is stable, so ties keep collider order.
            collisions.sort_by(|a, b| {
                b.depth
                    .partial_cmp(&a.depth)
                    .unwrap_or(core::cmp::Ordering::Equal)
            });
            collisions.truncate(max_collisions.min(MAX_CONTACTS));
        }
        let collided = !collisions.is_empty();
        if collided {
            MotionResult {
                collided,
                travel: recovery + motion * safe,
                remainder: motion - motion * safe,
                safe_fraction: safe,
                unsafe_fraction,
                collisions,
            }
        } else {
            MotionResult {
                collided,
                travel: recovery + motion,
                remainder: Vec3::ZERO,
                safe_fraction: 1.0,
                unsafe_fraction: 1.0,
                collisions,
            }
        }
    }

    /// First fraction of `motion` at which the shapes touch. Distance between
    /// convex shapes is convex in translation, so Newton steps taken from the
    /// left never pass the first root.
    fn time_of_impact(&self, k: usize, shape: Capsule, from: Vec3, motion: Vec3) -> Option<f64> {
        let mut t = 0.0;
        let (mut s, _) = self.separation(k, shape, from);
        for _ in 0..CAST_MAX_ITERATIONS {
            let rate = -s.normal.dot(motion);
            if s.distance <= CAST_TOLERANCE {
                return if t == 0.0 && rate <= 0.0 {
                    None
                } else {
                    Some(t)
                };
            }
            if rate <= 1e-15 {
                return None;
            }
            t += s.distance / rate;
            if t >= 1.0 {
                return None;
            }
            s = self.separation(k, shape, from + motion * t).0;
        }
        Some(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::Level;

    const SHAPE: Capsule = Capsule {
        radius: 0.4,
        height: 1.8,
    };

    #[test]
    fn falling_capsule_lands_on_floor() {
        let level = Level::arena();
        let scene = Scene {
            boxes: &level.boxes,
            pawns: &[],
        };
        let r = scene.test_motion(
            SHAPE,
            Vec3::new(0.0, 0.05, 14.0),
            Vec3::new(0.0, -0.1, 0.0),
            0.001,
            6,
        );
        assert!(r.collided);
        assert!((r.travel.y + 0.05).abs() < 1e-6, "{:?}", r.travel);
        assert!((r.collisions[0].normal - Vec3::UP).length() < 1e-9);
    }

    #[test]
    fn walking_on_floor_keeps_contact_without_hit() {
        let level = Level::arena();
        let scene = Scene {
            boxes: &level.boxes,
            pawns: &[],
        };
        let r = scene.test_motion(
            SHAPE,
            Vec3::new(0.0, 0.0009, 14.0),
            Vec3::new(0.0, 0.0, -0.08),
            0.001,
            6,
        );
        assert!(r.collided, "floor contact within margin counts as recovery");
        assert_eq!(r.safe_fraction, 1.0);
    }

    #[test]
    fn wall_stops_motion() {
        let level = Level::arena();
        let scene = Scene {
            boxes: &level.boxes,
            pawns: &[],
        };
        // Crate front face at z = -5.4; capsule radius 0.4.
        let r = scene.test_motion(
            SHAPE,
            Vec3::new(6.0, 0.0009, -4.95),
            Vec3::new(0.0, 0.0, -0.08),
            0.001,
            6,
        );
        assert!(r.collided);
        let end = Vec3::new(6.0, 0.0009, -4.95) + r.travel;
        assert!((end.z + 5.0).abs() < 1e-4, "{end:?}");
        assert!(r
            .collisions
            .iter()
            .any(|c| (c.normal - Vec3::Z).length() < 1e-9));
    }
}
