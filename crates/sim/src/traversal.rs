//! Procedural traversal: vault, mantle and climb share the jump input.
//!
//! Detection is geometry-driven. On a trigger the pawn casts rays forward to
//! find a near-vertical face, down from above it to find the top surface, and
//! along the top to measure its depth. Height is measured from the pawn's
//! current feet, so a jump or a raised floor extends the reach. The result is
//! classified as a vault (thin and low, with room beyond), a mantle (a ledge
//! with room to stand) or a climb (a taller ledge within reach), or nothing,
//! in which case the jump is an ordinary jump.
//!
//! A traversal replaces normal movement physics: the capsule follows a fixed
//! path from the start to the destination, checked for collisions when it is
//! planned and again on every tick it runs.

use crate::body::floor_max_angle;
use crate::collide::{Capsule, Scene};
use crate::geom::ray_obb;
use crate::level::Obb;
use crate::math::{clamp, cos, deg_to_rad, lerp, Vec3};
use crate::pawn::RADIUS;
use crate::tuning::Tuning;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TraversalKind {
    Vault = 0,
    Mantle = 1,
    Climb = 2,
}

impl TraversalKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TraversalKind::Vault => "vault",
            TraversalKind::Mantle => "mantle",
            TraversalKind::Climb => "climb",
        }
    }

    /// Fraction of the move spent rising to the apex (and closing to the
    /// face); the rest crosses onto or over the top.
    fn rise(self) -> f64 {
        match self {
            TraversalKind::Vault => 0.45,
            TraversalKind::Mantle => 0.6,
            TraversalKind::Climb => 0.72,
        }
    }
}

/// How far inside the near face the top surface is probed.
const EDGE_INSET: f64 = 0.1;
/// Seconds of forward motion added to the reach.
const LOOKAHEAD: f64 = 0.1;
/// Steps of the depth march along the top.
const DEPTH_STEP: f64 = 0.1;
/// Sideways slack for the collision checks along the path, so the capsule
/// may brush the face it rises along.
const PATH_SKIN: f64 = 0.03;
/// Feet clearance above the destination surface at the end of a mantle.
const END_LIFT: f64 = 0.02;
/// Path samples checked when a traversal is planned.
const PATH_SAMPLES: usize = 16;
/// Forward probe heights above the feet.
const PROBE_HEIGHTS: [f64; 7] = [0.15, 0.45, 0.8, 1.15, 1.5, 1.85, 2.2];

/// A traversal in progress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Traversal {
    pub kind: TraversalKind,
    pub start: Vec3,
    /// Where the rise ends: at the apex, just short of the face.
    pub waypoint: Vec3,
    pub end: Vec3,
    /// Feet height at the top of the path.
    pub apex_y: f64,
    /// Horizontal unit direction into the obstacle.
    pub dir: Vec3,
    /// Obstacle top height above the start feet.
    pub height: f64,
    pub elapsed: f64,
    pub duration: f64,
    /// Capsule height for the move (crouch height when only a crouch fits
    /// at the destination).
    pub capsule_height: f64,
    /// Horizontal speed carried out of a vault.
    pub exit_speed: f64,
}

impl Traversal {
    /// Feet position at progress `u` in `[0, 1]`.
    ///
    /// The rise eases out vertically while closing linearly on the
    /// waypoint, so the capsule never reaches the face below the apex. The
    /// crossing is linear for a vault (constant speed) and eased for a
    /// mantle or climb.
    pub fn point(&self, u: f64) -> Vec3 {
        let u = clamp(u, 0.0, 1.0);
        let rise = self.kind.rise();
        if u < rise {
            let k = u / rise;
            let y = lerp(self.start.y, self.apex_y, 1.0 - (1.0 - k) * (1.0 - k));
            let h = self.start.lerp(self.waypoint, k);
            Vec3::new(h.x, y, h.z)
        } else {
            let k = (u - rise) / (1.0 - rise);
            let e = match self.kind {
                TraversalKind::Vault => k,
                _ => k * k * (3.0 - 2.0 * k),
            };
            let h = self.waypoint.lerp(self.end, e);
            Vec3::new(h.x, lerp(self.apex_y, self.end.y, k), h.z)
        }
    }

    pub fn progress(&self) -> f64 {
        clamp(self.elapsed / self.duration.max(1e-6), 0.0, 1.0)
    }

    /// The narrowed capsule the path is checked with.
    pub fn check_shape(&self) -> Capsule {
        Capsule {
            radius: RADIUS - PATH_SKIN,
            height: self.capsule_height,
        }
    }
}

/// Nearest static hit along a ray: distance, normal and box index.
fn cast(boxes: &[Obb], o: Vec3, dir: Vec3, max_t: f64) -> Option<(f64, Vec3, usize)> {
    let mut best: Option<(f64, Vec3, usize)> = None;
    for (i, b) in boxes.iter().enumerate() {
        if let Some(h) = ray_obb(o, dir, max_t, b) {
            if best.is_none_or(|(t, _, _)| h.t < t) {
                best = Some((h.t, h.normal, i));
            }
        }
    }
    best
}

fn inside_any(boxes: &[Obb], p: Vec3) -> bool {
    boxes.iter().any(|b| {
        let l = b.to_local(p);
        l.x.abs() <= b.half.x && l.y.abs() <= b.half.y && l.z.abs() <= b.half.z
    })
}

/// The pawn's situation when traversal is tried.
pub struct Probe {
    pub feet: Vec3,
    /// Current capsule height.
    pub height: f64,
    /// Horizontal unit facing (yaw only).
    pub forward: Vec3,
    pub velocity: Vec3,
    pub crouch_height: f64,
    pub stand_height: f64,
}

/// Find a traversal for a pawn at `p`, or `None` for an ordinary jump.
pub fn detect(p: &Probe, scene: &Scene, t: &Tuning) -> Option<Traversal> {
    let boxes = scene.boxes;
    let up = Vec3::UP;

    // 1. Forward: the nearest near-vertical face within reach, which grows
    // with forward speed so a running press is not a tick late.
    let reach =
        RADIUS + t.traversal_reach + p.velocity.horizontal().dot(p.forward).max(0.0) * LOOKAHEAD;
    let mut face: Option<(f64, Vec3, usize)> = None;
    for &h in PROBE_HEIGHTS.iter() {
        if h > t.climb_max_height {
            break;
        }
        if let Some(hit) = cast(boxes, p.feet + up * h, p.forward, reach) {
            if hit.1.y.abs() < 0.3 && face.is_none_or(|f| hit.0 < f.0) {
                face = Some(hit);
            }
        }
    }
    let (face_t, n, face_box) = face?;
    if boxes[face_box].no_mantle {
        return None;
    }
    let dir = Vec3::new(-n.x, 0.0, -n.z).normalized();
    let facing = p.forward.dot(dir);
    if facing < cos(deg_to_rad(t.traversal_max_angle)) {
        return None;
    }
    // The face's foot, straight ahead of the feet along `dir`.
    let base = p.feet + dir * (face_t * facing);

    // 2. Down: the top surface just inside the edge. A probe that starts
    // inside geometry means the obstacle is taller than the reach.
    let top_from = t.climb_max_height + 0.05;
    let o = base + dir * EDGE_INSET + up * top_from;
    if inside_any(boxes, o) {
        return None;
    }
    let (down_t, top_n, top_box) = cast(boxes, o, -up, top_from)?;
    if boxes[top_box].no_mantle {
        return None;
    }
    let top_y = o.y - down_t;
    let height = top_y - p.feet.y;
    if height < t.traversal_min_height || height > t.climb_max_height {
        return None;
    }
    let walkable = top_n.y >= cos(floor_max_angle());

    // 3. Depth: march along the top until it drops away, then measure the
    // far face exactly with a ray cast back toward the pawn.
    let mut depth = None;
    let mut s = EDGE_INSET + DEPTH_STEP;
    while s <= t.vault_max_depth + 0.3 {
        let q = base + dir * s + up * (height + 0.3);
        if inside_any(boxes, q) {
            break;
        }
        let low = cast(boxes, q, -up, 0.55).is_none_or(|h| q.y - h.0 < top_y - 0.2);
        if low {
            let back = base + dir * s + up * (height - 0.05);
            depth = Some(match cast(boxes, back, -dir, s) {
                Some((bt, _, _)) => s - bt,
                None => s,
            });
            break;
        }
        s += DEPTH_STEP;
    }

    let speed_in = p.velocity.horizontal().dot(dir).max(0.0);
    // The rise closes to just short of the face (or stays put when already
    // there); `face_t * facing` is the feet's distance to the face.
    let close = (face_t * facing - RADIUS - 0.02).max(0.0);
    let waypoint_at = |apex_y: f64| {
        let w = p.feet + dir * close;
        Vec3::new(w.x, apex_y, w.z)
    };

    // 4a. Vault: thin and low, crossing at the top and dropping beyond.
    if let Some(d) = depth {
        if d <= t.vault_max_depth && height <= t.vault_max_height {
            let apex_y = top_y + t.traversal_clearance;
            let end = base + dir * (d + RADIUS + 0.1);
            let plan = Traversal {
                kind: TraversalKind::Vault,
                start: p.feet,
                waypoint: waypoint_at(apex_y),
                end: Vec3::new(end.x, apex_y, end.z),
                apex_y,
                dir,
                height,
                elapsed: 0.0,
                duration: t.vault_time,
                capsule_height: p.height,
                exit_speed: speed_in.max(t.vault_min_exit_speed),
            };
            if path_clear(&plan, scene) {
                return Some(plan);
            }
        }
    }

    // 4b. Mantle or climb: room to stand (or at least crouch) on top.
    if !walkable {
        return None;
    }
    let spot = base + dir * (RADIUS + 0.15);
    let q = Vec3::new(spot.x, top_y + 0.3, spot.z);
    if inside_any(boxes, q) {
        return None;
    }
    let (st, sn, _) = cast(boxes, q, -up, 0.5)?;
    let stand_y = q.y - st;
    if (stand_y - top_y).abs() > 0.15 || sn.y < cos(floor_max_angle()) {
        return None;
    }
    let end = Vec3::new(spot.x, stand_y + END_LIFT, spot.z);
    let fits = |h: f64| {
        !scene.intersects(
            Capsule {
                radius: RADIUS,
                height: h,
            },
            end,
        )
    };
    let capsule_height = if fits(p.stand_height) {
        p.stand_height
    } else if fits(p.crouch_height) {
        p.crouch_height
    } else {
        return None;
    };
    let kind = if height <= t.mantle_max_height {
        TraversalKind::Mantle
    } else {
        TraversalKind::Climb
    };
    let apex_y = top_y.max(stand_y) + t.traversal_clearance;
    let plan = Traversal {
        kind,
        start: p.feet,
        waypoint: waypoint_at(apex_y),
        end,
        apex_y,
        dir,
        height,
        elapsed: 0.0,
        duration: match kind {
            TraversalKind::Climb => t.climb_time,
            _ => t.mantle_time,
        },
        // A crouched pawn rises at its current height and stands up after.
        capsule_height: capsule_height.min(p.height.max(p.crouch_height)),
        exit_speed: 0.0,
    };
    if path_clear(&plan, scene) {
        Some(plan)
    } else {
        None
    }
}

/// True when the narrowed capsule is clear at every sample of the path.
pub fn path_clear(plan: &Traversal, scene: &Scene) -> bool {
    let shape = plan.check_shape();
    (1..=PATH_SAMPLES).all(|k| {
        let u = k as f64 / PATH_SAMPLES as f64;
        !scene.intersects(shape, plan.point(u) + Vec3::UP * 0.005)
    })
}
