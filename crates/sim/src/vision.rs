//! Bot vision sensor, observation format v2 (rebuild.md): a 96 x 96
//! perspective view from an actor's eye, 90 degree vertical FOV, written as
//! two RGBA8 planes into reusable storage. CPU raycast against the same level
//! boxes and pawn hitboxes that shots use, so it needs no GPU and native and
//! wasm32 builds produce identical bytes.
//!
//! Plane A: proximity, normal (bot right, world up, bot backward; yaw only).
//! Plane B: screen displacement since the previous observation (x right,
//! y down, pixels / 32), flag bits, object-class bits.
//!
//! v2 (vs v1): the B.a byte, previously reserved zero, holds object-class
//! bits (`level::object_class`; bit 0 = ammo pickup). Pickups are also
//! flagged INTERACTABLE in B.b. Everything else is unchanged.
//!
//! The sensor only reads the world; it never changes simulation state.

use crate::body::floor_max_angle;
use crate::level::{flags, object_class};
use crate::pickup::PickupKind;
use crate::math::{cos, deg_to_rad, tan, Vec3};
use crate::world::{RayTarget, World};

pub const SENSOR_SIZE: usize = 96;
pub const SENSOR_VFOV_DEG: f64 = 90.0;
pub const SENSOR_FAR: f64 = 200.0;
pub const SENSOR_NEAR: f64 = 0.04;
/// Observation format version written by this sensor.
pub const OBSERVATION_FORMAT: u32 = 2;
/// Bytes in one RGBA8 plane.
pub const PLANE_BYTES: usize = SENSOR_SIZE * SENSOR_SIZE * 4;
/// Displacement in pixels is divided by this before encoding.
pub const FLOW_SCALE: f64 = 32.0;
/// A pawn moving faster than this (m/s) is flagged MOVING.
const MOVING_SPEED: f64 = 0.1;
/// A pawn that jumps further than this between observations has teleported.
const TELEPORT_DIST: f64 = 4.0;

/// Sensor camera: eye position and view angles (radians), no display effects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorCamera {
    pub eye: Vec3,
    pub yaw: f64,
    pub pitch: f64,
}

impl SensorCamera {
    /// Eye, yaw and pitch of an actor (recoil, bob and FOV changes excluded).
    pub fn of_actor(world: &World, actor: u32) -> SensorCamera {
        let p = world.pawn(actor);
        SensorCamera {
            eye: p.eye_position(),
            yaw: p.yaw,
            pitch: p.pitch,
        }
    }

    /// World-space unit ray through the centre of pixel (i, j), top-left origin.
    fn ray(&self, i: usize, j: usize, th: f64) -> Vec3 {
        let n = SENSOR_SIZE as f64;
        let x = (2.0 * (i as f64 + 0.5) / n - 1.0) * th;
        let y = (1.0 - 2.0 * (j as f64 + 0.5) / n) * th;
        Vec3::new(x, y, -1.0)
            .normalized()
            .rotated_x(self.pitch)
            .rotated_y(self.yaw)
    }

    /// Continuous pixel coordinates (x right, y down) of a world point, or
    /// None when it is behind the near plane.
    fn project(&self, p: Vec3, th: f64) -> Option<(f64, f64)> {
        let v = (p - self.eye).rotated_y(-self.yaw).rotated_x(-self.pitch);
        if v.z > -SENSOR_NEAR {
            return None;
        }
        let n = SENSOR_SIZE as f64;
        let d = -v.z;
        Some((
            (v.x / d / th + 1.0) * 0.5 * n,
            (1.0 - v.y / d / th) * 0.5 * n,
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct PawnPose {
    id: u32,
    pos: Vec3,
    alive: bool,
}

/// Reusable sensor: two planes plus what the previous observation saw.
pub struct VisionSensor {
    planes: Vec<u8>,
    prev: Option<(SensorCamera, Vec<PawnPose>)>,
    observer: Option<u32>,
}

impl Default for VisionSensor {
    fn default() -> Self {
        VisionSensor::new()
    }
}

/// round(127 * clamp(v, -1, 1)) + 128.
#[inline]
pub fn encode_signed(v: f64) -> u8 {
    ((127.0 * v.clamp(-1.0, 1.0)).round() + 128.0) as u8
}

/// round(255 * 5 / (5 + distance)).
#[inline]
pub fn encode_proximity(t: f64) -> u8 {
    (255.0 * 5.0 / (5.0 + t.max(0.0))).round() as u8
}

impl VisionSensor {
    pub fn new() -> VisionSensor {
        VisionSensor {
            planes: vec![0; PLANE_BYTES * 2],
            prev: None,
            observer: None,
        }
    }

    /// Both planes, A then B, 73,728 bytes.
    pub fn planes(&self) -> &[u8] {
        &self.planes
    }

    /// Forget the previous observation (episode reset, respawn, restore):
    /// the next observation has zero motion.
    pub fn reset(&mut self) {
        self.prev = None;
    }

    /// Render one observation from `actor`'s eye.
    pub fn observe(&mut self, world: &World, actor: u32) {
        let observer = world.pawn(actor);
        if self.observer != Some(actor) || observer.dead {
            self.prev = None;
        }
        self.observer = Some(actor);
        let cam = SensorCamera::of_actor(world, actor);
        let th = tan(deg_to_rad(SENSOR_VFOV_DEG) * 0.5);
        let right = Vec3::X.rotated_y(cam.yaw);
        let back = Vec3::Z.rotated_y(cam.yaw);
        let walk_cos = cos(floor_max_angle());
        let level = world.level();
        let pawns = world.pawns();
        let poses: Vec<PawnPose> = pawns
            .iter()
            .map(|p| PawnPose {
                id: p.id,
                pos: p.position(),
                alive: !p.dead,
            })
            .collect();
        // Previous pose of a pawn, if it can be trusted for motion.
        let prev_pose = |id: u32, now: Vec3| -> Option<Vec3> {
            let (_, prev) = self.prev.as_ref()?;
            let pp = prev.iter().find(|q| q.id == id)?;
            (pp.alive && (now - pp.pos).length() < TELEPORT_DIST).then_some(pp.pos)
        };
        let (out_a, out_b) = self.planes.split_at_mut(PLANE_BYTES);
        for j in 0..SENSOR_SIZE {
            for i in 0..SENSOR_SIZE {
                let o = (j * SENSOR_SIZE + i) * 4;
                let dir = cam.ray(i, j, th);
                let hit = world.raycast(cam.eye, dir, SENSOR_FAR, Some(actor as usize));
                let far = hit.map_or(SENSOR_FAR, |h| h.t);
                // Pickups are sensor-only: nearer than the scene hit wins.
                if let Some((t, n, k)) = world.raycast_pickups(cam.eye, dir, far) {
                    let p = cam.eye + dir * t;
                    out_a[o] = encode_proximity(t);
                    out_a[o + 1] = encode_signed(n.dot(right));
                    out_a[o + 2] = encode_signed(n.y);
                    out_a[o + 3] = encode_signed(n.dot(back));
                    // Static: motion comes from the camera only.
                    let flow = self.prev.as_ref().and_then(|(pc, _)| {
                        pc.project(p, th)
                            .map(|(px, py)| ((i as f64 + 0.5) - px, (j as f64 + 0.5) - py))
                    });
                    let (fx, fy) = flow.unwrap_or((0.0, 0.0));
                    out_b[o] = encode_signed(fx / FLOW_SCALE);
                    out_b[o + 1] = encode_signed(fy / FLOW_SCALE);
                    out_b[o + 2] = flags::INTERACTABLE;
                    out_b[o + 3] = match world.pickups()[k].kind {
                        PickupKind::Ammo => object_class::AMMO,
                    };
                    continue;
                }
                let Some(hit) = hit else {
                    // Sky: zero proximity, encoded-zero normal and motion, no flags.
                    out_a[o..o + 4].copy_from_slice(&[0, 128, 128, 128]);
                    out_b[o..o + 4].copy_from_slice(&[128, 128, 0, 0]);
                    continue;
                };
                let p = cam.eye + dir * hit.t;
                let n = hit.normal;
                out_a[o] = encode_proximity(hit.t);
                out_a[o + 1] = encode_signed(n.dot(right));
                out_a[o + 2] = encode_signed(n.y);
                out_a[o + 3] = encode_signed(n.dot(back));
                // Where this surface point was, and its flags.
                let (prev_point, fl) = match hit.target {
                    RayTarget::World(id) => {
                        let mut f = level.boxes[id as usize].flags;
                        if n.y >= walk_cos {
                            f |= flags::WALKABLE;
                        }
                        (Some(p), f)
                    }
                    RayTarget::Pawn { actor: id, .. } => {
                        let pw = &pawns[id as usize];
                        let mut f = flags::OPPONENT;
                        if pw.body.velocity.length() > MOVING_SPEED {
                            f |= flags::MOVING;
                        }
                        // Rigid translation; hitboxes are symmetric about yaw.
                        (prev_pose(id, pw.position()).map(|pp| p - (pw.position() - pp)), f)
                    }
                };
                let flow = match (&self.prev, prev_point) {
                    (Some((pc, _)), Some(pp)) => pc.project(pp, th).map(|(px, py)| {
                        ((i as f64 + 0.5) - px, (j as f64 + 0.5) - py)
                    }),
                    _ => None,
                };
                let (fx, fy) = flow.unwrap_or((0.0, 0.0));
                out_b[o] = encode_signed(fx / FLOW_SCALE);
                out_b[o + 1] = encode_signed(fy / FLOW_SCALE);
                out_b[o + 2] = fl;
                out_b[o + 3] = 0;
            }
        }
        // A dead observer's next view is after a respawn teleport: no motion.
        self.prev = (!observer.dead).then_some((cam, poses));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{World, WorldConfig};

    fn px(s: &VisionSensor, plane: usize, i: usize, j: usize) -> [u8; 4] {
        let o = plane * PLANE_BYTES + (j * SENSOR_SIZE + i) * 4;
        s.planes()[o..o + 4].try_into().unwrap()
    }

    #[test]
    fn encodings() {
        assert_eq!(encode_signed(0.0), 128);
        assert_eq!(encode_signed(1.0), 255);
        assert_eq!(encode_signed(-1.0), 1);
        assert_eq!(encode_signed(5.0), 255);
        assert_eq!(encode_proximity(0.0), 255);
        assert_eq!(encode_proximity(5.0), 128);
    }

    #[test]
    fn floor_below_is_walkable_and_faces_up() {
        let w = World::new(WorldConfig::default());
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        // Bottom-centre pixel looks at the floor.
        let a = px(&s, 0, 48, 95);
        let b = px(&s, 1, 48, 95);
        assert!(a[0] > 0, "floor has proximity");
        assert!(a[2] > 240, "floor normal points up: {a:?}");
        assert_ne!(b[2] & flags::WALKABLE, 0);
        // First observation: zero motion everywhere.
        assert!(s.planes()[PLANE_BYTES..].chunks(4).all(|c| c[0] == 128 && c[1] == 128));
    }

    #[test]
    fn deterministic_and_read_only() {
        let w = World::new(WorldConfig::default());
        let h = w.state_hash();
        let mut s1 = VisionSensor::new();
        let mut s2 = VisionSensor::new();
        s1.observe(&w, 0);
        s2.observe(&w, 0);
        assert_eq!(s1.planes(), s2.planes());
        assert_eq!(w.state_hash(), h);
    }

    #[test]
    fn turning_produces_horizontal_flow() {
        let mut w = World::new(WorldConfig::default());
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        // Turn left a little: the scene moves right on screen.
        let n = w.pawns().len();
        let mut cmd = vec![0f32; n * crate::INPUT_FLOATS];
        cmd[2] = -0.1;
        w.step(&cmd, &vec![0f32; n * 2]);
        s.observe(&w, 0);
        let b = px(&s, 1, 48, 80);
        assert!(b[0] > 128, "scene moves right after turning left: {b:?}");
    }

    #[test]
    fn sees_ammo_pickup_as_interactable_ammo() {
        // The player spawns facing -Z; the first pickup is ahead and to the right.
        let w = World::new(WorldConfig::default());
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        let b = &s.planes()[PLANE_BYTES..];
        let ammo = b
            .chunks(4)
            .filter(|c| c[3] & object_class::AMMO != 0)
            .collect::<Vec<_>>();
        assert!(!ammo.is_empty(), "ammo pickup visible from spawn");
        assert!(ammo.iter().all(|c| c[2] & flags::INTERACTABLE != 0));
        // Nothing else uses the object-class byte.
        assert!(b.chunks(4).all(|c| c[3] == 0 || c[3] == object_class::AMMO));
    }

    #[test]
    fn sees_dummies_as_opponents() {
        let w = World::new(WorldConfig::default());
        let mut s = VisionSensor::new();
        let any = (0..w.pawns().len() as u32).any(|a| {
            s.reset();
            s.observe(&w, a);
            s.planes()[PLANE_BYTES..].chunks(4).any(|c| c[2] & flags::OPPONENT != 0)
        });
        assert!(any, "some actor sees an opponent");
    }
}
