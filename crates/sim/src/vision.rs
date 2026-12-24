//! Bot vision sensor, observation format v5 (rebuild.md): a 96 x 96
//! perspective view from an actor's eye, written as three RGBA8 planes into
//! reusable storage. CPU raycast against the same level boxes and pawn
//! hitboxes that shots use, so it needs no GPU and native and wasm32 builds
//! produce identical bytes.
//!
//! Plane A: proximity, normal (bot right, world up, bot backward; yaw only).
//! Plane B: screen displacement since the previous observation (x right,
//! y down, pixels / 32), flag bits, object-class bits.
//! Plane C: opponent body spot, opponent head spot, two reserved zero bytes.
//!
//! v5: B.a bit 1 = objective, sensor-only like pickups.
//! v4 (vs v3): plane C, and the vertical FOV follows the observer's ADS blend
//! from 90 to 30 degrees; flow reprojects with each observation's own FOV.
//! v3: flag bit 7 (climbable). v2: object-class bits in B.a (bit 0 = ammo
//! pickup), pickups flagged INTERACTABLE.
//!
//! The sensor only reads the world; it never changes simulation state.

use crate::body::floor_max_angle;
use crate::level::{flags, object_class};
use crate::math::{cos, deg_to_rad, lerp, tan, Vec3};
use crate::pickup::PickupKind;
use crate::world::{RayTarget, World};

pub const SENSOR_SIZE: usize = 96;
/// Vertical FOV from the hip.
pub const SENSOR_VFOV_DEG: f64 = 90.0;
/// Vertical FOV fully aimed down sights (a 3x zoom).
pub const SENSOR_ADS_VFOV_DEG: f64 = 30.0;
pub const SENSOR_FAR: f64 = 200.0;
pub const SENSOR_NEAR: f64 = 0.04;
/// Observation format version written by this sensor.
pub const OBSERVATION_FORMAT: u32 = 5;
/// Bytes in one RGBA8 plane.
pub const PLANE_BYTES: usize = SENSOR_SIZE * SENSOR_SIZE * 4;
/// Planes per observation (A, B, C).
pub const PLANES: usize = 3;
/// Bytes in one observation.
pub const OBSERVATION_BYTES: usize = PLANE_BYTES * PLANES;
/// Smallest presence-spot radius in pixels: a spot is at least ~3 px wide.
pub const SPOT_MIN_RADIUS: f64 = 2.0;
/// Displacement in pixels is divided by this before encoding.
pub const FLOW_SCALE: f64 = 32.0;
/// A pawn moving faster than this (m/s) is flagged MOVING.
const MOVING_SPEED: f64 = 0.1;
/// A pawn that jumps further than this between observations has teleported.
const TELEPORT_DIST: f64 = 4.0;

/// Vertical sensor FOV (degrees) for an ADS blend in 0..1.
pub fn sensor_vfov_deg(ads: f64) -> f64 {
    lerp(SENSOR_VFOV_DEG, SENSOR_ADS_VFOV_DEG, ads.clamp(0.0, 1.0))
}

/// Sensor camera: eye position, view angles (radians) and vertical FOV
/// (degrees), no display effects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorCamera {
    pub eye: Vec3,
    pub yaw: f64,
    pub pitch: f64,
    pub vfov_deg: f64,
}

/// Where a world point lands in the image.
#[derive(Clone, Copy, Debug)]
struct Projected {
    /// Continuous pixel coordinates, x right, y down.
    x: f64,
    y: f64,
    /// Distance along the view axis (m).
    depth: f64,
}

impl SensorCamera {
    /// Eye, yaw, pitch and ADS-driven FOV of an actor (recoil, bob and display
    /// FOV effects excluded).
    pub fn of_actor(world: &World, actor: u32) -> SensorCamera {
        let p = world.pawn(actor);
        SensorCamera {
            eye: p.eye_position(),
            yaw: p.yaw,
            pitch: p.pitch,
            vfov_deg: sensor_vfov_deg(p.weapon.ads_amount),
        }
    }

    /// Test a placement with the same centre rays and depth ordering as
    /// observe(), restricted to the projected bounds of the candidate.
    pub(crate) fn sees_beacon(&self, world: &World, b: &crate::level::Obb) -> bool {
        let mut lo = [SENSOR_SIZE; 2];
        let mut hi = [0; 2];
        for i in 0..8 {
            let sign = |bit| if i & (1 << bit) == 0 { -1. } else { 1. };
            let corner =
                b.center + Vec3::new(sign(0) * b.half.x, sign(1) * b.half.y, sign(2) * b.half.z);
            let Some((x, y)) = self.project(corner) else {
                // Crossing the near plane can expand the bounds to the whole image.
                lo = [0; 2];
                hi = [SENSOR_SIZE; 2];
                break;
            };
            for (k, v) in [x, y].into_iter().enumerate() {
                lo[k] = lo[k].min(v.floor() as usize);
                hi[k] = hi[k].max((v.ceil() as usize).min(SENSOR_SIZE));
            }
        }
        let th = self.th();
        for j in lo[1]..hi[1] {
            for i in lo[0]..hi[0] {
                let dir = self.ray(i, j, th);
                if let Some(h) = crate::geom::ray_obb(self.eye, dir, SENSOR_FAR, b) {
                    if world.line_of_sight(self.eye, self.eye + dir * h.t)
                        && world.raycast_pickups(self.eye, dir, h.t).is_none()
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// tan(vfov / 2).
    pub(crate) fn th(&self) -> f64 {
        tan(deg_to_rad(self.vfov_deg) * 0.5)
    }

    /// Pixels per unit of (lateral offset / depth).
    fn focal_px(&self) -> f64 {
        SENSOR_SIZE as f64 * 0.5 / self.th()
    }

    /// World-space unit ray through the centre of pixel (i, j), top-left origin.
    pub(crate) fn ray(&self, i: usize, j: usize, th: f64) -> Vec3 {
        let n = SENSOR_SIZE as f64;
        let x = (2.0 * (i as f64 + 0.5) / n - 1.0) * th;
        let y = (1.0 - 2.0 * (j as f64 + 0.5) / n) * th;
        Vec3::new(x, y, -1.0)
            .normalized()
            .rotated_x(self.pitch)
            .rotated_y(self.yaw)
    }

    /// Continuous pixel coordinates (x right, y down) of a world point with
    /// this camera's own FOV, or None when it is behind the near plane.
    pub(crate) fn project(&self, p: Vec3) -> Option<(f64, f64)> {
        self.project_depth(p).map(|q| (q.x, q.y))
    }

    fn project_depth(&self, p: Vec3) -> Option<Projected> {
        let v = (p - self.eye).rotated_y(-self.yaw).rotated_x(-self.pitch);
        if v.z > -SENSOR_NEAR {
            return None;
        }
        let n = SENSOR_SIZE as f64;
        let th = self.th();
        let d = -v.z;
        Some(Projected {
            x: (v.x / d / th + 1.0) * 0.5 * n,
            y: (1.0 - v.y / d / th) * 0.5 * n,
            depth: d,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct PawnPose {
    id: u32,
    pos: Vec3,
    alive: bool,
}

/// Reusable sensor: three planes plus what the previous observation saw.
#[derive(Clone)]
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
            planes: vec![0; OBSERVATION_BYTES],
            prev: None,
            observer: None,
        }
    }

    /// All planes, A then B then C, 110,592 bytes.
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
        let th = cam.th();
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
        // Every ray starts at the eye: order the level boxes once.
        let origin = world.ray_origin(cam.eye);
        let (out_a, rest) = self.planes.split_at_mut(PLANE_BYTES);
        let (out_b, out_c) = rest.split_at_mut(PLANE_BYTES);
        for j in 0..SENSOR_SIZE {
            for i in 0..SENSOR_SIZE {
                let o = (j * SENSOR_SIZE + i) * 4;
                let dir = cam.ray(i, j, th);
                let hit = world.raycast_from(&origin, dir, SENSOR_FAR, Some(actor as usize));
                let far = hit.map_or(SENSOR_FAR, |h| h.t);
                // Pickups are sensor-only: nearer than the scene hit wins.
                let pickup = world.raycast_pickups(cam.eye, dir, far).map(|(t, n, k)| {
                    (
                        t,
                        n,
                        match world.pickups()[k].kind {
                            PickupKind::Ammo => object_class::AMMO,
                        },
                    )
                });
                let goal = world.beacon().and_then(|b| {
                    crate::geom::ray_obb(cam.eye, dir, pickup.map_or(far, |p| p.0), b)
                });
                if let Some((t, n, class)) = goal
                    .map(|h| (h.t, h.normal, object_class::OBJECTIVE))
                    .or(pickup)
                {
                    let p = cam.eye + dir * t;
                    out_a[o] = encode_proximity(t);
                    out_a[o + 1] = encode_signed(n.dot(right));
                    out_a[o + 2] = encode_signed(n.y);
                    out_a[o + 3] = encode_signed(n.dot(back));
                    // Static: motion comes from the camera only.
                    let flow = self.prev.as_ref().and_then(|(pc, _)| {
                        pc.project(p)
                            .map(|(px, py)| ((i as f64 + 0.5) - px, (j as f64 + 0.5) - py))
                    });
                    let (fx, fy) = flow.unwrap_or((0.0, 0.0));
                    out_b[o] = encode_signed(fx / FLOW_SCALE);
                    out_b[o + 1] = encode_signed(fy / FLOW_SCALE);
                    out_b[o + 2] = flags::INTERACTABLE;
                    out_b[o + 3] = class;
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
                        (
                            prev_pose(id, pw.position()).map(|pp| p - (pw.position() - pp)),
                            f,
                        )
                    }
                };
                let flow = match (&self.prev, prev_point) {
                    (Some((pc, _)), Some(pp)) => pc
                        .project(pp)
                        .map(|(px, py)| ((i as f64 + 0.5) - px, (j as f64 + 0.5) - py)),
                    _ => None,
                };
                let (fx, fy) = flow.unwrap_or((0.0, 0.0));
                out_b[o] = encode_signed(fx / FLOW_SCALE);
                out_b[o + 1] = encode_signed(fy / FLOW_SCALE);
                out_b[o + 2] = fl;
                out_b[o + 3] = 0;
            }
        }
        draw_presence(world, actor, &cam, out_c);
        // A dead observer's next view is after a respawn teleport: no motion.
        self.prev = (!observer.dead).then_some((cam, poses));
    }
}

/// Plane C: a soft spot at each visible, on-screen opponent's body centre
/// (C.r) and head centre (C.g). Max across opponents; C.b and C.a stay zero.
fn draw_presence(world: &World, actor: u32, cam: &SensorCamera, out: &mut [u8]) {
    out.fill(0);
    let focal = cam.focal_px();
    let visible = |p: Vec3| -> bool {
        (p - cam.eye).length() <= SENSOR_FAR && world.line_of_sight(cam.eye, p)
    };
    for o in world.pawns() {
        if o.id == actor || o.dead {
            continue;
        }
        let ((a, b, body_r), (head, head_r)) = o.hitboxes();
        let pos = o.position();
        let h = o.height();
        let head_seen = visible(head);
        let body_seen = head_seen
            || [
                pos + Vec3::UP * (h * 0.68),
                pos + Vec3::UP * (h * 0.45),
                pos + Vec3::UP * 0.1,
            ]
            .into_iter()
            .any(visible);
        if body_seen {
            spot(cam, (a + b) * 0.5, body_r, focal, out, 0);
        }
        if head_seen {
            spot(cam, head, head_r, focal, out, 1);
        }
    }
}

/// Draw `max(0, 1 - d / r)` around the projection of `p` into byte `channel`
/// of each pixel, keeping the larger value. Off-screen points draw nothing.
fn spot(cam: &SensorCamera, p: Vec3, radius: f64, focal: f64, out: &mut [u8], channel: usize) {
    let Some(q) = cam.project_depth(p) else {
        return;
    };
    let n = SENSOR_SIZE as f64;
    if !(q.x >= 0.0 && q.x < n && q.y >= 0.0 && q.y < n) {
        return;
    }
    let r = (radius * focal / q.depth).max(SPOT_MIN_RADIUS);
    let lo = |c: f64| (c - r).floor().max(0.0) as usize;
    let hi = |c: f64| ((c + r).ceil() as usize).min(SENSOR_SIZE - 1);
    for j in lo(q.y)..=hi(q.y) {
        for i in lo(q.x)..=hi(q.x) {
            let dx = i as f64 + 0.5 - q.x;
            let dy = j as f64 + 0.5 - q.y;
            let v = 1.0 - (dx * dx + dy * dy).sqrt() / r;
            if v <= 0.0 {
                continue;
            }
            let o = (j * SENSOR_SIZE + i) * 4 + channel;
            out[o] = out[o].max((255.0 * v).round() as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ControllerSpec, PawnKind, World, WorldConfig};

    fn plane(s: &VisionSensor, k: usize) -> &[u8] {
        &s.planes()[k * PLANE_BYTES..(k + 1) * PLANE_BYTES]
    }

    /// Pixels of plane C channel `ch` above zero, and the brightest one.
    fn spot_stats(s: &VisionSensor, ch: usize) -> (usize, Option<(usize, usize, u8)>) {
        let c = plane(s, 2);
        let mut count = 0;
        let mut best: Option<(usize, usize, u8)> = None;
        for (k, px) in c.chunks(4).enumerate() {
            if px[ch] > 0 {
                count += 1;
                if best.is_none_or(|b| px[ch] > b.2) {
                    best = Some((k % SENSOR_SIZE, k / SENSOR_SIZE, px[ch]));
                }
            }
        }
        (count, best)
    }

    /// Arena with dummy 1 standing `dist` m straight ahead of the player
    /// (offset `down` m below the player's floor level).
    fn facing_world(dist: f64, down: f64) -> World {
        let sp = World::new(WorldConfig::default()).level().player_spawn;
        facing_world_at(sp.pos, sp.yaw, dist, down)
    }

    /// The same, from `base` facing `yaw`. Far outside the arena nothing
    /// blocks the view (pawns are only placed, never stepped there).
    fn facing_world_at(base: Vec3, yaw: f64, dist: f64, down: f64) -> World {
        let mut w = World::new(WorldConfig {
            populate: false,
            ..WorldConfig::default()
        });
        w.add_pawn(PawnKind::Player, ControllerSpec::External, base, yaw);
        let fwd = Vec3::new(0.0, 0.0, -1.0).rotated_y(yaw);
        let at = base + fwd * dist - Vec3::UP * down;
        w.add_pawn(PawnKind::Dummy, ControllerSpec::External, at, yaw);
        w
    }

    const OPEN: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 1000.0,
    };

    fn px(s: &VisionSensor, plane: usize, i: usize, j: usize) -> [u8; 4] {
        let o = plane * PLANE_BYTES + (j * SENSOR_SIZE + i) * 4;
        s.planes()[o..o + 4].try_into().unwrap()
    }

    #[test]
    fn fov_follows_ads() {
        assert_eq!(sensor_vfov_deg(0.0), 90.0);
        assert_eq!(sensor_vfov_deg(1.0), 30.0);
        assert_eq!(sensor_vfov_deg(0.5), 60.0);
        assert_eq!(sensor_vfov_deg(7.0), 30.0);
    }

    #[test]
    fn visible_opponent_leaves_body_and_head_spots() {
        let w = facing_world(8.0, 0.0);
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        let (body_n, body) = spot_stats(&s, 0);
        let (head_n, head) = spot_stats(&s, 1);
        let (bx, by, bv) = body.expect("body spot");
        let (hx, hy, hv) = head.expect("head spot");
        assert!(bv >= 150 && hv >= 150, "spots peak near 1: {bv} {hv}");
        assert!((bx as i32 - 48).abs() <= 1, "body spot centred: {bx}");
        assert!(
            hy < by && (hx as i32 - bx as i32).abs() <= 1,
            "head above body"
        );
        assert!(
            body_n > 9 && head_n > 9,
            "spots wider than the minimum up close"
        );
        // The reserved bytes stay zero.
        assert!(plane(&s, 2).chunks(4).all(|c| c[2] == 0 && c[3] == 0));
    }

    #[test]
    fn distant_opponent_still_leaves_a_minimum_spot() {
        let w = facing_world_at(OPEN, 0.0, 150.0, 0.0);
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        let (n, best) = spot_stats(&s, 0);
        if let Some((_, _, v)) = best {
            assert!(
                v >= 128 && (9..=16).contains(&n),
                "min spot: {n} px, peak {v}"
            );
        } else {
            panic!("no spot for a distant, visible opponent");
        }
    }

    #[test]
    fn hidden_or_off_screen_opponents_leave_no_spot() {
        let mut s = VisionSensor::new();
        // Below the floor: on-screen, but every sample is behind the floor box.
        let w = facing_world(8.0, 5.0);
        assert!(!w.line_of_sight(w.pawn(0).eye_position(), w.pawn(1).position() + Vec3::UP));
        s.observe(&w, 0);
        assert_eq!(spot_stats(&s, 0).0 + spot_stats(&s, 1).0, 0);
        // Behind the observer.
        let w = facing_world(-8.0, 0.0);
        s.reset();
        s.observe(&w, 0);
        assert_eq!(spot_stats(&s, 0).0 + spot_stats(&s, 1).0, 0);
    }

    #[test]
    fn ads_zooms_the_sensor_and_flow_follows() {
        let mut w = facing_world_at(OPEN, 0.0, 20.0, 0.0);
        let at = w.pawn(1).position();
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        let hip = spot_stats(&s, 0).0;
        // Hold ADS until fully zoomed; keep the dummy where it was.
        let n = w.pawns().len();
        let mut cmd = vec![0f32; n * crate::INPUT_FLOATS];
        cmd[5] = 1.0;
        for _ in 0..30 {
            w.step(&cmd, &[]);
        }
        w.set_pawn_position(1, at);
        assert_eq!(SensorCamera::of_actor(&w, 0).vfov_deg, SENSOR_ADS_VFOV_DEG);
        s.observe(&w, 0);
        let ads = spot_stats(&s, 0).0;
        assert!(ads > hip * 2, "zoomed spot is larger: {hip} -> {ads}");
    }

    #[test]
    fn flow_reprojects_through_the_zoom() {
        let mut w = facing_world(-8.0, 0.0);
        let mut s = VisionSensor::new();
        s.observe(&w, 0);
        let n = w.pawns().len();
        let mut cmd = vec![0f32; n * crate::INPUT_FLOATS];
        cmd[5] = 1.0;
        for _ in 0..3 {
            w.step(&cmd, &[]);
        }
        assert!(SensorCamera::of_actor(&w, 0).vfov_deg < SENSOR_VFOV_DEG);
        s.observe(&w, 0);
        // Zooming in pushes the floor outward: the right side moves right,
        // the left side left, the centre column stays put.
        let fx = |i: usize| px(&s, 1, i, 90)[0] as i32 - 128;
        assert!(fx(90) > 0 && fx(5) < 0, "radial flow: {} {}", fx(5), fx(90));
        assert!(fx(48).abs() <= 1, "centre has no flow: {}", fx(48));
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
        assert!(plane(&s, 1).chunks(4).all(|c| c[0] == 128 && c[1] == 128));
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
        let b = plane(&s, 1);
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
            plane(&s, 1).chunks(4).any(|c| c[2] & flags::OPPONENT != 0)
        });
        assert!(any, "some actor sees an opponent");
    }
}
