//! Static level geometry: oriented boxes with stable IDs, ported from
//! `scripts/level/level_builder.gd` and `scripts/main.gd`.

use crate::math::{atan2, Basis, Vec3};
use crate::pickup::{PickupKind, PickupSpawn};

/// Identifier recorded in manifests so a session can rebuild the same level.
pub const ARENA_LEVEL_ID: &str = "arena_v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SurfaceKind {
    Floor = 0,
    Wall = 1,
    Cover = 2,
}

/// Per-object sensor flag bits (rebuild.md, observation format v1).
pub mod flags {
    pub const OPPONENT: u8 = 1 << 0;
    pub const INTERACTABLE: u8 = 1 << 1;
    pub const WALKABLE: u8 = 1 << 2;
    pub const HAZARD: u8 = 1 << 3;
    pub const DESTRUCTIBLE: u8 = 1 << 4;
    pub const MOVING: u8 = 1 << 5;
    pub const FRIENDLY: u8 = 1 << 6;
    pub const CLIMBABLE: u8 = 1 << 7;
}

/// Object-class bits (observation format v2, plane B alpha). Zero for
/// everything that is not a pickup.
pub mod object_class {
    pub const AMMO: u8 = 1 << 0;
}

/// An oriented box collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb {
    pub id: u32,
    pub center: Vec3,
    pub half: Vec3,
    pub basis: Basis,
    /// Edge rounding used by movement collision, as in Jolt's box shape:
    /// `min(0.04, shortest half extent * 0.08)`. Faces are unaffected; shots
    /// use the exact box.
    pub convex_radius: f64,
    pub kind: SurfaceKind,
    /// Static object flags. Walkability is per fragment and derived from the
    /// surface normal by consumers, so it is not set here.
    pub flags: u8,
}

impl Obb {
    #[inline]
    pub fn to_local(&self, p: Vec3) -> Vec3 {
        self.basis.to_local(p - self.center)
    }
}

/// Godot's default shape margin (0.04) limited by Jolt's
/// `collision_margin_fraction` (0.08) of the shortest half extent.
pub fn jolt_convex_radius(half: Vec3) -> f64 {
    let shortest = half.x.min(half.y).min(half.z);
    (shortest * 0.08).min(0.04)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpawnPoint {
    pub pos: Vec3,
    pub yaw: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ScriptMode {
    Static = 0,
    Strafe = 1,
    StrafeCrouch = 2,
    StrafeJump = 3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    pub id: &'static str,
    pub boxes: Vec<Obb>,
    pub player_spawn: SpawnPoint,
    pub dummy_spawns: Vec<(SpawnPoint, ScriptMode)>,
    pub pickup_spawns: Vec<PickupSpawn>,
}

pub const PLAYER_SPAWN: Vec3 = Vec3::new(0.0, 0.05, 14.0);

impl Level {
    /// The 40 x 40 m test arena with cover, crawlspace and ramp.
    pub fn arena() -> Level {
        let mut boxes = Vec::new();
        let mut add = |center: Vec3, size: Vec3, kind: SurfaceKind, basis: Basis| {
            let id = boxes.len() as u32;
            let half = size * 0.5;
            boxes.push(Obb {
                id,
                center,
                half,
                basis,
                convex_radius: jolt_convex_radius(half),
                kind,
                flags: 0,
            });
        };
        let id = Basis::IDENTITY;
        let (sx, sz) = (40.0, 40.0);
        let (hx, hz) = (sx * 0.5, sz * 0.5);
        let (wh, t) = (5.0, 1.0);
        use SurfaceKind::*;
        add(Vec3::new(0.0, -0.5, 0.0), Vec3::new(sx, 1.0, sz), Floor, id);
        add(
            Vec3::new(0.0, wh * 0.5, -hz - t * 0.5),
            Vec3::new(sx + 2.0 * t, wh, t),
            Wall,
            id,
        );
        add(
            Vec3::new(0.0, wh * 0.5, hz + t * 0.5),
            Vec3::new(sx + 2.0 * t, wh, t),
            Wall,
            id,
        );
        add(
            Vec3::new(-hx - t * 0.5, wh * 0.5, 0.0),
            Vec3::new(t, wh, sz),
            Wall,
            id,
        );
        add(
            Vec3::new(hx + t * 0.5, wh * 0.5, 0.0),
            Vec3::new(t, wh, sz),
            Wall,
            id,
        );
        // Cover
        add(
            Vec3::new(-6.0, 0.5, -4.0),
            Vec3::new(4.0, 1.0, 1.0),
            Cover,
            id,
        ); // crouch-height cover
        add(
            Vec3::new(6.0, 0.6, -6.0),
            Vec3::new(1.2, 1.2, 1.2),
            Cover,
            id,
        ); // jumpable crate
        add(
            Vec3::new(0.0, 1.25, -10.0),
            Vec3::new(6.0, 2.5, 1.0),
            Cover,
            id,
        ); // full-height wall
        add(
            Vec3::new(-10.0, 1.5, 6.0),
            Vec3::new(1.0, 3.0, 6.0),
            Cover,
            id,
        );
        // Crawlspace: 1.25 m clearance
        add(
            Vec3::new(10.0, 1.25 + 0.25, 6.0),
            Vec3::new(4.0, 0.5, 6.0),
            Cover,
            id,
        );
        add(
            Vec3::new(8.25, 0.625, 6.0),
            Vec3::new(0.5, 1.25, 6.0),
            Cover,
            id,
        );
        add(
            Vec3::new(11.75, 0.625, 6.0),
            Vec3::new(0.5, 1.25, 6.0),
            Cover,
            id,
        );
        // Step-up platform and 10 degree ramp
        add(
            Vec3::new(12.0, 0.4, -12.0),
            Vec3::new(6.0, 0.8, 6.0),
            Cover,
            id,
        );
        add(
            Vec3::new(12.0, 0.4, -6.9),
            Vec3::new(4.0, 0.25, 4.6),
            Cover,
            Basis::from_euler_deg(10.0, 0.0, 0.0),
        );

        let face_player = |pos: Vec3| {
            let to = PLAYER_SPAWN - pos;
            SpawnPoint {
                pos,
                yaw: atan2(-to.x, -to.z),
            }
        };
        let dummy_spawns = vec![
            (face_player(Vec3::new(0.0, 0.05, -2.0)), ScriptMode::Static),
            (face_player(Vec3::new(-5.0, 0.05, -7.0)), ScriptMode::Strafe),
            (
                face_player(Vec3::new(5.0, 0.05, -3.0)),
                ScriptMode::StrafeCrouch,
            ),
            (
                face_player(Vec3::new(-12.0, 0.05, -14.0)),
                ScriptMode::StrafeJump,
            ),
            (
                face_player(Vec3::new(12.0, 0.85, -12.0)),
                ScriptMode::Strafe,
            ),
        ];
        Level {
            id: ARENA_LEVEL_ID,
            boxes,
            player_spawn: SpawnPoint {
                pos: PLAYER_SPAWN,
                yaw: 0.0,
            },
            dummy_spawns,
            pickup_spawns: vec![
                // Right of the spawn, in view from the start.
                PickupSpawn { kind: PickupKind::Ammo, base: Vec3::new(4.0, 0.0, 10.0) },
                // Behind the tall cover on the left flank.
                PickupSpawn { kind: PickupKind::Ammo, base: Vec3::new(-15.0, 0.0, 6.0) },
                // On the step-up platform (top at 0.8 m).
                PickupSpawn { kind: PickupKind::Ammo, base: Vec3::new(14.0, 0.8, -14.0) },
            ],
        }
    }
}
