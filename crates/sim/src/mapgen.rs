//! Procedurally generated symmetric 1v1 arenas.
//!
//! `generate(map_seed)` is a pure, deterministic function of the seed and
//! `MAPGEN_VERSION`: every position and size is snapped to a 0.25 m grid,
//! ramp angles come from a fixed list, all randomness comes from the
//! `StreamKind::MapGen` stream and all trigonometry goes through `libm`, so
//! native and wasm32 builds produce the same level.
//!
//! The generator works on small piece descriptions (`Piece`) in the A half
//! (z > 0), mirrors them with the map's symmetry, and only converts to `Obb`
//! at the end. See `docs/procedural-map-plan.md`.

use crate::level::{convex_radius, Level, Obb, Side, SpawnPoint, SurfaceKind, Symmetry};
use crate::math::{atan2, Basis, Vec3};
use crate::pickup::{PickupKind, PickupSpawn};

/// Generator version; part of every generated level id. Bump whenever the
/// output for any seed changes, so old recordings fail loudly.
pub const MAPGEN_VERSION: &str = "gen_v1";

/// Height of the outer walls.
pub const WALL_HEIGHT: f64 = 5.0;
/// Outer wall thickness.
pub const WALL_THICKNESS: f64 = 1.0;
/// Spawn feet height (matches the arena's spawn).
pub const SPAWN_Y: f64 = 0.05;
/// Distance of spawn A from its end wall.
pub const SPAWN_BACK: f64 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    /// 1.0 m crouch cover.
    LowWall,
    /// 1.25 m crate.
    Crate,
    /// 2.5 m wall.
    FullWall,
    /// 1 x 3 x 1 m pillar.
    Pillar,
    /// Raised platform (top 0.75 - 1.5 m), always with a ramp.
    Platform,
    /// Tilted slab leading onto a platform.
    Ramp,
    /// Crawlspace roof slab.
    CrawlRoof,
    /// Crawlspace side wall.
    CrawlWall,
}

impl PieceKind {
    pub fn as_char(self) -> char {
        match self {
            PieceKind::LowWall => 'l',
            PieceKind::Crate => 'c',
            PieceKind::FullWall => 'w',
            PieceKind::Pillar => 'p',
            PieceKind::Platform => 'f',
            PieceKind::Ramp => 'r',
            PieceKind::CrawlRoof => 'o',
            PieceKind::CrawlWall => 'k',
        }
    }
}

/// A piece of cover before conversion to an `Obb`.
///
/// Pieces without pitch are axis-aligned: `size` is in world axes. Ramps
/// carry a quarter-turn yaw and a pitch about their local x axis; their
/// surface rises toward local -z (as the arena's ramp does).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub kind: PieceKind,
    pub center: Vec3,
    /// Full extents (world axes when `pitch_deg == 0`, local axes otherwise).
    pub size: Vec3,
    /// Quarter turns of yaw (ramps only).
    pub yaw_q: u8,
    /// Pitch in degrees about the local x axis (ramps only).
    pub pitch_deg: f64,
}

impl Piece {
    pub fn aabb(kind: PieceKind, center: Vec3, size: Vec3) -> Piece {
        Piece {
            kind,
            center,
            size,
            yaw_q: 0,
            pitch_deg: 0.0,
        }
    }

    /// The piece under a symmetry transform.
    pub fn transformed(&self, s: Symmetry) -> Piece {
        let c = self.center;
        match s {
            Symmetry::Rotate180 => Piece {
                center: Vec3::new(-c.x, c.y, -c.z),
                yaw_q: (self.yaw_q + 2) % 4,
                ..*self
            },
            Symmetry::MirrorZ => Piece {
                center: Vec3::new(c.x, c.y, -c.z),
                yaw_q: (6 - self.yaw_q) % 4,
                ..*self
            },
        }
    }

    pub fn basis(&self) -> Basis {
        if self.pitch_deg == 0.0 {
            Basis::IDENTITY
        } else {
            Basis::from_euler_deg(self.pitch_deg, 90.0 * self.yaw_q as f64, 0.0)
        }
    }

    pub fn obb(&self, id: u32) -> Obb {
        let half = self.size * 0.5;
        Obb {
            id,
            center: self.center,
            half,
            basis: self.basis(),
            convex_radius: convex_radius(half),
            kind: SurfaceKind::Cover,
            flags: 0,
        }
    }

    /// World-space horizontal bounds `[min_x, min_z, max_x, max_z]`.
    pub fn footprint(&self) -> Rect {
        let h = world_half(&self.obb(0));
        Rect::new(
            self.center.x - h.x,
            self.center.z - h.z,
            self.center.x + h.x,
            self.center.z + h.z,
        )
    }

    /// Highest point of the piece.
    pub fn top(&self) -> f64 {
        self.center.y + world_half(&self.obb(0)).y
    }
}

/// Half extents of a box's world-space AABB.
pub fn world_half(b: &Obb) -> Vec3 {
    let a = |v: Vec3| Vec3::new(v.x.abs(), v.y.abs(), v.z.abs());
    a(b.basis.x) * b.half.x + a(b.basis.y) * b.half.y + a(b.basis.z) * b.half.z
}

/// Axis-aligned rectangle on the floor plane (x, z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub z0: f64,
    pub x1: f64,
    pub z1: f64,
}

impl Rect {
    pub fn new(x0: f64, z0: f64, x1: f64, z1: f64) -> Rect {
        Rect { x0, z0, x1, z1 }
    }
    pub fn inflate(&self, d: f64) -> Rect {
        Rect::new(self.x0 - d, self.z0 - d, self.x1 + d, self.z1 + d)
    }
    /// Distance from a point to the rectangle (0 inside).
    pub fn distance_to(&self, x: f64, z: f64) -> f64 {
        let dx = (self.x0 - x).max(0.0).max(x - self.x1);
        let dz = (self.z0 - z).max(0.0).max(z - self.z1);
        (dx * dx + dz * dz).sqrt()
    }
    pub fn contains(&self, x: f64, z: f64) -> bool {
        x >= self.x0 && x <= self.x1 && z >= self.z0 && z <= self.z1
    }
}

/// Apply a symmetry to a point.
pub fn transform_point(s: Symmetry, p: Vec3) -> Vec3 {
    match s {
        Symmetry::Rotate180 => Vec3::new(-p.x, p.y, -p.z),
        Symmetry::MirrorZ => Vec3::new(p.x, p.y, -p.z),
    }
}

/// Yaw facing from `from` toward `to` (forward is -z, positive yaw turns left).
pub fn yaw_toward(from: Vec3, to: Vec3) -> f64 {
    let d = to - from;
    atan2(-d.x, -d.z)
}

/// A generated map: geometry, spawns, pickups and diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedMap {
    pub map_seed: u64,
    /// `gen_v1:<map seed as 16 hex digits>`.
    pub id: String,
    pub symmetry: Symmetry,
    /// Arena interior size along x.
    pub width: f64,
    /// Arena interior size along z (the spawn-to-spawn axis).
    pub depth: f64,
    /// Floor, four outer walls, then the pieces in `pieces` order.
    pub boxes: Vec<Obb>,
    /// Centre pieces, then A-half pieces, then their mirrors in the same order.
    pub pieces: Vec<Piece>,
    /// Side A, side B.
    pub spawns: [SpawnPoint; 2],
    pub pickups: Vec<PickupSpawn>,
    /// Generation attempts used (1 = first try). 0 for the fallback layout.
    pub attempts: u32,
    /// Every attempt failed validation; this is the fixed fallback layout.
    pub fallback: bool,
    pub has_verticality: bool,
    pub has_crawlspace: bool,
}

impl GeneratedMap {
    /// The level for a player on `side`; the opponent takes the other spawn.
    pub fn into_level(self, side: Side) -> Level {
        Level {
            id: self.id,
            boxes: self.boxes,
            player_spawn: self.spawns[side.index()],
            dummy_spawns: Vec::new(),
            pickup_spawns: self.pickups,
            symmetry: Some(self.symmetry),
            spawns: Some(self.spawns),
            player_side: Some(side),
        }
    }
}

/// Level id for a generated map seed.
pub fn level_id(map_seed: u64) -> String {
    format!("{MAPGEN_VERSION}:{map_seed:016x}")
}

/// Floor plus four 5 m outer walls outside the floor edge (as `Level::arena`).
pub fn shell(width: f64, depth: f64) -> Vec<Obb> {
    let mut boxes = Vec::new();
    let mut add = |center: Vec3, size: Vec3, kind: SurfaceKind| {
        let half = size * 0.5;
        boxes.push(Obb {
            id: boxes.len() as u32,
            center,
            half,
            basis: Basis::IDENTITY,
            convex_radius: convex_radius(half),
            kind,
            flags: 0,
        });
    };
    let (hx, hz) = (width * 0.5, depth * 0.5);
    let (wh, t) = (WALL_HEIGHT, WALL_THICKNESS);
    use SurfaceKind::*;
    add(Vec3::new(0.0, -0.5, 0.0), Vec3::new(width, 1.0, depth), Floor);
    add(Vec3::new(0.0, wh * 0.5, -hz - t * 0.5), Vec3::new(width + 2.0 * t, wh, t), Wall);
    add(Vec3::new(0.0, wh * 0.5, hz + t * 0.5), Vec3::new(width + 2.0 * t, wh, t), Wall);
    add(Vec3::new(-hx - t * 0.5, wh * 0.5, 0.0), Vec3::new(t, wh, depth), Wall);
    add(Vec3::new(hx + t * 0.5, wh * 0.5, 0.0), Vec3::new(t, wh, depth), Wall);
    boxes
}

/// Spawns for side A at `(x, depth/2 - 4)` and its symmetric partner, each
/// facing the other.
pub fn spawns(symmetry: Symmetry, depth: f64, x: f64) -> [SpawnPoint; 2] {
    let a = Vec3::new(x, SPAWN_Y, depth * 0.5 - SPAWN_BACK);
    let b = transform_point(symmetry, a);
    [
        SpawnPoint {
            pos: a,
            yaw: yaw_toward(a, b),
        },
        SpawnPoint {
            pos: b,
            yaw: yaw_toward(b, a),
        },
    ]
}

/// Assemble a map from centre pieces and A-half pieces.
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    map_seed: u64,
    symmetry: Symmetry,
    width: f64,
    depth: f64,
    spawn_x: f64,
    centre: &[Piece],
    half: &[Piece],
    half_pickups: &[Vec3],
    centre_pickups: &[Vec3],
) -> GeneratedMap {
    let mut pieces: Vec<Piece> = centre.to_vec();
    pieces.extend_from_slice(half);
    pieces.extend(half.iter().map(|p| p.transformed(symmetry)));
    let mut boxes = shell(width, depth);
    for p in &pieces {
        let id = boxes.len() as u32;
        boxes.push(p.obb(id));
    }
    let mut pickups: Vec<PickupSpawn> = Vec::new();
    let ammo = |base: Vec3| PickupSpawn {
        kind: PickupKind::Ammo,
        base,
    };
    pickups.extend(centre_pickups.iter().map(|&b| ammo(b)));
    pickups.extend(half_pickups.iter().map(|&b| ammo(b)));
    pickups.extend(
        half_pickups
            .iter()
            .map(|&b| ammo(transform_point(symmetry, b))),
    );
    GeneratedMap {
        map_seed,
        id: level_id(map_seed),
        symmetry,
        width,
        depth,
        boxes,
        pieces,
        spawns: spawns(symmetry, depth, spawn_x),
        pickups,
        attempts: 0,
        fallback: false,
        has_verticality: half.iter().any(|p| p.kind == PieceKind::Platform),
        has_crawlspace: half.iter().any(|p| p.kind == PieceKind::CrawlRoof),
    }
}

/// The fixed, known-valid layout used when every attempt fails: a 48 x 56 m
/// arena with 180° symmetry, spawn cover, a centre wall and flank cover.
pub fn fallback(map_seed: u64) -> GeneratedMap {
    use PieceKind::*;
    let a = |k, c: (f64, f64, f64), s: (f64, f64, f64)| {
        Piece::aabb(k, Vec3::new(c.0, c.1, c.2), Vec3::new(s.0, s.1, s.2))
    };
    let centre = [a(FullWall, (0.0, 1.25, 0.0), (6.0, 2.5, 1.0))];
    let half = [
        // Spawn cover, beside spawn A at (0, 24).
        a(LowWall, (-4.0, 0.5, 22.0), (1.0, 1.0, 3.0)),
        a(Crate, (4.0, 0.625, 21.0), (1.25, 1.25, 1.25)),
        // Lane blocker on the spawn line.
        a(FullWall, (0.0, 1.25, 12.0), (6.0, 2.5, 1.0)),
        a(Pillar, (9.0, 1.5, 6.0), (1.0, 3.0, 1.0)),
        a(Crate, (-9.0, 0.625, 8.0), (1.25, 1.25, 1.25)),
        a(FullWall, (16.0, 1.25, 16.0), (1.0, 2.5, 6.0)),
        a(LowWall, (-15.0, 0.5, 14.0), (4.0, 1.0, 1.0)),
        a(FullWall, (-17.0, 1.25, 4.0), (1.0, 2.5, 5.0)),
        a(LowWall, (17.0, 0.5, 4.0), (1.0, 1.0, 4.0)),
    ];
    let mut m = assemble(
        map_seed,
        Symmetry::Rotate180,
        48.0,
        56.0,
        0.0,
        &centre,
        &half,
        &[Vec3::new(10.0, 0.0, 12.0)],
        &[],
    );
    m.fallback = true;
    m
}

/// Generate the map for `map_seed`.
pub fn generate(map_seed: u64) -> GeneratedMap {
    fallback(map_seed)
}
