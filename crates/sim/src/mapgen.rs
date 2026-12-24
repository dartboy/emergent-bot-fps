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
//! at the end. See `docs/archive/procedural-map-plan.md`.

use crate::level::{
    convex_radius, sensor_flags, GeneratorInfo, Level, Obb, Side, SpawnPoint, SurfaceKind, Symmetry,
};
use crate::math::{atan2, Basis, Vec3};
use crate::pickup::{PickupKind, PickupSpawn};

/// Generator version; part of every generated level id. Bump whenever the
/// output for any seed changes, so old recordings fail loudly.
pub const MAPGEN_VERSION: &str = "gen_v3";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MapProfile {
    #[default]
    Standard,
    Training,
}
impl MapProfile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Training => "training",
        }
    }
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Standard, Self::Training]
            .into_iter()
            .find(|v| v.name() == name)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PairMode {
    #[default]
    Mirrored,
    Any,
}
impl PairMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mirrored => "mirrored",
            Self::Any => "any",
        }
    }
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Mirrored, Self::Any]
            .into_iter()
            .find(|v| v.name() == name)
    }
}

impl MapGenParams {
    pub fn for_profile(p: MapProfile) -> MapGenParams {
        Self {
            size_min: if p == MapProfile::Training {
                20.0
            } else {
                40.0
            },
            ..Self::default()
        }
    }
}
pub fn generate_profile(map_seed: u64, profile: MapProfile) -> GeneratedMap {
    let m = report_for(map_seed, &MapGenParams::for_profile(profile), profile).map;
    debug_assert!(
        m.spawn_candidates.len() % 2 == 0
            && m.spawn_pairs.len() >= 2
            && m.spawn_pairs.iter().any(|&(i, j)| i ^ 1 == j),
        "{}: generated spawn layout lacks two pairs or a mirrored pair",
        m.id
    );
    m
}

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
    /// 0.9 m high, 0.2 m thick vault rail.
    Rail,
    /// 1.25 m crate.
    Crate,
    /// 2.5 m wall.
    FullWall,
    /// 1 x 3 x 1 m pillar.
    Pillar,
    /// Raised platform (top 0.75 - 1.5 m), always with a ramp.
    Platform,
    Bridge,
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
            PieceKind::Rail => 'i',
            PieceKind::Crate => 'c',
            PieceKind::FullWall => 'w',
            PieceKind::Pillar => 'p',
            PieceKind::Platform => 'f',
            PieceKind::Bridge => 'b',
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
            flags: sensor_flags(SurfaceKind::Cover, false),
            no_mantle: false,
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
    /// `gen_v3:<map seed as 16 hex digits>`.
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
    pub spawn_candidates: Vec<SpawnPoint>,
    pub spawn_pairs: Vec<(u16, u16)>,
    pub pickups: Vec<PickupSpawn>,
    /// Generation attempts used (1 = first try); `max_attempts` when the
    /// fallback layout was used.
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
            spawn_candidates: self.spawn_candidates,
            spawn_pairs: self.spawn_pairs,
            player_side: Some(side),
            generator: Some(GeneratorInfo {
                map_seed: self.map_seed,
                attempts: self.attempts,
                fallback: self.fallback,
                width: self.width,
                depth: self.depth,
            }),
        }
    }
}

/// Level id for a generated map seed.
pub fn level_id(map_seed: u64) -> String {
    format!("{MAPGEN_VERSION}:standard:{map_seed:016x}")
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
            flags: sensor_flags(kind, kind == SurfaceKind::Wall),
            no_mantle: kind == SurfaceKind::Wall,
        });
    };
    let (hx, hz) = (width * 0.5, depth * 0.5);
    let (wh, t) = (WALL_HEIGHT, WALL_THICKNESS);
    use SurfaceKind::*;
    add(
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(width, 1.0, depth),
        Floor,
    );
    add(
        Vec3::new(0.0, wh * 0.5, -hz - t * 0.5),
        Vec3::new(width + 2.0 * t, wh, t),
        Wall,
    );
    add(
        Vec3::new(0.0, wh * 0.5, hz + t * 0.5),
        Vec3::new(width + 2.0 * t, wh, t),
        Wall,
    );
    add(
        Vec3::new(-hx - t * 0.5, wh * 0.5, 0.0),
        Vec3::new(t, wh, depth),
        Wall,
    );
    add(
        Vec3::new(hx + t * 0.5, wh * 0.5, 0.0),
        Vec3::new(t, wh, depth),
        Wall,
    );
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
    let spawns = spawns(symmetry, depth, spawn_x);
    GeneratedMap {
        map_seed,
        id: level_id(map_seed),
        symmetry,
        width,
        depth,
        boxes,
        pieces,
        spawns,
        spawn_candidates: spawns.to_vec(),
        spawn_pairs: vec![(0, 1)],
        pickups,
        attempts: 0,
        fallback: false,
        has_verticality: half
            .iter()
            .chain(centre)
            .any(|p| p.kind == PieceKind::Platform),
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
        a(FullWall, (12.0, 1.25, 6.0), (8.0, 2.5, 1.0)),
        a(FullWall, (-6.0, 1.25, 17.0), (4.0, 2.5, 1.0)),
        a(Pillar, (-20.0, 1.5, 20.0), (1.0, PILLAR_HEIGHT, 1.0)),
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
    populate_spawns(&mut m, &MapGenParams::default(), &Tuning::default());
    m
}

// ---------------------------------------------------------------- generator

use crate::geom::{capsule_obb, ray_obb};
use crate::math::{cos, deg_to_rad, tan};
use crate::pawn::{EYE_FROM_TOP, RADIUS};
use crate::rng::{Rng, StreamKind};
use crate::tuning::Tuning;

/// Generator probabilities, sizes and validation thresholds. Movement limits
/// come from `Tuning::default()` (not live tuning), so a seed's map does not
/// change when the dev panel does; changing those defaults changes maps and
/// needs a `MAPGEN_VERSION` bump.
#[derive(Clone, Debug, PartialEq)]
pub struct MapGenParams {
    /// Arena interior width and depth: `size_min..=size_max` in `size_step`s.
    pub size_min: f64,
    pub size_max: f64,
    pub size_step: f64,
    /// Chance of 180° rotation (else mirror across z = 0).
    pub rotate_chance: f64,
    pub verticality_chance: f64,
    pub crawlspace_chance: f64,
    pub centre_feature_chance: f64,
    pub centre_pickup_chance: f64,
    /// Chance that spawn A is shifted off the centre line.
    pub spawn_offset_chance: f64,
    /// Chance of a second ammo pair.
    pub second_pickup_chance: f64,
    /// General cover pieces per 100 m² of the A half.
    pub density_min: f64,
    pub density_max: f64,
    /// Minimum walkable gap between pieces and from the outer walls.
    pub gap: f64,
    /// No box within this distance of a spawn.
    pub spawn_clear: f64,
    /// Some cover >= 1 m tall within this distance of each spawn.
    pub spawn_cover_radius: f64,
    /// Pickups at least this far from both spawns.
    pub pickup_spawn_distance: f64,
    /// Highest ledge counted as reachable by jumping.
    pub jump_reach: f64,
    /// Highest rise between neighbouring walk cells counted as walking.
    pub walk_rise: f64,
    /// Reject when more than this fraction of the eye-height lanes along the
    /// spawn axis run wall to wall unblocked.
    pub max_open_lane_fraction: f64,
    pub max_attempts: u32,
}

impl Default for MapGenParams {
    fn default() -> Self {
        MapGenParams {
            size_min: 40.0,
            size_max: 80.0,
            size_step: 4.0,
            rotate_chance: 0.5,
            verticality_chance: 0.8,
            crawlspace_chance: 0.7,
            centre_feature_chance: 0.75,
            centre_pickup_chance: 0.5,
            spawn_offset_chance: 0.5,
            second_pickup_chance: 0.5,
            density_min: 0.8,
            density_max: 1.4,
            gap: 1.5,
            spawn_clear: 2.0,
            spawn_cover_radius: 6.0,
            pickup_spawn_distance: 6.0,
            jump_reach: 0.9,
            walk_rise: 0.3,
            max_open_lane_fraction: 0.3,
            max_attempts: 32,
        }
    }
}

/// Vault rail height and thickness (general pieces, low-wall slot share).
pub const RAIL_HEIGHT: f64 = 0.9;
pub const RAIL_THICKNESS: f64 = 0.2;

/// Fixed ramp angles (degrees), well under the 46° floor limit.
pub const RAMP_ANGLES: [f64; 3] = [10.0, 15.0, 20.0];
/// Platform heights; the ones above `jump_reach` are ramp-only.
pub const PLATFORM_HEIGHTS: [f64; 4] = [0.75, 1.0, 1.25, 1.5];
pub const PILLAR_HEIGHT: f64 = 3.0;
pub const STEEP_RAMP_ANGLE: f64 = 35.0;
pub const RAMP_THICKNESS: f64 = 0.25;
/// Crawlspace inner width and wall thickness.
pub const CRAWL_WIDTH: f64 = 3.0;
pub const CRAWL_WALL: f64 = 0.5;

/// Why an attempt was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    SpawnCoverPlacement,
    SpawnClear,
    SpawnCover,
    LineOfSight,
    OpenLanes,
    Elevated,
    SpawnPairs,
    Unreachable,
    Pickups,
}

impl Reject {
    pub fn as_str(self) -> &'static str {
        match self {
            Reject::SpawnCoverPlacement => "spawn_cover_placement",
            Reject::SpawnClear => "spawn_clear",
            Reject::SpawnCover => "spawn_cover",
            Reject::LineOfSight => "line_of_sight",
            Reject::Elevated => "elevated",
            Reject::SpawnPairs => "spawn_pairs",
            Reject::OpenLanes => "open_lanes",
            Reject::Unreachable => "unreachable",
            Reject::Pickups => "pickups",
        }
    }
}

#[inline]
fn snap(v: f64) -> f64 {
    (v * 4.0).round() / 4.0
}

fn pick<T: Copy>(rng: &mut Rng, items: &[T]) -> T {
    items[(rng.next_u64() % items.len() as u64) as usize]
}

/// Multiples of `step` in `[lo, hi]`, uniformly.
fn steps(rng: &mut Rng, lo: f64, hi: f64, step: f64) -> f64 {
    let n = ((hi - lo) / step).round() as u64;
    lo + step * (rng.next_u64() % (n + 1)) as f64
}

fn overlaps(a: &Rect, b: &Rect) -> bool {
    a.x0 < b.x1 && b.x0 < a.x1 && a.z0 < b.z1 && b.z0 < a.z1
}

/// Seed salt for retry `attempt` (0 for the first attempt).
pub fn attempt_salt(attempt: u32) -> u64 {
    (attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Unit direction a ramp with quarter-turn yaw `q` rises toward.
fn rise_dir(q: u8) -> Vec3 {
    match q % 4 {
        0 => Vec3::new(0.0, 0.0, -1.0),
        1 => Vec3::new(-1.0, 0.0, 0.0),
        2 => Vec3::new(0.0, 0.0, 1.0),
        _ => Vec3::new(1.0, 0.0, 0.0),
    }
}

struct Builder<'a> {
    p: &'a MapGenParams,
    symmetry: Symmetry,
    width: f64,
    depth: f64,
    spawns: [Vec3; 2],
    /// Footprints of everything placed, mirrors included (S-invariant set).
    placed: Vec<Rect>,
    centre: Vec<Piece>,
    half: Vec<Piece>,
}

impl Builder<'_> {
    fn inside(&self, r: &Rect) -> bool {
        let (hx, hz) = (self.width * 0.5, self.depth * 0.5);
        r.x0 >= -hx && r.x1 <= hx && r.z0 >= -hz && r.z1 <= hz
    }

    /// Place a group of pieces (members may touch each other) if every member
    /// keeps the gap to everything placed, the walls and the spawns.
    fn try_group(&mut self, group: &[Piece], centre: bool) -> bool {
        let gap = self.p.gap;
        let mut fps = Vec::with_capacity(group.len());
        for piece in group {
            let fp = piece.footprint();
            let grown = fp.inflate(gap);
            if !self.inside(&grown) || (!centre && fp.z0 < gap * 0.5) {
                return false;
            }
            if self
                .spawns
                .iter()
                .any(|s| fp.distance_to(s.x, s.z) < self.p.spawn_clear)
            {
                return false;
            }
            if self.placed.iter().any(|r| overlaps(&grown, r)) {
                return false;
            }
            fps.push(fp);
        }
        for (piece, fp) in group.iter().zip(fps) {
            self.placed.push(fp);
            if centre {
                self.centre.push(*piece);
            } else {
                self.placed
                    .push(piece.transformed(self.symmetry).footprint());
                self.half.push(*piece);
            }
        }
        true
    }

    /// x on the spawn-to-spawn line at depth z.
    fn line_x(&self, z: f64) -> f64 {
        let (a, b) = (self.spawns[0], self.spawns[1]);
        a.x + (b.x - a.x) * (z - a.z) / (b.z - a.z)
    }

    fn random_center(&self, rng: &mut Rng, size: Vec3) -> (f64, f64) {
        let g = self.p.gap;
        let (hx, hz) = (size.x * 0.5, size.z * 0.5);
        let x = snap(rng.randf_range(-self.width * 0.5 + g + hx, self.width * 0.5 - g - hx));
        let z = snap(rng.randf_range(g * 0.5 + hz, self.depth * 0.5 - g - hz));
        (x, z)
    }
}

fn centre_feature(rng: &mut Rng) -> Vec<Piece> {
    use PieceKind::*;
    match rng.next_u64() % 3 {
        0 => {
            let d = pick(rng, &[2.5, 3.0]);
            [(-d, -d), (d, -d), (-d, d), (d, d)]
                .iter()
                .map(|&(x, z)| {
                    Piece::aabb(
                        Pillar,
                        Vec3::new(x, 1.5, z),
                        Vec3::new(1.0, PILLAR_HEIGHT, 1.0),
                    )
                })
                .collect()
        }
        1 => {
            let l = pick(rng, &[5.0, 6.0, 7.0]);
            vec![
                Piece::aabb(LowWall, Vec3::new(0.0, 0.5, 0.0), Vec3::new(l, 1.0, 1.0)),
                Piece::aabb(LowWall, Vec3::new(0.0, 0.5, 0.0), Vec3::new(1.0, 1.0, l)),
            ]
        }
        _ => {
            let l = pick(rng, &[4.0, 6.0, 8.0]);
            vec![Piece::aabb(
                FullWall,
                Vec3::new(0.0, 1.25, 0.0),
                Vec3::new(l, 2.5, 1.0),
            )]
        }
    }
}

/// A platform with one ramp on side `q` (the ramp rises toward `rise_dir(q)`).
pub fn platform_with_ramp(
    center: (f64, f64),
    size: (f64, f64),
    h: f64,
    q: u8,
    angle: f64,
    ramp_w: f64,
) -> [Piece; 2] {
    ramp_from(center, size, h, q, angle, ramp_w, 0.0)
}
fn ramp_from(
    (cx, cz): (f64, f64),
    size: (f64, f64),
    h: f64,
    q: u8,
    angle: f64,
    ramp_w: f64,
    base: f64,
) -> [Piece; 2] {
    let (pw, pd) = size;
    let platform = Piece::aabb(
        PieceKind::Platform,
        Vec3::new(cx, h * 0.5, cz),
        Vec3::new(pw, h, pd),
    );
    let u = -rise_dir(q);
    let edge = Vec3::new(cx + u.x * pw * 0.5, h, cz + u.z * pd * 0.5);
    let a = deg_to_rad(angle);
    // Top surface from the platform edge down to the floor, continued 0.5 m
    // under the floor so the low end has no lip.
    let run = (h - base) / tan(a) + 0.5;
    let mid = edge + u * (run * 0.5) - Vec3::UP * (run * 0.5 * tan(a));
    let mut ramp = Piece {
        kind: PieceKind::Ramp,
        center: mid,
        size: Vec3::new(ramp_w, RAMP_THICKNESS, run / cos(a)),
        yaw_q: q,
        pitch_deg: angle,
    };
    let n = ramp.basis().y;
    ramp.center = mid - n * (RAMP_THICKNESS * 0.5);
    [platform, ramp]
}

fn mesa(rng: &mut Rng, c: (f64, f64), size: f64, q: u8, tier: bool) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let back = -rise_dir(q);
    if tier {
        let offset = back * (size * 0.5 + 2.5);
        let lower = (c.0 + offset.x, c.1 + offset.z);
        pieces.extend(platform_with_ramp(
            lower,
            (5.0, 5.0),
            1.5,
            q,
            pick(rng, &RAMP_ANGLES),
            3.0,
        ));
    }
    pieces.extend(ramp_from(
        c,
        (size, size),
        PILLAR_HEIGHT,
        q,
        STEEP_RAMP_ANGLE,
        3.0,
        if tier { 1.5 } else { 0.0 },
    ));
    if size >= 5.0 {
        let lateral = Vec3::new(back.z, 0.0, -back.x);
        for side in [-1.0, 1.0].into_iter().take((rng.next_u64() % 3) as usize) {
            let center =
                Vec3::new(c.0, PILLAR_HEIGHT + 0.625, c.1) + lateral * (side * (size * 0.5 - 0.75));
            pieces.push(Piece::aabb(
                PieceKind::Crate,
                center,
                Vec3::new(1.25, 1.25, 1.25),
            ));
        }
    }
    pieces
}

/// Roof slab and two side walls with `clearance` underneath.
pub fn crawlspace(center: (f64, f64), len: f64, along_z: bool, clearance: f64) -> [Piece; 3] {
    let (cx, cz) = center;
    let outer = CRAWL_WIDTH + 2.0 * CRAWL_WALL;
    let off = (CRAWL_WIDTH + CRAWL_WALL) * 0.5;
    let sz = |w: f64, h: f64| {
        if along_z {
            Vec3::new(w, h, len)
        } else {
            Vec3::new(len, h, w)
        }
    };
    let at = |o: f64, y: f64| {
        if along_z {
            Vec3::new(cx + o, y, cz)
        } else {
            Vec3::new(cx, y, cz + o)
        }
    };
    [
        Piece::aabb(
            PieceKind::CrawlRoof,
            at(0.0, clearance + 0.25),
            sz(outer, 0.5),
        ),
        Piece::aabb(
            PieceKind::CrawlWall,
            at(-off, clearance * 0.5),
            sz(CRAWL_WALL, clearance),
        ),
        Piece::aabb(
            PieceKind::CrawlWall,
            at(off, clearance * 0.5),
            sz(CRAWL_WALL, clearance),
        ),
    ]
}

fn general_piece(rng: &mut Rng) -> Piece {
    use PieceKind::*;
    let r = rng.randf();
    let along_z = rng.randf() < 0.5;
    let wall = |l: f64, h: f64| {
        if along_z {
            Vec3::new(1.0, h, l)
        } else {
            Vec3::new(l, h, 1.0)
        }
    };
    let (kind, size) = if r < 0.2 {
        (LowWall, wall(steps(rng, 2.0, 4.0, 0.5), 1.0))
    } else if r < 0.3 {
        let l = steps(rng, 2.0, 5.0, 0.5);
        let size = if along_z {
            Vec3::new(RAIL_THICKNESS, RAIL_HEIGHT, l)
        } else {
            Vec3::new(l, RAIL_HEIGHT, RAIL_THICKNESS)
        };
        (Rail, size)
    } else if r < 0.55 {
        (Crate, Vec3::new(1.25, 1.25, 1.25))
    } else if r < 0.85 {
        (FullWall, wall(steps(rng, 3.0, 8.0, 0.5), 2.5))
    } else {
        (Pillar, Vec3::new(1.0, PILLAR_HEIGHT, 1.0))
    };
    Piece::aabb(kind, Vec3::new(0.0, size.y * 0.5, 0.0), size)
}

/// One generation attempt with the stream for `stream_seed`.
fn attempt(
    map_seed: u64,
    stream_seed: u64,
    p: &MapGenParams,
    t: &Tuning,
) -> Result<GeneratedMap, Reject> {
    let mut rng = Rng::stream(stream_seed, StreamKind::MapGen, 0);
    let symmetry = if rng.randf() < p.rotate_chance {
        Symmetry::Rotate180
    } else {
        Symmetry::MirrorZ
    };
    let mut width = steps(&mut rng, p.size_min, p.size_max, p.size_step);
    let mut depth = steps(&mut rng, p.size_min, p.size_max, p.size_step);
    if depth < width {
        core::mem::swap(&mut width, &mut depth);
    }
    let small = width <= 32.0;
    let has_vert = !small && rng.randf() < p.verticality_chance;
    let has_crawl = !small && rng.randf() < p.crawlspace_chance;
    let bridge = width >= 52.0 && has_vert && rng.randf() < 0.45;
    let has_centre = !small && !bridge && rng.randf() < p.centre_feature_chance;
    let centre_pickup = rng.randf() < p.centre_pickup_chance;
    let pickup_pairs = 1 + (rng.randf() < p.second_pickup_chance) as usize;
    let density = rng.randf_range(p.density_min, p.density_max);
    let spawn_x = if rng.randf() < p.spawn_offset_chance {
        snap(rng.randf_range(-width * 0.25, width * 0.25))
    } else {
        0.0
    };
    let sp = spawns(symmetry, depth, spawn_x);
    let mut b = Builder {
        p,
        symmetry,
        width,
        depth,
        spawns: [sp[0].pos, sp[1].pos],
        placed: Vec::new(),
        centre: Vec::new(),
        half: Vec::new(),
    };

    // Centre feature (S-invariant, emitted once).
    if has_centre {
        let f = centre_feature(&mut rng);
        b.try_group(&f, true);
    }

    if small {
        let z = snap(sp[0].pos.z * 0.4);
        b.try_group(
            &[Piece::aabb(
                PieceKind::FullWall,
                Vec3::new(snap(b.line_x(z)), 1.25, z),
                Vec3::new(5.0, 2.5, 1.0),
            )],
            false,
        );
    }
    // Spawn cover: beside spawn A, never on its line to the centre.
    let a = b.spawns[0];
    let first_side = if rng.randf() < 0.5 { -1.0 } else { 1.0 };
    let n_cover = 1 + (!small && rng.randf() < 0.5) as usize;
    for i in 0..n_cover {
        let side = if i == 0 { first_side } else { -first_side };
        let mut ok = false;
        for _ in 0..12 {
            let lat = snap(rng.randf_range(3.0, 5.0));
            let fwd = snap(rng.randf_range(0.0, 3.0));
            let size = if i == 0 {
                if small || rng.randf() < 0.6 {
                    Vec3::new(1.0, 1.0, steps(&mut rng, 2.0, 4.0, 0.5))
                } else {
                    Vec3::new(1.0, 2.5, 3.0)
                }
            } else if rng.randf() < 0.5 {
                Vec3::new(1.25, 1.25, 1.25)
            } else {
                Vec3::new(1.0, 1.0, steps(&mut rng, 2.0, 3.0, 0.5))
            };
            let kind = if size.y >= 2.5 {
                PieceKind::FullWall
            } else if size.y > 1.0 {
                PieceKind::Crate
            } else {
                PieceKind::LowWall
            };
            let c = Vec3::new(a.x + side * lat, size.y * 0.5, a.z - fwd);
            if b.try_group(&[Piece::aabb(kind, c, size)], false) {
                ok = true;
                break;
            }
        }
        if !ok && i == 0 {
            return Err(Reject::SpawnCoverPlacement);
        }
    }

    // Place both approaches atomically across the midline.
    if bridge {
        let half = mesa(&mut rng, (0.0, 8.0), 6.0, 0, false);
        let mut group = vec![Piece::aabb(
            PieceKind::Bridge,
            Vec3::new(0.0, PILLAR_HEIGHT - 0.25, 0.0),
            Vec3::new(2.0, 0.5, 10.0),
        )];
        group.extend_from_slice(&half);
        group.extend(half.iter().map(|q| q.transformed(symmetry)));
        b.try_group(&group, true);
    }
    // Verticality: platforms, each with a ramp.
    if has_vert {
        let n = 1 + (width * depth > 3600.0 && rng.randf() < 0.5) as usize;
        for _ in 0..n {
            let tall = !bridge && rng.randf() < 0.65;
            let tier = tall && width >= 44.0 && rng.randf() < 0.5;
            for _ in 0..20 {
                let pw = steps(&mut rng, 4.0, 7.0, 0.5);
                let pd = steps(&mut rng, 4.0, 7.0, 0.5);
                let h = pick(&mut rng, &PLATFORM_HEIGHTS);
                let angle = pick(&mut rng, &RAMP_ANGLES);
                let q = (rng.next_u64() % 4) as u8;
                let ramp_w = pick(&mut rng, &[2.5, 3.0]);
                let c = b.random_center(&mut rng, Vec3::new(pw, h, pd));
                let g = if tall {
                    mesa(&mut rng, c, pw, q, tier)
                } else {
                    platform_with_ramp(c, (pw, pd), h, q, angle, ramp_w).to_vec()
                };
                if b.try_group(&g, false) {
                    break;
                }
            }
        }
    }

    // Crawlspace.
    if has_crawl {
        let clearance = snap(t.crouch_height + 0.15);
        for _ in 0..20 {
            let len = steps(&mut rng, 4.0, 8.0, 0.5);
            let along_z = rng.randf() < 0.5;
            let outer = CRAWL_WIDTH + 2.0 * CRAWL_WALL;
            let size = if along_z {
                Vec3::new(outer, 1.0, len)
            } else {
                Vec3::new(len, 1.0, outer)
            };
            let c = b.random_center(&mut rng, size);
            if b.try_group(&crawlspace(c, len, along_z, clearance), false) {
                break;
            }
        }
    }

    // General cover up to the rolled density.
    let target = (width * depth * 0.5 / 100.0 * density) as usize;
    let target = target.saturating_sub(b.half.len()).max(1);
    let mut placed = 0;
    let mut tries = target * 8;
    while placed < target && tries > 0 {
        tries -= 1;
        let mut piece = if small {
            let (kind, size) = if placed == 0 || rng.randf() < 0.4 {
                (PieceKind::Pillar, Vec3::new(1.0, PILLAR_HEIGHT, 1.0))
            } else {
                (PieceKind::FullWall, Vec3::new(4.0, 2.5, 1.0))
            };
            Piece::aabb(kind, Vec3::UP * (size.y * 0.5), size)
        } else {
            general_piece(&mut rng)
        };
        let (x, z) = b.random_center(&mut rng, piece.size);
        piece.center.x = x;
        piece.center.z = z;
        if b.try_group(&[piece], false) {
            placed += 1;
        }
    }

    let build = |b: &Builder| {
        assemble(
            map_seed,
            symmetry,
            width,
            depth,
            spawn_x,
            &b.centre,
            &b.half,
            &[],
            &[],
        )
    };
    let mut map = build(&b);

    // Repair: break up the widest run of open lanes with a tall piece.
    for _ in 0..16 {
        let l = lanes(&map, t);
        let open = l.iter().filter(|x| x.1).count();
        if open as f64 <= p.max_open_lane_fraction * l.len() as f64 {
            break;
        }
        let (mut best, mut run_start, mut best_len) = (0, 0, 0);
        for (i, lane) in l.iter().enumerate() {
            if !lane.1 {
                run_start = i + 1;
            } else if i + 1 - run_start > best_len {
                best_len = i + 1 - run_start;
                best = run_start;
            }
        }
        let (lo, hi) = (l[best].0, l[best + best_len - 1].0);
        let x_mid = if best_len > 3 {
            snap(rng.randf_range(lo + 2.0, hi - 2.0))
        } else {
            (lo + hi) * 0.5
        };
        let len = (best_len as f64 * 2.0).clamp(1.0, 6.0);
        let size = if len <= 1.0 {
            Vec3::new(1.0, PILLAR_HEIGHT, 1.0)
        } else {
            Vec3::new(len, 2.5, 1.0)
        };
        let kind = if len <= 1.0 {
            PieceKind::Pillar
        } else {
            PieceKind::FullWall
        };
        let mut done = false;
        for _ in 0..8 {
            let (_, z) = b.random_center(&mut rng, size);
            let c = Vec3::new(snap(x_mid), size.y * 0.5, z);
            if b.try_group(&[Piece::aabb(kind, c, size)], false) {
                done = true;
                break;
            }
        }
        if done {
            map = build(&b);
        }
    }

    // Repair: block the spawn-to-spawn line with a wall if nothing does.
    if spawn_los_clear(&map, t) {
        let mut z = snap(a.z - 5.0);
        let mut fixed = false;
        while z >= 3.0 && !fixed {
            let x = snap(b.line_x(z));
            let len = pick(&mut rng, &[4.0, 5.0, 6.0]);
            let w = Piece::aabb(
                PieceKind::FullWall,
                Vec3::new(x, 1.25, z),
                Vec3::new(len, 2.5, 1.0),
            );
            if b.try_group(&[w], false) {
                map = build(&b);
                fixed = !spawn_los_clear(&map, t);
            }
            z -= 1.0;
        }
        if !fixed {
            return Err(Reject::LineOfSight);
        }
    }

    // Pickups on reachable floor or platform tops in the A half.
    let grid = WalkGrid::build(&map.boxes, width, depth, t);
    let start = grid
        .node_at(map.spawns[0].pos, 0.3)
        .ok_or(Reject::Unreachable)?;
    let reach = grid.reachable(start, p);
    let sb = map.spawns[1].pos;
    let far = |x: f64, z: f64| {
        let d = |s: Vec3| ((s.x - x) * (s.x - x) + (s.z - z) * (s.z - z)).sqrt();
        d(a) >= p.pickup_spawn_distance && d(sb) >= p.pickup_spawn_distance
    };
    let mut candidates = Vec::new();
    for (n, &r) in reach.iter().enumerate() {
        if !r || grid.crouch_only[n] {
            continue;
        }
        let (x, z) = grid.node_xz(n);
        if z >= 1.5 && far(x, z) {
            candidates.push(Vec3::new(x, grid.heights[n], z));
        }
    }
    let mut half_pickups: Vec<Vec3> = Vec::new();
    for _ in 0..pickup_pairs {
        for _ in 0..30 {
            if candidates.is_empty() {
                break;
            }
            let c = candidates[(rng.next_u64() % candidates.len() as u64) as usize];
            let mc = transform_point(symmetry, c);
            let clear = (mc - c).horizontal().length() >= 8.0
                && half_pickups.iter().all(|&q| {
                    let mq = transform_point(symmetry, q);
                    (q - c).horizontal().length() >= 8.0 && (mq - c).horizontal().length() >= 8.0
                });
            if clear {
                half_pickups.push(c);
                break;
            }
        }
    }
    if half_pickups.is_empty() {
        return Err(Reject::Pickups);
    }
    let mut centre_pickups = Vec::new();
    if centre_pickup {
        let free = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)]
            .iter()
            .all(|&(x, z)| {
                grid.node_at(Vec3::new(x, 0.0, z), 0.05)
                    .is_some_and(|n| reach[n] && !grid.crouch_only[n])
            });
        if free {
            centre_pickups.push(Vec3::ZERO);
        }
    }
    let mut map = assemble(
        map_seed,
        symmetry,
        width,
        depth,
        spawn_x,
        &b.centre,
        &b.half,
        &half_pickups,
        &centre_pickups,
    );
    populate_spawns(&mut map, p, t);
    validate(&map, p, t)?;
    Ok(map)
}

/// Result of `generate_report`: the map plus every rejected attempt's reason.
pub struct Report {
    pub map: GeneratedMap,
    pub rejects: Vec<Reject>,
}

/// Generate the map for `map_seed` with default parameters.
pub fn generate(map_seed: u64) -> GeneratedMap {
    generate_profile(map_seed, MapProfile::Standard)
}

/// Generate with explicit parameters, keeping rejection reasons. Attempt `i`
/// uses the stream for `map_seed ^ attempt_salt(i)`; when every attempt is
/// rejected the result is the fixed `fallback` layout.
pub fn generate_report(map_seed: u64, p: &MapGenParams) -> Report {
    let profile = if p.size_min < 40.0 {
        MapProfile::Training
    } else {
        MapProfile::Standard
    };
    report_for(map_seed, p, profile)
}

fn report_for(map_seed: u64, p: &MapGenParams, profile: MapProfile) -> Report {
    let t = Tuning::default();
    let id = format!("{MAPGEN_VERSION}:{}:{map_seed:016x}", profile.name());
    let mut rejects = Vec::new();
    for i in 0..p.max_attempts {
        match attempt(map_seed, map_seed ^ attempt_salt(i), p, &t) {
            Ok(mut m) => {
                m.id = id;
                m.attempts = i + 1;
                return Report { map: m, rejects };
            }
            Err(r) => rejects.push(r),
        }
    }
    let mut m = fallback(map_seed);
    m.id = id;
    m.attempts = p.max_attempts;
    Report { map: m, rejects }
}

// ---------------------------------------------------------------- validation

/// Eye points of a spawn: standing and crouched, each with a ±0.5 m lateral fan.
fn spawn_eyes(from: Vec3, to: Vec3, t: &Tuning) -> [Vec3; 6] {
    let d = (to - from).horizontal().normalized();
    let side = Vec3::new(-d.z, 0.0, d.x) * 0.5;
    let stand = Vec3::UP * (t.stand_height - EYE_FROM_TOP);
    let crouch = Vec3::UP * (t.crouch_height - EYE_FROM_TOP);
    [
        from + stand,
        from + stand + side,
        from + stand - side,
        from + crouch,
        from + crouch + side,
        from + crouch - side,
    ]
}

fn segment_blocked(boxes: &[Obb], from: Vec3, to: Vec3) -> bool {
    let d = to - from;
    let len = d.length();
    let dir = d / len;
    boxes.iter().any(|b| ray_obb(from, dir, len, b).is_some())
}

/// True when some eye-to-eye ray between the two spawns is unobstructed.
pub fn spawn_los_clear(m: &GeneratedMap, t: &Tuning) -> bool {
    visible(&m.boxes, m.spawns[0].pos, m.spawns[1].pos, t)
}
pub fn visible(boxes: &[Obb], a: Vec3, b: Vec3, t: &Tuning) -> bool {
    let ea = spawn_eyes(a, b, t);
    let eb = spawn_eyes(b, a, t);
    ea.iter()
        .any(|&x| eb.iter().any(|&y| !segment_blocked(boxes, x, y)))
}

/// Eye-height lanes along z, every 2 m across the width, skipping the strips
/// beside the side walls where the wall gap keeps pieces out (x = -w/2 + 2.5,
/// +4.5, ...): `(x, open)` where open means it runs wall to wall unblocked.
pub fn lanes(m: &GeneratedMap, t: &Tuning) -> Vec<(f64, bool)> {
    let y = t.stand_height - EYE_FROM_TOP;
    let (hx, hz) = (m.width * 0.5, m.depth * 0.5);
    let mut out = Vec::new();
    let mut x = -hx + 2.5;
    while x <= hx - 2.5 {
        let from = Vec3::new(x, y, hz - 0.25);
        let to = Vec3::new(x, y, -hz + 0.25);
        out.push((x, !segment_blocked(&m.boxes, from, to)));
        x += 2.0;
    }
    out
}

/// Fraction of `lanes` that are open.
pub fn open_lane_fraction(m: &GeneratedMap, t: &Tuning) -> f64 {
    let l = lanes(m, t);
    l.iter().filter(|x| x.1).count() as f64 / l.len().max(1) as f64
}

fn candidate(m: &GeneratedMap, v: Vec3, p: &MapGenParams) -> Result<(), Reject> {
    let radius = p.spawn_cover_radius.min(m.width * 0.2);
    if v.x.abs() > m.width * 0.5 - p.spawn_clear || v.z.abs() > m.depth * 0.5 - p.spawn_clear {
        return Err(Reject::SpawnClear);
    }
    let mut covered = false;
    for q in &m.pieces {
        let dist = q.footprint().distance_to(v.x, v.z);
        if dist < p.spawn_clear - 1e-9 {
            return Err(Reject::SpawnClear);
        }
        covered |= dist <= radius && q.size.y >= 1.0 && q.center.y - q.size.y * 0.5 <= 0.0;
    }
    if !covered {
        return Err(Reject::SpawnCover);
    }
    if m.pickups
        .iter()
        .any(|k| (k.base - v).horizontal().length() < p.pickup_spawn_distance)
    {
        return Err(Reject::Pickups);
    }
    Ok(())
}

fn valid_pair(m: &GeneratedMap, a: Vec3, b: Vec3, t: &Tuning) -> bool {
    let diagonal = Vec3::new(m.width, 0.0, m.depth).length();
    (a - b).horizontal().length() >= (0.45 * diagonal).max(10.0) && !visible(&m.boxes, a, b, t)
}

// Even indices lie on A, adjacent odd indices are their counterparts.
fn populate_spawns(m: &mut GeneratedMap, p: &MapGenParams, t: &Tuning) {
    let mut rng = Rng::stream(
        if m.fallback { 7 } else { m.map_seed },
        StreamKind::MapGen,
        1,
    );
    for _ in 0..192 {
        if m.spawn_candidates.len() == 16 {
            break;
        }
        let a = Vec3::new(
            snap(rng.randf_range(-m.width * 0.5 + 2.0, m.width * 0.5 - 2.0)),
            SPAWN_Y,
            snap(rng.randf_range(m.depth * 0.2, m.depth * 0.5 - 2.0)),
        );
        if m.spawn_candidates
            .iter()
            .any(|s| (s.pos - a).length() < 2.0)
            || candidate(m, a, p).is_err()
        {
            continue;
        }
        let b = transform_point(m.symmetry, a);
        m.spawn_candidates.extend([
            SpawnPoint {
                pos: a,
                yaw: yaw_toward(a, b),
            },
            SpawnPoint {
                pos: b,
                yaw: yaw_toward(b, a),
            },
        ]);
    }
    m.spawn_pairs.clear();
    for i in (0..m.spawn_candidates.len()).step_by(2) {
        for j in (1..m.spawn_candidates.len()).step_by(2) {
            if valid_pair(m, m.spawn_candidates[i].pos, m.spawn_candidates[j].pos, t) {
                m.spawn_pairs.push((i as u16, j as u16))
            }
        }
    }
}

/// Check every published start and the geometry it depends on.
pub fn validate(m: &GeneratedMap, p: &MapGenParams, t: &Tuning) -> Result<(), Reject> {
    let c = &m.spawn_candidates;
    if !(6..=16).contains(&c.len())
        || c.len() % 2 != 0
        || m.spawn_pairs.len() < 2
        || !m.spawn_pairs.iter().any(|&(i, j)| i ^ 1 == j)
    {
        return Err(Reject::SpawnPairs);
    }
    for (i, s) in c.iter().enumerate() {
        candidate(m, s.pos, p)?;
        if transform_point(m.symmetry, s.pos) != c[i ^ 1].pos {
            return Err(Reject::SpawnPairs);
        }
    }
    for &(i, j) in &m.spawn_pairs {
        let (Some(a), Some(b)) = (c.get(i as usize), c.get(j as usize)) else {
            return Err(Reject::SpawnPairs);
        };
        if !valid_pair(m, a.pos, b.pos, t) {
            return Err(Reject::LineOfSight);
        }
    }
    if spawn_los_clear(m, t) {
        return Err(Reject::LineOfSight);
    }
    if open_lane_fraction(m, t) > p.max_open_lane_fraction {
        return Err(Reject::OpenLanes);
    }
    let grid = WalkGrid::build(&m.boxes, m.width, m.depth, t);
    let node = |v: Vec3| grid.node_at(v, 0.3).ok_or(Reject::Unreachable);
    let (na, nb) = (node(m.spawns[0].pos)?, node(m.spawns[1].pos)?);
    if grid.crouch_only[na] || grid.crouch_only[nb] {
        return Err(Reject::SpawnClear);
    }
    let ra = grid.reachable(na, p);
    let rb = grid.reachable(nb, p);
    if !ra[nb] || !rb[na] {
        return Err(Reject::Unreachable);
    }

    let reverse = grid.flood(na, p, true);
    for s in c {
        let n = node(s.pos)?;
        if !ra[n] || !reverse[n] || grid.crouch_only[n] {
            return Err(Reject::Unreachable);
        }
    }
    // Sample unobstructed floor positions on a 5 by 5 lattice.
    let mut targets = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let v = Vec3::new(
                m.width * (i as f64 - 2.0) / 5.0,
                0.0,
                m.depth * (j as f64 - 2.0) / 5.0,
            );
            if grid.node_at(v, 0.01).is_some() {
                targets.push(v + Vec3::UP * 0.1)
            }
        }
    }
    for piece in m.pieces.iter().filter(|q| {
        matches!(q.kind, PieceKind::Platform | PieceKind::Bridge) && q.top() == PILLAR_HEIGHT
    }) {
        let f = piece.footprint();
        let mut found = false;
        for (n, &h) in grid.heights.iter().enumerate() {
            if h != PILLAR_HEIGHT {
                continue;
            }
            let (x, z) = grid.node_xz(n);
            if f.distance_to(x, z) > 0.0 {
                continue;
            }
            found = true;
            if !ra[n] || !rb[n] {
                return Err(Reject::Unreachable);
            }
        }
        if !found {
            return Err(Reject::Unreachable);
        }
    }
    // Include isolated pillar tops in the visibility budget as well.
    for (n, &h) in grid.heights.iter().enumerate() {
        if h != PILLAR_HEIGHT || grid.crouch_only[n] {
            continue;
        }
        let (x, z) = grid.node_xz(n);
        let eye = Vec3::new(x, h + t.stand_height - EYE_FROM_TOP, z);
        let visible = targets
            .iter()
            .filter(|&&v| !segment_blocked(&m.boxes, eye, v))
            .count();
        if visible * 5 >= targets.len() * 4 {
            return Err(Reject::Elevated);
        }
    }
    for k in &m.pickups {
        let n = grid.node_at(k.base, 0.3).ok_or(Reject::Pickups)?;
        if !ra[n] || !rb[n] {
            return Err(Reject::Pickups);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- walk grid

/// Feet lift used when testing clearance above a surface.
const LIFT: f64 = 0.06;

/// Walkability over 0.5 m cells: each cell holds one node per standable
/// surface height (floor, box tops, ramp surfaces) where a crouched pawn fits.
#[derive(Clone, Debug)]
pub struct WalkGrid {
    pub cell: f64,
    pub x0: f64,
    pub z0: f64,
    pub nx: usize,
    pub nz: usize,
    /// Nodes of cell `c` are `start[c]..start[c + 1]`.
    pub start: Vec<u32>,
    pub heights: Vec<f64>,
    /// Only a crouched pawn fits here.
    pub crouch_only: Vec<bool>,
    /// Cell index of each node.
    pub node_cell: Vec<u32>,
    ramp: Vec<Option<(u32, Vec3)>>,
}

impl WalkGrid {
    pub fn build(boxes: &[Obb], width: f64, depth: f64, t: &Tuning) -> WalkGrid {
        let cell = 0.5;
        let (x0, z0) = (-width * 0.5, -depth * 0.5);
        let nx = (width / cell).round() as usize;
        let nz = (depth / cell).round() as usize;
        let ncell = nx * nz;
        // Boxes near each cell (CSR), floor (box 0) excluded.
        let reach = RADIUS + cell * 0.5 + 0.05;
        let range = |b: &Obb| {
            let h = world_half(b);
            let ci = |v: f64, o: f64, n: usize| {
                (((v - o) / cell).floor().max(0.0) as usize).min(n.saturating_sub(1))
            };
            (
                ci(b.center.x - h.x - reach, x0, nx),
                ci(b.center.x + h.x + reach, x0, nx),
                ci(b.center.z - h.z - reach, z0, nz),
                ci(b.center.z + h.z + reach, z0, nz),
            )
        };
        let mut count = vec![0u32; ncell + 1];
        for b in boxes.iter().skip(1) {
            let (i0, i1, j0, j1) = range(b);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    count[j * nx + i + 1] += 1;
                }
            }
        }
        for c in 0..ncell {
            count[c + 1] += count[c];
        }
        let mut fill = count.clone();
        let mut list = vec![0u32; count[ncell] as usize];
        for (bi, b) in boxes.iter().enumerate().skip(1) {
            let (i0, i1, j0, j1) = range(b);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let c = j * nx + i;
                    list[fill[c] as usize] = bi as u32;
                    fill[c] += 1;
                }
            }
        }

        let r = RADIUS;
        let fits = |near: &[u32], feet: Vec3, h: f64| {
            let p0 = feet + Vec3::UP * r;
            let p1 = feet + Vec3::UP * (h - r);
            near.iter()
                .all(|&bi| capsule_obb(p0, p1, r, &boxes[bi as usize]).distance > 0.0)
        };
        let mut g = WalkGrid {
            cell,
            x0,
            z0,
            nx,
            nz,
            start: Vec::with_capacity(ncell + 1),
            heights: Vec::new(),
            crouch_only: Vec::new(),
            node_cell: Vec::new(),
            ramp: Vec::new(),
        };
        let mut cand: Vec<(f64, Option<(u32, Vec3)>)> = Vec::new();
        for c in 0..ncell {
            g.start.push(g.heights.len() as u32);
            let (x, z) = g.cell_xz(c);
            let near = &list[count[c] as usize..count[c + 1] as usize];
            cand.clear();
            cand.push((0.0, None));
            for &bi in near {
                let b = &boxes[bi as usize];
                if b.kind == SurfaceKind::Wall {
                    continue;
                }
                if b.basis == Basis::IDENTITY {
                    if (x - b.center.x).abs() <= b.half.x && (z - b.center.z).abs() <= b.half.z {
                        cand.push((b.center.y + b.half.y, None));
                    }
                } else if b.basis.y.y > cos(deg_to_rad(46.0)) {
                    let by = b.basis.y;
                    let (dx, dz) = (x - b.center.x, z - b.center.z);
                    let dy = (b.half.y - by.x * dx - by.z * dz) / by.y;
                    let d = Vec3::new(dx, dy, dz);
                    if d.dot(b.basis.x).abs() <= b.half.x
                        && d.dot(b.basis.z).abs() <= b.half.z
                        && b.center.y + dy > 0.02
                    {
                        cand.push((b.center.y + dy, (by.y < 0.999).then_some((bi, by))));
                    }
                }
            }
            for (k, &(h, ramp)) in cand.iter().enumerate() {
                if cand[..k].iter().any(|&(o, _)| (o - h).abs() < 0.01) {
                    continue;
                }
                // Raise the capsule enough for its rounded foot to touch the slope.
                let lift = ramp.map_or(LIFT, |(_, normal)| LIFT + r * (1.0 / normal.y - 1.0));
                let feet = Vec3::new(x, h + lift, z);
                if !fits(near, feet, t.crouch_height) {
                    continue;
                }
                let stand = fits(near, feet, t.stand_height);
                g.heights.push(h);
                g.ramp.push(ramp);
                g.crouch_only.push(!stand);
                g.node_cell.push(c as u32);
            }
        }
        g.start.push(g.heights.len() as u32);
        g
    }

    pub fn cell_xz(&self, c: usize) -> (f64, f64) {
        let (i, j) = (c % self.nx, c / self.nx);
        (
            self.x0 + (i as f64 + 0.5) * self.cell,
            self.z0 + (j as f64 + 0.5) * self.cell,
        )
    }

    pub fn node_xz(&self, n: usize) -> (f64, f64) {
        self.cell_xz(self.node_cell[n] as usize)
    }

    pub fn cell_at(&self, x: f64, z: f64) -> Option<usize> {
        let i = ((x - self.x0) / self.cell).floor();
        let j = ((z - self.z0) / self.cell).floor();
        if i < 0.0 || j < 0.0 || i as usize >= self.nx || j as usize >= self.nz {
            return None;
        }
        Some(j as usize * self.nx + i as usize)
    }

    /// The node of `p`'s cell whose surface is closest to `p.y` (within `tol`).
    pub fn node_at(&self, p: Vec3, tol: f64) -> Option<usize> {
        let c = self.cell_at(p.x, p.z)?;
        (self.start[c] as usize..self.start[c + 1] as usize)
            .filter(|&n| (self.heights[n] - p.y).abs() <= tol)
            .min_by(|&a, &b| {
                (self.heights[a] - p.y)
                    .abs()
                    .total_cmp(&(self.heights[b] - p.y).abs())
            })
    }

    /// Breadth-first reachability from `start`: walk between neighbours when
    /// the rise is at most `walk_rise` or follows a ramp plane, jump up to `jump_reach` when
    /// neither end is crouch-only, drop down any height.
    pub fn reachable(&self, start: usize, p: &MapGenParams) -> Vec<bool> {
        self.flood(start, p, false)
    }

    fn flood(&self, start: usize, p: &MapGenParams, reverse: bool) -> Vec<bool> {
        self.distances(start, p, reverse)
            .into_iter()
            .map(|d| d != u32::MAX)
            .collect()
    }

    /// Directed shortest paths in cell steps. Reverse gives distance *to* start.
    pub fn distances(&self, start: usize, p: &MapGenParams, reverse: bool) -> Vec<u32> {
        self.paths_with_parents(start, p, reverse, None)
    }
    pub(crate) fn paths_with_parents(
        &self,
        start: usize,
        p: &MapGenParams,
        reverse: bool,
        mut parents: Option<&mut [usize]>,
    ) -> Vec<u32> {
        let mut seen = vec![u32::MAX; self.heights.len()];
        let mut queue = std::collections::VecDeque::new();
        seen[start] = 0;
        queue.push_back(start);
        while let Some(a) = queue.pop_front() {
            let c = self.node_cell[a] as usize;
            let (i, j) = (c % self.nx, c / self.nx);
            let mut nbrs = [usize::MAX; 4];
            if i > 0 {
                nbrs[0] = c - 1;
            }
            if i + 1 < self.nx {
                nbrs[1] = c + 1;
            }
            if j > 0 {
                nbrs[2] = c - self.nx;
            }
            if j + 1 < self.nz {
                nbrs[3] = c + self.nx;
            }
            for nc in nbrs.into_iter().filter(|&n| n != usize::MAX) {
                for b in self.start[nc] as usize..self.start[nc + 1] as usize {
                    if seen[b] != u32::MAX {
                        continue;
                    }
                    let (src, dst) = if reverse { (b, a) } else { (a, b) };
                    let rise = self.heights[dst] - self.heights[src];
                    if let Some((id, normal)) = self.ramp[src].or(self.ramp[dst]) {
                        let (x, z) = self.node_xz(src);
                        let (u, v) = self.node_xz(dst);
                        let slope = -((u - x) * normal.x + (v - z) * normal.z) / normal.y;
                        // Interior edges follow one plane. Ends can meet a flat landing
                        // partway through a cell. Never step through a side edge.
                        if self.ramp[src]
                            .zip(self.ramp[dst])
                            .is_some_and(|(_, other)| other.0 != id)
                            || (rise.abs() > 1e-6
                                && (slope * rise <= 0.0 || rise.abs() > slope.abs() + 1e-6))
                        {
                            continue;
                        }
                        if let Some(prev) = parents.as_mut() {
                            prev[b] = a;
                        }
                        seen[b] = seen[a] + 1;
                        queue.push_back(b);
                        continue;
                    }
                    let jump = !self.crouch_only[a] && !self.crouch_only[b];
                    if rise <= p.walk_rise || (jump && rise <= p.jump_reach) {
                        if let Some(prev) = parents.as_mut() {
                            prev[b] = a;
                        }
                        seen[b] = seen[a] + 1;
                        queue.push_back(b);
                    }
                }
            }
        }
        seen
    }
}
