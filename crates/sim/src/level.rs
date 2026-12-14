//! Static level geometry: oriented boxes with stable IDs.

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
    pub const OBJECTIVE: u8 = 1 << 1;
    pub const AMMO: u8 = 1 << 0;
}

/// An oriented box collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb {
    pub id: u32,
    pub center: Vec3,
    pub half: Vec3,
    pub basis: Basis,
    /// Edge rounding used by movement collision:
    /// `min(0.04, shortest half extent * 0.08)`. Faces are unaffected; shots
    /// use the exact box.
    pub convex_radius: f64,
    pub kind: SurfaceKind,
    /// Static object flags. Walkability is per fragment and derived from the
    /// surface normal by consumers, so it is not set here. `CLIMBABLE` is
    /// set on cover that does not carry `no_mantle` (see `sensor_flags`).
    pub flags: u8,
    /// Traversal (vault, mantle, climb) never uses this box.
    pub no_mantle: bool,
}

impl Obb {
    #[inline]
    pub fn to_local(&self, p: Vec3) -> Vec3 {
        self.basis.to_local(p - self.center)
    }
}

/// Sensor flags for a static box: cover that traversal may use is
/// `CLIMBABLE`. Floors and outer walls never are.
pub fn sensor_flags(kind: SurfaceKind, no_mantle: bool) -> u8 {
    if kind == SurfaceKind::Cover && !no_mantle {
        flags::CLIMBABLE
    } else {
        0
    }
}

/// Edge radius of 0.04, limited to 0.08 of the shortest half extent.
pub fn convex_radius(half: Vec3) -> f64 {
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
    Random = 4,
}

/// One of the two spawns of a generated map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Side {
    A = 0,
    B = 1,
}

impl Side {
    pub fn other(self) -> Side {
        match self {
            Side::A => Side::B,
            Side::B => Side::A,
        }
    }
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Side::A => "A",
            Side::B => "B",
        }
    }
}

/// How a generated map's B half is derived from its A half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Symmetry {
    /// 180° point rotation about the centre: (x, z) -> (-x, -z).
    Rotate180,
    /// Mirror across the z = 0 midline: (x, z) -> (x, -z).
    MirrorZ,
}

use crate::mapgen::{MapProfile, PairMode};

impl MapSpec {
    /// `{"kind":"arena"}` or
    /// `{"kind":"generated","map_seed":"<decimal u64>","side":"A"}`. The seed
    /// is a string so JavaScript never rounds it through an f64.
    pub fn to_json(&self) -> String {
        match *self {
            MapSpec::Arena => "{\"kind\":\"arena\"}".to_string(),
            MapSpec::Generated {
                map_seed,
                player_side,
                profile,
                pair_mode,
            } => format!(
                "{{\"kind\":\"generated\",\"map_seed\":\"{map_seed}\",\"side\":\"{}\",\"profile\":\"{}\",\"pair_mode\":\"{}\"}}",
                player_side.as_str(),
                profile.name(),
                pair_mode.name()
            ),
        }
    }

    /// Build a spec from its parts as `to_json` writes them (`map_seed` as a
    /// decimal or `0x` hex string, side `A` or `B`).
    pub fn from_parts(
        kind: &str,
        map_seed: Option<&str>,
        side: Option<&str>,
    ) -> Result<MapSpec, String> {
        Self::from_options(kind, map_seed, side, None, None)
    }

    pub fn from_options(
        kind: &str,
        map_seed: Option<&str>,
        side: Option<&str>,
        profile: Option<&str>,
        pair_mode: Option<&str>,
    ) -> Result<MapSpec, String> {
        match kind {
            "arena" => Ok(MapSpec::Arena),
            "generated" => {
                let s = map_seed.ok_or("generated map without map_seed")?.trim();
                let map_seed = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                    Some(h) => u64::from_str_radix(h, 16),
                    None => s.parse(),
                }
                .map_err(|_| format!("bad map_seed {s:?}"))?;
                let player_side = match side.unwrap_or("A") {
                    "A" | "a" => Side::A,
                    "B" | "b" => Side::B,
                    x => return Err(format!("bad side {x:?}")),
                };
                Ok(MapSpec::Generated {
                    profile: MapProfile::from_name(profile.unwrap_or("standard"))
                        .ok_or("bad map profile")?,
                    pair_mode: PairMode::from_name(pair_mode.unwrap_or("mirrored"))
                        .ok_or("bad pair_mode")?,
                    map_seed,
                    player_side,
                })
            }
            k => Err(format!("unknown map kind {k:?}")),
        }
    }
}

impl Symmetry {
    pub fn as_str(self) -> &'static str {
        match self {
            Symmetry::Rotate180 => "rotate180",
            Symmetry::MirrorZ => "mirror_z",
        }
    }
}

/// Which level a world is built on. Recorded with sessions so replays rebuild
/// the same map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MapSpec {
    /// The hand-built `arena_v1` playground (player + five dummies).
    #[default]
    Arena,
    /// A procedurally generated symmetric 1v1 arena (`crate::mapgen`).
    Generated {
        map_seed: u64,
        player_side: Side,
        profile: MapProfile,
        pair_mode: PairMode,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    /// `arena_v1`, or `gen_v3:<profile>:<map seed hex>` for generated maps.
    pub id: String,
    pub boxes: Vec<Obb>,
    pub player_spawn: SpawnPoint,
    pub dummy_spawns: Vec<(SpawnPoint, ScriptMode)>,
    pub pickup_spawns: Vec<PickupSpawn>,
    /// Generated maps only.
    pub symmetry: Option<Symmetry>,
    /// Reference pair for generated maps. The world samples its own start.
    pub spawns: Option<[SpawnPoint; 2]>,
    pub spawn_candidates: Vec<SpawnPoint>,
    pub spawn_pairs: Vec<(u16, u16)>,
    /// The player's side (generated maps only); the opponent takes the other.
    pub player_side: Option<Side>,
    /// Generator diagnostics (generated maps only).
    pub generator: Option<GeneratorInfo>,
}

/// How a generated level came about.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneratorInfo {
    pub map_seed: u64,
    pub attempts: u32,
    pub fallback: bool,
    pub width: f64,
    pub depth: f64,
}

pub const PLAYER_SPAWN: Vec3 = Vec3::new(0.0, 0.05, 14.0);

impl Level {
    /// Check the spawn layout a generated level must have: an even number
    /// of candidates (A/B twins at `i`, `i ^ 1`), at least two valid pairs
    /// with in-range indices, and at least one mirrored pair. Other levels
    /// pass trivially.
    pub fn check_spawns(&self) -> Result<(), String> {
        if self.symmetry.is_none() {
            return Ok(());
        }
        let n = self.spawn_candidates.len();
        if n < 2 || n % 2 != 0 {
            return Err(format!(
                "{}: {n} spawn candidates (need an even number >= 2)",
                self.id
            ));
        }
        if self.spawn_pairs.len() < 2 {
            return Err(format!(
                "{}: {} spawn pairs (need >= 2)",
                self.id,
                self.spawn_pairs.len()
            ));
        }
        if let Some(&(i, j)) = self
            .spawn_pairs
            .iter()
            .find(|&&(i, j)| i as usize >= n || j as usize >= n)
        {
            return Err(format!("{}: spawn pair ({i}, {j}) out of range", self.id));
        }
        if !self.spawn_pairs.iter().any(|&(i, j)| i ^ 1 == j) {
            return Err(format!("{}: no mirrored spawn pair", self.id));
        }
        Ok(())
    }

    /// Build the level a map spec names.
    pub fn from_spec(spec: &MapSpec) -> Level {
        match *spec {
            MapSpec::Arena => Level::arena(),
            MapSpec::Generated {
                map_seed,
                player_side,
                profile,
                ..
            } => crate::mapgen::generate_profile(map_seed, profile).into_level(player_side),
        }
    }

    /// The 40 x 40 m test arena with cover, crawlspace and ramp.
    pub fn arena() -> Level {
        let mut boxes = Vec::new();
        let mut add_box =
            |center: Vec3, size: Vec3, kind: SurfaceKind, basis: Basis, no_mantle: bool| {
                let id = boxes.len() as u32;
                let half = size * 0.5;
                boxes.push(Obb {
                    id,
                    center,
                    half,
                    basis,
                    convex_radius: convex_radius(half),
                    kind,
                    flags: sensor_flags(kind, no_mantle),
                    no_mantle,
                });
            };
        // Outer walls are never traversable; everything else is by default.
        let mut add = |center: Vec3, size: Vec3, kind: SurfaceKind, basis: Basis| {
            add_box(center, size, kind, basis, kind == SurfaceKind::Wall)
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
        // Traversal corner (right rear), approached along +x: a thin vault
        // rail, a 1.5 m mantle ledge, a 2.0 m climb, a 1 m step in front of a
        // 2.6 m wall (out of reach from the floor, a mantle from the step)
        // and a 1.5 m block (too tall to jump onto) marked no_mantle.
        add(
            Vec3::new(16.0, 0.45, 18.0),
            Vec3::new(0.2, 0.9, 2.5),
            Cover,
            id,
        );
        add(
            Vec3::new(17.0, 0.75, 14.5),
            Vec3::new(2.0, 1.5, 2.5),
            Cover,
            id,
        );
        add(
            Vec3::new(17.0, 1.0, 11.0),
            Vec3::new(2.0, 2.0, 2.5),
            Cover,
            id,
        );
        add(
            Vec3::new(15.0, 0.5, 7.0),
            Vec3::new(2.0, 1.0, 2.5),
            Cover,
            id,
        );
        add(
            Vec3::new(17.0, 1.3, 7.0),
            Vec3::new(2.0, 2.6, 2.5),
            Cover,
            id,
        );
        drop(add);
        add_box(
            Vec3::new(17.0, 0.75, 3.0),
            Vec3::new(2.0, 1.5, 2.5),
            Cover,
            id,
            true,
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
            id: ARENA_LEVEL_ID.to_string(),
            boxes,
            player_spawn: SpawnPoint {
                pos: PLAYER_SPAWN,
                yaw: 0.0,
            },
            dummy_spawns,
            pickup_spawns: vec![
                // Right of the spawn, in view from the start.
                PickupSpawn {
                    kind: PickupKind::Ammo,
                    base: Vec3::new(4.0, 0.0, 10.0),
                },
                // Behind the tall cover on the left flank.
                PickupSpawn {
                    kind: PickupKind::Ammo,
                    base: Vec3::new(-15.0, 0.0, 6.0),
                },
                // On the step-up platform (top at 0.8 m).
                PickupSpawn {
                    kind: PickupKind::Ammo,
                    base: Vec3::new(14.0, 0.8, -14.0),
                },
            ],
            symmetry: None,
            spawns: None,
            spawn_candidates: Vec::new(),
            spawn_pairs: Vec::new(),
            player_side: None,
            generator: None,
        }
    }
}
