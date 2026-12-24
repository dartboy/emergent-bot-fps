//! Headless, deterministic simulation for the browser FPS port.
//!
//! Units: metres and seconds, +Y up, forward is -Z, pawn origin at the feet,
//! positive yaw turns left, positive pitch looks up. One `World::step` is one
//! 60 Hz tick. No wall-clock time, threads or platform APIs are used, and all
//! transcendental math goes through `libm`, so native and wasm32 builds agree.

pub mod assist;
pub mod body;
pub mod bot;
pub mod collide;
pub mod geom;
pub mod input;
pub mod level;
pub mod mapgen;
pub mod math;
pub mod pawn;
pub mod pickup;
pub mod rng;
pub use world::scenario;
pub mod survey;
pub mod traversal;
pub mod tuning;
pub mod vision;
pub mod weapon;
pub mod world;

pub use input::{InputState, INPUT_FLOATS};
pub use level::{Level, MapSpec, ScriptMode, Side, Symmetry};
pub use math::Vec3;
pub use pawn::{MoveState, Pawn, PawnKind};
pub use tuning::{Tuning, PARAMS};
pub use world::{
    ControllerSpec, Event, EventKind, RayOrigin, Snapshot, SoundKind, World, WorldConfig, DT,
    TICK_RATE,
};

pub use mapgen::{MapProfile, PairMode, MAPGEN_VERSION};

/// Version of the simulation rules; bump when any behaviour changes.
/// 0.3.0: worlds are built from a `MapSpec` (arena or generated map).
/// 0.4.0: vault, mantle and climb on the jump input; `no_mantle` boxes;
/// playground traversal corner; generator `gen_v2` (vault rails).
/// 0.5.0: sound events (gunshots, footsteps) and the damage origin on
/// `Damaged`, for bot hearing and damage direction. State and hashes are
/// unchanged from 0.4.0.
/// 0.6.0: generator `gen_v3` (profiles, spawn candidates and pairs),
/// `Spawn` stream, hidden-first respawn, scripted presets with knobs and
/// jitter ranges, scripted search memory, Tag round reset keeps senses.
/// 0.7.0: curriculum rooms, solo worlds, scripted targets and v5 objective geometry.
/// 0.8.0: players and bots heal over time after a break from damage.
pub const SIM_VERSION: &str = "sim-0.8.0";
