//! Level pickups. Not part of the Godot prototype.
//!
//! A pickup is a small static box resting on a surface. A live pawn whose
//! capsule overlaps its trigger volume collects it, then the pickup is hidden
//! for `ammo_pickup_respawn` seconds. Pickups never block movement or shots;
//! only the vision sensor sees them (as INTERACTABLE + an object-class bit).

use crate::level::Obb;
use crate::math::{Basis, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PickupKind {
    /// Refills reserve ammo to `reserve_ammo`; the magazine is left alone.
    Ammo = 0,
}

/// Visual / sensor box size (full extents, metres).
pub const AMMO_BOX_SIZE: Vec3 = Vec3::new(0.6, 0.35, 0.4);
/// Horizontal trigger radius added to the pawn radius.
pub const TRIGGER_RADIUS: f64 = 0.45;
/// Vertical reach of the trigger above the pickup's base.
pub const TRIGGER_HEIGHT: f64 = 1.2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickupSpawn {
    pub kind: PickupKind,
    /// Centre of the bottom face (resting point).
    pub base: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pickup {
    pub id: u32,
    pub kind: PickupKind,
    pub base: Vec3,
    pub active: bool,
    /// Tick on which an inactive pickup reappears.
    pub respawn_tick: Option<u64>,
}

impl Pickup {
    pub fn new(id: u32, spawn: PickupSpawn) -> Pickup {
        Pickup {
            id,
            kind: spawn.kind,
            base: spawn.base,
            active: true,
            respawn_tick: None,
        }
    }

    /// The pickup's box, for the sensor and the renderer.
    pub fn obb(&self) -> Obb {
        let half = AMMO_BOX_SIZE * 0.5;
        Obb {
            id: self.id,
            center: self.base + Vec3::UP * half.y,
            half,
            basis: Basis::IDENTITY,
            convex_radius: 0.0,
            kind: crate::level::SurfaceKind::Cover,
            flags: crate::level::flags::INTERACTABLE,
        }
    }

    /// True when a pawn with feet at `feet`, capsule `radius` and `height`
    /// touches the trigger volume.
    pub fn touches(&self, feet: Vec3, radius: f64, height: f64) -> bool {
        let d = (feet - self.base).horizontal().length();
        d <= radius + TRIGGER_RADIUS
            && feet.y <= self.base.y + TRIGGER_HEIGHT
            && feet.y + height >= self.base.y
    }
}
