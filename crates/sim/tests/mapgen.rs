//! Generated maps: determinism, symmetry, validity, constraints, world
//! snapshots and physical reachability with the real character body.

use sim::level::{MapSpec, Obb, Side, SurfaceKind, Symmetry};
use sim::mapgen::{self, transform_point, GeneratedMap, MapGenParams, PieceKind};
use sim::{Tuning, Vec3, World, WorldConfig};

fn corners(b: &Obb) -> Vec<Vec3> {
    let mut v = Vec::new();
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                v.push(
                    b.center
                        + b.basis.x * (b.half.x * sx)
                        + b.basis.y * (b.half.y * sy)
                        + b.basis.z * (b.half.z * sz),
                );
            }
        }
    }
    v
}

fn same_points(a: &[Vec3], b: &[Vec3], eps: f64) -> bool {
    a.iter().all(|p| b.iter().any(|q| (*p - *q).length() < eps))
        && b.iter().all(|p| a.iter().any(|q| (*p - *q).length() < eps))
}

#[test]
fn generation_is_deterministic() {
    for seed in [0u64, 1, 42, 0xDEAD_BEEF, u64::MAX] {
        let a = mapgen::generate(seed);
        let b = mapgen::generate(seed);
        assert_eq!(a, b, "seed {seed}");
        assert_eq!(a.id, format!("gen_v2:{seed:016x}"));
    }
    assert_ne!(mapgen::generate(1).boxes, mapgen::generate(2).boxes);
}

#[test]
fn maps_are_symmetric() {
    let mut seen = [false; 2];
    for seed in 0..200u64 {
        let m = mapgen::generate(seed);
        let s = m.symmetry;
        seen[(s == Symmetry::MirrorZ) as usize] = true;
        for b in &m.boxes {
            let want: Vec<Vec3> = corners(b).iter().map(|&p| transform_point(s, p)).collect();
            assert!(
                m.boxes
                    .iter()
                    .any(|o| o.kind == b.kind && same_points(&corners(o), &want, 1e-9)),
                "seed {seed}: box {} has no symmetric partner",
                b.id
            );
        }
        for k in &m.pickups {
            let want = transform_point(s, k.base);
            assert!(
                m.pickups.iter().any(|o| (o.base - want).length() < 1e-9),
                "seed {seed}: pickup without partner"
            );
        }
        let [a, b] = m.spawns;
        assert!((transform_point(s, a.pos) - b.pos).length() < 1e-9);
        // Each spawn faces the other.
        let fa = Vec3::new(-a.yaw.sin(), 0.0, -a.yaw.cos());
        assert!(fa.dot((b.pos - a.pos).normalized()) > 0.999);
    }
    assert!(seen[0] && seen[1], "both symmetries occur");
}

#[test]
fn a_thousand_seeds_validate_with_few_fallbacks() {
    let p = MapGenParams::default();
    let t = Tuning::default();
    let mut fallbacks = 0;
    for seed in 0..1000u64 {
        let m = mapgen::generate(seed);
        fallbacks += m.fallback as usize;
        assert_eq!(mapgen::validate(&m, &p, &t), Ok(()), "seed {seed}");
    }
    assert!(fallbacks < 10, "{fallbacks} fallbacks in 1000 seeds");
}

#[test]
fn fallback_layout_is_valid() {
    let m = mapgen::fallback(7);
    assert!(m.fallback);
    assert_eq!(
        mapgen::validate(&m, &MapGenParams::default(), &Tuning::default()),
        Ok(())
    );
}

#[test]
fn generated_pieces_respect_movement_limits() {
    let t = Tuning::default();
    let p = MapGenParams::default();
    let (mut crawl, mut vert) = (0, 0);
    for seed in 0..300u64 {
        let m: GeneratedMap = mapgen::generate(seed);
        assert!((40.0..=80.0).contains(&m.width) && (40.0..=80.0).contains(&m.depth));
        let (hx, hz) = (m.width * 0.5, m.depth * 0.5);
        for q in &m.pieces {
            let f = q.footprint();
            // Ramps extend a little under the floor at their low end only.
            assert!(
                f.x0 >= -hx && f.x1 <= hx && f.z0 >= -hz && f.z1 <= hz,
                "seed {seed}: {:?} outside the walls",
                q.kind
            );
            for s in &m.spawns {
                assert!(
                    f.distance_to(s.pos.x, s.pos.z) >= p.spawn_clear - 1e-9,
                    "seed {seed}: {:?} inside a spawn's clear radius",
                    q.kind
                );
            }
            match q.kind {
                PieceKind::Ramp => {
                    assert!(q.pitch_deg > 0.0 && q.pitch_deg < 46.0);
                    vert += 1;
                }
                PieceKind::CrawlRoof => {
                    let clearance = q.center.y - q.size.y * 0.5;
                    assert!(clearance > t.crouch_height && clearance < t.stand_height);
                    crawl += 1;
                }
                _ => {}
            }
        }
        // Every platform has a ramp.
        let platforms = m
            .pieces
            .iter()
            .filter(|q| q.kind == PieceKind::Platform)
            .count();
        let ramps = m
            .pieces
            .iter()
            .filter(|q| q.kind == PieceKind::Ramp)
            .count();
        assert_eq!(platforms, ramps, "seed {seed}");
        // Box ids are their indices, floor first.
        assert!(m.boxes.iter().enumerate().all(|(i, b)| b.id == i as u32));
        assert_eq!(m.boxes[0].kind, SurfaceKind::Floor);
    }
    assert!(crawl > 0 && vert > 0);
}

fn generated_world(seed: u64, map_seed: u64, side: Side) -> World {
    World::new(WorldConfig {
        seed,
        map: MapSpec::Generated {
            profile: Default::default(),
            pair_mode: Default::default(),
            map_seed,
            player_side: side,
        },
        ..Default::default()
    })
}

#[test]
fn generated_world_populates_player_and_opponent() {
    let m = mapgen::generate(5);
    for side in [Side::A, Side::B] {
        let w = generated_world(1, 5, side);
        assert_eq!(w.pawns().len(), 2);
        assert_eq!(w.level().id, m.id);
        assert_eq!(w.pawn(0).position(), m.spawns[side.index()].pos);
        assert_eq!(w.pawn(1).position(), m.spawns[side.other().index()].pos);
        assert_eq!(w.pickups().len(), m.pickups.len());
    }
    // The map seed is independent of the world seed.
    assert_eq!(
        generated_world(1, 5, Side::A).level(),
        generated_world(2, 5, Side::A).level()
    );
    // Default config is still the arena.
    assert_eq!(World::new(WorldConfig::default()).level().id, "arena_v1");
}

#[test]
fn generated_world_snapshot_replays_exactly() {
    let mut w = generated_world(9, 1234, Side::B);
    let cmd = |tick: u64| {
        let mut c = vec![0.0f32; 20];
        c[1] = 1.0;
        c[2] = if tick % 120 < 60 { 0.2 } else { -0.2 };
        c[4] = (tick % 50 < 10) as u8 as f32;
        c[6] = tick.is_multiple_of(70) as u8 as f32;
        c
    };
    for _ in 0..200 {
        let c = cmd(w.tick());
        w.step(&c, &[]);
    }
    let snap = w.snapshot();
    let mut hashes = Vec::new();
    for _ in 0..300 {
        let c = cmd(w.tick());
        w.step(&c, &[]);
        hashes.push(w.state_hash());
    }
    w.restore(&snap);
    for (i, h) in hashes.iter().enumerate() {
        let c = cmd(w.tick());
        w.step(&c, &[]);
        assert_eq!(w.state_hash(), *h, "diverged {i} ticks after restore");
    }
}

/// Move the player in world direction `dir` for `ticks`, optionally jumping;
/// returns the highest feet height reached while on the floor.
fn drive(w: &mut World, dir: Vec3, ticks: u32, jump: bool) -> f64 {
    let n = w.pawns().len();
    let mut best = f64::NEG_INFINITY;
    for i in 0..ticks {
        let yaw = w.pawn(0).yaw;
        let local = dir.rotated_y(-yaw);
        let mut c = vec![0.0f32; n * 10];
        c[0] = local.x as f32;
        c[1] = -local.z as f32;
        c[6] = (jump && i % 20 == 0) as u8 as f32;
        w.step(&c, &[]);
        if w.pawn(0).is_on_floor() {
            best = best.max(w.pawn(0).position().y);
        }
    }
    best
}

/// Walk up every ramp onto its platform with the real body (no jumping).
#[test]
fn ramps_lead_onto_platforms_physically() {
    let mut checked = 0;
    for seed in 0..40u64 {
        let m = mapgen::generate(seed);
        for (i, q) in m.pieces.iter().enumerate() {
            if q.kind != PieceKind::Ramp {
                continue;
            }
            let platform = m.pieces[i - 1];
            assert_eq!(platform.kind, PieceKind::Platform);
            let top = platform.top();
            // Rise direction: the ramp's local -z in world space.
            let rise = -q.basis().z.horizontal().normalized();
            let run = q.size.z * q.basis().z.horizontal().length();
            let start = q.center - rise * (run * 0.5 + 0.8);
            let mut w = generated_world(1, seed, Side::A);
            w.set_pawn_position(0, Vec3::new(start.x, 0.05, start.z));
            let reached = drive(&mut w, rise, 150, false);
            assert!(
                reached > top - 0.05,
                "seed {seed}: ramp {i} reached {reached:.2}, platform top {top}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 20, "only {checked} ramps checked");
}

/// The body never steps up: a 0.75 m platform edge needs a jump, and a jump
/// gets onto it (the validation's 0.9 m jump reach).
#[test]
fn low_platforms_need_a_jump() {
    let mut checked = 0;
    for seed in 0..200u64 {
        let m = mapgen::generate(seed);
        for q in &m.pieces {
            if q.kind != PieceKind::Platform || q.top() > 0.76 {
                continue;
            }
            let f = q.footprint();
            // Approach the platform's +x face head-on, away from the ramp.
            let c = q.center;
            let start = Vec3::new(f.x1 + 1.5, 0.05, c.z);
            let into = Vec3::new(-1.0, 0.0, 0.0);
            let mut w = generated_world(1, seed, Side::A);
            w.set_pawn_position(0, start);
            let walked = drive(&mut w, into, 90, false);
            let mut w = generated_world(1, seed, Side::A);
            w.set_pawn_position(0, start);
            let jumped = drive(&mut w, into, 90, true);
            // A ramp on that face would let the walk up; skip those.
            if walked > 0.3 {
                continue;
            }
            assert!(walked < 0.1, "seed {seed}: walked up to {walked}");
            assert!(
                jumped > q.top() - 0.05,
                "seed {seed}: jump reached {jumped}"
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn spawns_are_both_sides_of_the_midline() {
    for seed in 0..50u64 {
        let m = mapgen::generate(seed);
        assert!(m.spawns[0].pos.z > 0.0 && m.spawns[1].pos.z < 0.0);
        assert!((m.spawns[0].pos.z - (m.depth * 0.5 - 4.0)).abs() < 1e-9);
    }
}

fn map_fingerprint(m: &GeneratedMap) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut f = |v: f64| {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for b in &m.boxes {
        for v in [b.center, b.half, b.basis.x, b.basis.y, b.basis.z] {
            f(v.x);
            f(v.y);
            f(v.z);
        }
    }
    for k in &m.pickups {
        f(k.base.x);
        f(k.base.y);
        f(k.base.z);
    }
    for s in &m.spawns {
        f(s.pos.x);
        f(s.pos.z);
        f(s.yaw);
    }
    h
}

/// Pins generator output. If this fails the map for a seed changed: bump
/// `MAPGEN_VERSION` (old recordings must not silently replay on a new map),
/// regenerate the generated-map parity fixtures, then update these values.
#[test]
fn generator_output_is_pinned() {
    let got: Vec<String> = [1u64, 2, 3, 0xC0FFEE]
        .iter()
        .map(|&s| format!("{:016x}", map_fingerprint(&mapgen::generate(s))))
        .collect();
    assert_eq!(mapgen::MAPGEN_VERSION, "gen_v2");
    assert_eq!(
        got,
        [
            "2c80a5ea405f958f",
            "0ad2399fe5174322",
            "391c0da1f6ef23f6",
            "8976980d5e8077ef"
        ],
        "generator output changed"
    );
}
