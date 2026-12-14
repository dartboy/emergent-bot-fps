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
        assert_eq!(a.id, format!("gen_v3:standard:{seed:016x}"));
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
    eprintln!("{fallbacks} fallbacks in 1000 seeds");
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
        let opposite = generated_world(1, 5, side.other());
        assert_eq!(w.pawn(0).position(), opposite.pawn(1).position());
        assert_eq!(
            w.pawn(1).position(),
            transform_point(m.symmetry, w.pawn(0).position())
        );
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
            // The upper ramp starts on the 1.5 m ledge.
            let base = if q.pitch_deg == 35.0 && q.center.y > 1.7 {
                1.5
            } else {
                0.0
            };
            w.set_pawn_position(0, Vec3::new(start.x, base + 0.05, start.z));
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
    for &(i, j) in &m.spawn_pairs {
        f(i as f64);
        f(j as f64);
    }
    for s in &m.spawn_candidates {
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
    assert_eq!(mapgen::MAPGEN_VERSION, "gen_v3");
    assert_eq!(
        got,
        [
            "8bf374910953a02b",
            "29591a808c2edca2",
            "596eef1a2d084e5d",
            "48a514032f518350"
        ],
        "generator output changed"
    );
}

#[test]
fn profiles_and_tops() {
    use mapgen::{MapProfile, PieceKind::*};
    let mut counts = [0; 5];
    for profile in [MapProfile::Standard, MapProfile::Training] {
        let p = MapGenParams::for_profile(profile);
        for seed in 0..32 {
            let m = mapgen::generate_profile(seed, profile);
            assert_eq!(m.id, format!("gen_v3:{}:{seed:016x}", profile.name()));
            assert_eq!(mapgen::validate(&m, &p, &Tuning::default()), Ok(()));
            assert!(!m.fallback);
            if m.width <= 32.0 {
                counts[0] += 1;
                assert!(m
                    .pieces
                    .iter()
                    .all(|q| matches!(q.kind, LowWall | FullWall | Pillar)))
            }
            for q in &m.pieces {
                match q.kind {
                    Bridge => {
                        assert!(m.width >= 52.0);
                        counts[1] += 1
                    }
                    Ramp if q.pitch_deg == 35.0 => {
                        assert!(m.width >= 36.0);
                        counts[2] += 1;
                        if q.center.y > 1.7 {
                            assert!(m.width >= 44.0);
                            counts[3] += 1
                        }
                    }
                    Ramp => assert!(mapgen::RAMP_ANGLES.contains(&q.pitch_deg)),
                    Crate if q.center.y > 3.0 => counts[4] += 1,
                    _ => {}
                }
            }
        }
    }
    eprintln!("small, bridges, steep ramps, upper ramps, top crates = {counts:?}");
    assert!(counts.iter().all(|&n| n > 0));
}

#[test]
fn close_and_joint_respawns() {
    let mut w = generated_world(42, 5, Side::B);
    let start = w.pawn(0).position();
    let mirror = w.pawn(1).position();
    assert!(w.apply_damage(0, 1000.0, None));
    w.set_pawn_position(1, start);
    w.respawn_all();
    assert_eq!(w.pawn(0).position(), mirror);
    for i in 0..2 {
        assert!(w.apply_damage(i, 1000.0, None));
    }
    w.respawn_all();
    assert_eq!(w.pawn(0).position(), start);
    assert_eq!(w.pawn(1).position(), mirror);
}

#[test]
fn smallest_and_forced_fallback() {
    let mut p = MapGenParams::for_profile(mapgen::MapProfile::Training);
    p.size_max = 20.0;
    let report = mapgen::generate_report(1, &p);
    assert!(!report.map.fallback, "{:?}", report.rejects);
    assert_eq!(report.map.width, 20.0);
    assert!(report.map.pieces.len() <= 12);
    p.max_attempts = 0;
    let m = mapgen::generate_report(1, &p).map;
    assert!(m.fallback);
    assert_eq!(m.id, "gen_v3:training:0000000000000001");
    mapgen::validate(&m, &p, &Tuning::default()).unwrap();
}

#[test]
fn any_mode_samples_asymmetric_pairs() {
    let mut asymmetric = false;
    for seed in 0..8 {
        let world = |player_side| {
            World::new(WorldConfig {
                seed,
                map: MapSpec::Generated {
                    map_seed: 5,
                    profile: mapgen::MapProfile::Training,
                    pair_mode: mapgen::PairMode::Any,
                    player_side,
                },
                ..Default::default()
            })
        };
        let a = world(Side::A);
        let b = world(Side::B);
        let level = a.level();
        let [x, y] = [a.pawn(0).position(), a.pawn(1).position()];
        assert_eq!([x, y], [b.pawn(1).position(), b.pawn(0).position()]);
        assert!(level.spawn_pairs.iter().any(|&(i, j)| [x, y]
            == [
                level.spawn_candidates[i as usize].pos,
                level.spawn_candidates[j as usize].pos
            ]));
        asymmetric |= transform_point(level.symmetry.unwrap(), x) != y;
    }
    assert!(asymmetric);
}

#[test]
fn steep_ramps_need_no_jump_and_bridges_leave_headroom() {
    let p = MapGenParams {
        jump_reach: 0.0,
        ..Default::default()
    };
    let mut bridges = 0;
    for seed in 0..16 {
        let m = mapgen::generate(seed);
        let g = mapgen::WalkGrid::build(&m.boxes, m.width, m.depth, &Tuning::default());
        let reachable = g.reachable(g.node_at(m.spawns[0].pos, 0.1).unwrap(), &p);
        for q in &m.pieces {
            if matches!(q.kind, PieceKind::Platform | PieceKind::Bridge) && q.top() == 3.0 {
                let top = Vec3::new(q.center.x, 3.0, q.center.z);
                assert!(reachable[g.node_at(top, 0.01).unwrap()], "seed {seed}");
                if q.kind == PieceKind::Bridge {
                    bridges += 1;
                    let floor = g.node_at(Vec3::ZERO, 0.01).unwrap();
                    assert!(reachable[floor] && !g.crouch_only[floor]);
                }
            }
        }
    }
    assert!(bridges > 0);
}

#[test]
fn timed_respawn_avoids_living_opponent() {
    let mut w = generated_world(13, 42, Side::A);
    let start = w.pawn(1).position();
    assert!(w.apply_damage(1, 1000.0, None));
    w.set_pawn_position(0, start);
    for _ in 0..150 {
        w.step(&[], &[]);
        if !w.pawn(1).dead {
            break;
        }
    }
    assert!(!w.pawn(1).dead);
    assert!(
        (w.pawn(1).position() - w.pawn(0).position())
            .horizontal()
            .length()
            >= 2.0
    );
}

/// Hidden-first respawn: an opponent 3 m or 10 m from the dead pawn's last
/// spawn, with line of sight to it, never sees the respawn when a hidden
/// candidate exists.
#[test]
fn respawn_is_hidden_from_a_nearby_opponent() {
    let t = Tuning::default();
    let mut checked = 0;
    for map_seed in 0..12 {
        for d in [3.0, 10.0] {
            let mut w = generated_world(map_seed + 100, map_seed, Side::A);
            let last = w.pawn(1).position();
            let (hx, hz) = {
                let g = w.level().generator.as_ref().unwrap();
                (g.width * 0.5 - 1.0, g.depth * 0.5 - 1.0)
            };
            let boxes = w.level().boxes.clone();
            let spot = (0..16).find_map(|k| {
                let a = k as f64 * std::f64::consts::TAU / 16.0;
                let p = last + Vec3::new(a.cos() * d, 0.0, a.sin() * d);
                (p.x.abs() < hx && p.z.abs() < hz && mapgen::visible(&boxes, last, p, &t))
                    .then_some(p)
            });
            let Some(enemy) = spot else { continue };
            let candidates = w.level().spawn_candidates.clone();
            let any_hidden = candidates.iter().any(|s| {
                (s.pos - enemy).horizontal().length() > 0.8
                    && !mapgen::visible(&boxes, s.pos, enemy, &t)
            });
            assert!(w.apply_damage(1, 1000.0, None));
            w.set_pawn_position(0, enemy);
            w.respawn_all();
            let at = w.pawn(1).position();
            if any_hidden {
                assert!(
                    !mapgen::visible(&boxes, at, enemy, &t),
                    "map {map_seed}, {d} m: respawn at {at:?} is visible from {enemy:?}"
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 12,
        "only {checked} cases had line of sight and a hidden candidate"
    );
}

#[test]
fn level_rejects_bad_spawn_layouts() {
    let good = generated_world(1, 7, Side::A).level().clone();
    good.check_spawns().unwrap();
    let mut no_mirror = good.clone();
    no_mirror.spawn_pairs.retain(|&(i, j)| i ^ 1 != j);
    if no_mirror.spawn_pairs.len() < 2 {
        no_mirror.spawn_pairs = vec![(0, 3), (2, 1)];
    }
    assert!(no_mirror.check_spawns().unwrap_err().contains("mirrored"));
    let mut one_pair = good.clone();
    one_pair.spawn_pairs.truncate(1);
    assert!(one_pair.check_spawns().is_err());
    let mut odd = good.clone();
    odd.spawn_candidates.pop();
    assert!(odd.check_spawns().is_err());
    let mut out_of_range = good;
    out_of_range.spawn_pairs.push((0, 99));
    assert!(out_of_range
        .check_spawns()
        .unwrap_err()
        .contains("out of range"));
}
