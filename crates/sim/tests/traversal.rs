//! Vault, mantle and climb on the playground's traversal corner (right rear
//! of `arena_v1`, approached along +x).

use sim::traversal::TraversalKind;
use sim::{ControllerSpec, EventKind, MoveState, PawnKind, Vec3, World, WorldConfig};

/// Facing +x.
const EAST: f64 = -core::f64::consts::FRAC_PI_2;
/// Facing -x.
const WEST: f64 = core::f64::consts::FRAC_PI_2;

fn solo_at(pos: Vec3, yaw: f64) -> World {
    let mut w = World::new(WorldConfig {
        populate: false,
        ..Default::default()
    });
    w.add_pawn(PawnKind::Player, ControllerSpec::External, pos, yaw);
    w
}

#[derive(Default, Clone, Copy)]
struct Cmd {
    fwd: f32,
    jump: bool,
    sprint: bool,
    fire: bool,
}

fn step(w: &mut World, c: Cmd) -> Vec<EventKind> {
    let mut a = [0f32; 10];
    a[1] = c.fwd;
    a[4] = c.fire as u8 as f32;
    a[6] = c.jump as u8 as f32;
    a[8] = c.sprint as u8 as f32;
    w.step(&a, &[]);
    w.events()
        .iter()
        .filter(|e| e.actor == 0)
        .map(|e| e.kind)
        .collect()
}

fn started(ev: &[EventKind]) -> Option<TraversalKind> {
    ev.iter().find_map(|e| match e {
        EventKind::TraversalStarted { kind } => Some(*kind),
        _ => None,
    })
}

/// Walk forward until `ticks` have passed, tapping jump on tick `press`
/// (held for `hold` ticks). Returns the first traversal started, if any.
fn run(w: &mut World, ticks: usize, press: usize, hold: usize, fwd: f32) -> Option<TraversalKind> {
    let mut kind = None;
    for i in 0..ticks {
        let jump = i >= press && i < press + hold;
        let ev = step(
            w,
            Cmd {
                fwd,
                jump,
                ..Default::default()
            },
        );
        kind = kind.or(started(&ev));
    }
    kind
}

fn settle(w: &mut World, ticks: usize) {
    for _ in 0..ticks {
        step(w, Cmd::default());
    }
}

#[test]
fn thin_rail_is_vaulted_with_momentum() {
    // Rail: x 15.9..16.1, 0.9 m high, at z 18.
    let mut w = solo_at(Vec3::new(12.0, 0.05, 18.0), EAST);
    let mut kind = None;
    let mut max_speed_after: f64 = 0.0;
    for i in 0..90 {
        let ev = step(
            &mut w,
            Cmd {
                fwd: 1.0,
                sprint: true,
                jump: (40..43).contains(&i),
                ..Default::default()
            },
        );
        kind = kind.or(started(&ev));
        if kind.is_some() && !w.pawn(0).is_traversing() {
            max_speed_after = max_speed_after.max(w.pawn(0).horizontal_speed());
        }
        if w.pawn(0).position().x > 16.6 {
            break;
        }
    }
    assert_eq!(kind, Some(TraversalKind::Vault));
    settle(&mut w, 40);
    let p = w.pawn(0);
    assert!(
        p.position().x > 16.6,
        "landed beyond the rail: {:?}",
        p.position()
    );
    assert!(p.position().y < 0.1 && p.is_on_floor());
    assert!(max_speed_after >= w.tuning().vault_min_exit_speed - 0.01);
}

#[test]
fn deep_low_wall_is_mantled_not_vaulted() {
    // Crouch cover at (-6, 0.5, -4): 4 x 1 x 1 m. Approach from +z facing -z.
    let mut w = solo_at(Vec3::new(-6.0, 0.05, -2.4), 0.0);
    let kind = run(&mut w, 13, 10, 3, 1.0);
    assert_eq!(kind, Some(TraversalKind::Mantle));
    // Forward released: it stays on the 1 m deep top instead of walking off.
    settle(&mut w, 60);
    let p = w.pawn(0);
    assert!(
        (p.position().y - 1.0).abs() < 0.05,
        "on top: {:?}",
        p.position()
    );
}

#[test]
fn ledge_is_mantled_and_ends_standing() {
    // Ledge: x 16..18, top 1.5 m.
    let mut w = solo_at(Vec3::new(15.3, 0.05, 14.5), EAST);
    let kind = run(&mut w, 10, 2, 3, 0.5);
    assert_eq!(kind, Some(TraversalKind::Mantle));
    assert_eq!(w.pawn(0).movement_state(), MoveState::Mantle);
    // Weapon is lowered during the move.
    let ev = step(
        &mut w,
        Cmd {
            fire: true,
            ..Default::default()
        },
    );
    assert!(!ev.iter().any(|e| matches!(e, EventKind::Fired { .. })));
    settle(&mut w, 40);
    let p = w.pawn(0);
    assert!(!p.is_traversing());
    assert!(p.is_on_floor());
    assert!(
        (p.position().y - 1.5).abs() < 0.05,
        "on top: {:?}",
        p.position()
    );
    assert!(p.position().x > 16.3);
    assert!((p.height() - w.tuning().stand_height).abs() < 1e-9);
}

#[test]
fn taller_wall_is_climbed() {
    // Climb block: x 16..18, top 2.0 m.
    let mut w = solo_at(Vec3::new(15.3, 0.05, 11.0), EAST);
    let kind = run(&mut w, 10, 2, 3, 0.5);
    assert_eq!(kind, Some(TraversalKind::Climb));
    settle(&mut w, 80);
    let p = w.pawn(0);
    assert!(p.is_on_floor());
    assert!(
        (p.position().y - 2.0).abs() < 0.05,
        "on top: {:?}",
        p.position()
    );
}

#[test]
fn reach_is_measured_from_the_feet() {
    // Step (x 14..16, top 1.0) in front of a 2.6 m wall (x 16..18). The wall
    // is out of reach from the floor, but a mantle from the step.
    let mut w = solo_at(Vec3::new(13.3, 0.05, 7.0), EAST);
    assert_eq!(run(&mut w, 60, 2, 3, 0.5), Some(TraversalKind::Mantle));
    assert!((w.pawn(0).position().y - 1.0).abs() < 0.05);
    let kind = run(&mut w, 60, 5, 3, 0.5);
    assert!(
        matches!(kind, Some(TraversalKind::Mantle | TraversalKind::Climb)),
        "{kind:?}"
    );
    assert!(
        (w.pawn(0).position().y - 2.6).abs() < 0.05,
        "{:?}",
        w.pawn(0).position()
    );
}

#[test]
fn tapping_jump_at_a_tall_wall_never_grabs() {
    // The 2.6 m wall's far face (x 18), approached from +x.
    let mut w = solo_at(Vec3::new(18.9, 0.05, 7.0), WEST);
    let mut jumped = false;
    let mut kind = None;
    for i in 0..60 {
        let ev = step(
            &mut w,
            Cmd {
                fwd: 0.3,
                jump: i < 3,
                ..Default::default()
            },
        );
        jumped |= ev.contains(&EventKind::Jumped);
        kind = kind.or(started(&ev));
    }
    assert!(jumped);
    assert_eq!(kind, None);
}

#[test]
fn holding_jump_at_a_tall_wall_grabs_it() {
    let mut w = solo_at(Vec3::new(18.9, 0.05, 7.0), WEST);
    let kind = run(&mut w, 90, 0, 90, 0.3);
    assert!(
        matches!(kind, Some(TraversalKind::Mantle | TraversalKind::Climb)),
        "{kind:?}"
    );
    settle(&mut w, 60);
    assert!((w.pawn(0).position().y - 2.6).abs() < 0.05);
}

#[test]
fn pressing_again_in_the_air_grabs() {
    let mut w = solo_at(Vec3::new(18.9, 0.05, 7.0), WEST);
    let mut kind = None;
    for i in 0..60 {
        // Tap to jump, release, tap again near the apex.
        let jump = i < 3 || (16..19).contains(&i);
        let ev = step(
            &mut w,
            Cmd {
                fwd: 0.3,
                jump,
                ..Default::default()
            },
        );
        kind = kind.or(started(&ev));
    }
    assert!(kind.is_some());
}

#[test]
fn no_mantle_surfaces_only_jump() {
    // 1.5 m block marked no_mantle: x 16..18, z 1.75..4.25.
    let mut w = solo_at(Vec3::new(15.3, 0.05, 3.0), EAST);
    let mut jumped = false;
    let mut kind = None;
    for i in 0..60 {
        let ev = step(
            &mut w,
            Cmd {
                fwd: 0.5,
                jump: i >= 2,
                ..Default::default()
            },
        );
        jumped |= ev.contains(&EventKind::Jumped);
        kind = kind.or(started(&ev));
    }
    assert!(jumped);
    assert_eq!(kind, None);
}

#[test]
fn open_floor_jump_is_unchanged() {
    let mut w = solo_at(Vec3::new(0.0, 0.05, 6.0), 0.0);
    let mut jumped = false;
    for i in 0..10 {
        let ev = step(
            &mut w,
            Cmd {
                fwd: 1.0,
                jump: i == 2,
                ..Default::default()
            },
        );
        jumped |= ev.contains(&EventKind::Jumped);
        assert_eq!(started(&ev), None);
    }
    assert!(jumped);
}

#[test]
fn traversal_survives_snapshot_restore() {
    let mut w = solo_at(Vec3::new(15.3, 0.05, 14.5), EAST);
    run(&mut w, 6, 2, 3, 0.5);
    assert!(w.pawn(0).is_traversing());
    let snap = w.snapshot();
    let mut hashes = Vec::new();
    for _ in 0..40 {
        step(
            &mut w,
            Cmd {
                fwd: 0.5,
                ..Default::default()
            },
        );
        hashes.push(w.state_hash());
    }
    w.restore(&snap);
    for h in hashes {
        step(
            &mut w,
            Cmd {
                fwd: 0.5,
                ..Default::default()
            },
        );
        assert_eq!(w.state_hash(), h);
    }
}
