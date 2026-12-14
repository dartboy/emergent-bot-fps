//! Sprint-jump landing slides, crouch sprint and ammo pickups.

use sim::pickup::PickupKind;
use sim::{ControllerSpec, EventKind, MoveState, PawnKind, Vec3, World, WorldConfig};

/// A world with only the player, on open floor near the arena centre.
fn solo() -> World {
    let mut w = World::new(WorldConfig {
        populate: false,
        ..Default::default()
    });
    w.add_pawn(
        PawnKind::Player,
        ControllerSpec::External,
        Vec3::new(-14.0, 0.05, 16.0),
        0.0,
    );
    w
}

#[derive(Default, Clone, Copy)]
struct Cmd {
    fwd: f32,
    jump: bool,
    crouch: bool,
    sprint: bool,
}

fn step(w: &mut World, c: Cmd) -> Vec<EventKind> {
    let mut a = [0f32; 10];
    a[1] = c.fwd;
    a[6] = c.jump as u8 as f32;
    a[7] = c.crouch as u8 as f32;
    a[8] = c.sprint as u8 as f32;
    w.step(&a, &[]);
    w.events()
        .iter()
        .filter(|e| e.actor == 0)
        .map(|e| e.kind)
        .collect()
}

/// Run up, jump, press crouch in the air and keep holding it through the
/// landing. Returns whether a slide started on landing.
fn jump_then_crouch(sprint: bool) -> bool {
    let mut w = solo();
    let run = Cmd {
        fwd: 1.0,
        sprint,
        ..Default::default()
    };
    for _ in 0..40 {
        step(&mut w, run);
    }
    step(&mut w, Cmd { jump: true, ..run });
    let mut slid = false;
    for i in 0..60 {
        // Crouch pressed mid-air (after the take-off ticks), held to the end.
        let ev = step(
            &mut w,
            Cmd {
                crouch: i > 5,
                ..run
            },
        );
        slid |= ev.contains(&EventKind::SlideStarted);
    }
    slid
}

#[test]
fn sprint_jump_landing_with_crouch_slides() {
    assert!(jump_then_crouch(true));
}

#[test]
fn walking_jump_landing_with_crouch_does_not_slide() {
    assert!(!jump_then_crouch(false));
}

#[test]
fn crouch_sprint_reaches_tuned_speed() {
    let mut w = solo();
    // Crouch first (no slide: standing still), then add sprint.
    for _ in 0..20 {
        step(
            &mut w,
            Cmd {
                crouch: true,
                ..Default::default()
            },
        );
    }
    let c = Cmd {
        fwd: 1.0,
        crouch: true,
        sprint: true,
        ..Default::default()
    };
    for _ in 0..60 {
        step(&mut w, c);
    }
    let p = w.pawn(0);
    assert_eq!(p.movement_state(), MoveState::CrouchSprint);
    assert!((p.horizontal_speed() - w.tuning().crouch_sprint_speed).abs() < 0.05);

    // Plain crouch walk is slower, and the tuning value is live.
    w.set_tuning("crouch_sprint_speed", 6.5);
    for _ in 0..60 {
        step(&mut w, c);
    }
    assert!((w.pawn(0).horizontal_speed() - 6.5).abs() < 0.05);
    for _ in 0..60 {
        step(&mut w, Cmd { sprint: false, ..c });
    }
    assert_eq!(w.pawn(0).movement_state(), MoveState::Crouch);
    assert!((w.pawn(0).horizontal_speed() - w.tuning().crouch_speed).abs() < 0.05);
}

#[test]
fn ammo_pickup_refills_reserve_only_and_respawns() {
    let mut w = solo();
    let k = w.pickups()[0].clone();
    assert_eq!(k.kind, PickupKind::Ammo);
    let full = w.tuning().reserve_ammo as i32;

    // Full reserve: walking onto it leaves it in place.
    w.set_pawn_position(0, k.base + Vec3::UP * 0.05);
    step(&mut w, Cmd::default());
    assert!(w.pickups()[0].active);

    // Spend ammo away from the pickup: fire most of a magazine, reload once.
    w.set_pawn_position(0, Vec3::new(-14.0, 0.05, 16.0));
    // Fire 10 shots, reload (reserve 140), fire 5 more (magazine 25).
    for i in 0..300u32 {
        let mut a = [0f32; 10];
        a[4] = (i < 60 || (200..230).contains(&i)) as u8 as f32;
        a[9] = (i == 80) as u8 as f32;
        w.step(&a, &[]);
    }
    let before = w.pawn(0).weapon.clone();
    assert!(before.reserve < full);
    let mag = before.mag;

    w.set_pawn_position(0, k.base + Vec3::UP * 0.05);
    let ev = step(&mut w, Cmd::default());
    assert!(ev
        .iter()
        .any(|e| matches!(e, EventKind::PickedUp { pickup: 0, .. })));
    let p = w.pawn(0);
    assert_eq!(p.weapon.reserve, full);
    assert_eq!(p.weapon.mag, mag, "the magazine is not reloaded");
    assert!(!p.weapon.reloading);
    assert!(!w.pickups()[0].active);

    // Hidden for ammo_pickup_respawn seconds, then back.
    let ticks = (w.tuning().ammo_pickup_respawn * 60.0).round() as u64;
    w.set_pawn_position(0, Vec3::new(-14.0, 0.05, 16.0));
    for _ in 0..ticks - 2 {
        step(&mut w, Cmd::default());
    }
    assert!(!w.pickups()[0].active);
    step(&mut w, Cmd::default());
    step(&mut w, Cmd::default());
    assert!(w.pickups()[0].active);
}
