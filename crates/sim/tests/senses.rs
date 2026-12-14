//! Sound events (gunshots, footsteps) and the damage origin, the sim side of
//! bot hearing and damage direction.

use sim::world::{SPRINT_STEP_TICKS, WALK_STEP_TICKS};
use sim::{ControllerSpec, EventKind, PawnKind, SoundKind, Vec3, World, WorldConfig};

/// Only the player, on open floor near the arena centre.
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

/// Player and an externally driven dummy `dist` m straight ahead.
fn duel(dist: f64) -> World {
    let mut w = solo();
    let p = w.pawn(0).position();
    w.add_pawn(
        PawnKind::Dummy,
        ControllerSpec::External,
        p + Vec3::new(0.0, 0.0, -dist),
        0.0,
    );
    w
}

/// Run `ticks` ticks with actor 0 holding `cmd`; return the sound events.
fn sounds(w: &mut World, cmd: [f32; 10], ticks: usize) -> Vec<(u64, u32, SoundKind, Vec3)> {
    let n = w.pawns().len();
    let mut all = vec![0f32; n * 10];
    all[..10].copy_from_slice(&cmd);
    let mut out = Vec::new();
    for _ in 0..ticks {
        let t = w.step(&all, &[]);
        for e in w.events() {
            if let EventKind::Sound { kind, at } = e.kind {
                out.push((t, e.actor, kind, at));
            }
        }
    }
    out
}

fn cmd(fwd: f32, crouch: bool, sprint: bool) -> [f32; 10] {
    let mut c = [0f32; 10];
    c[1] = fwd;
    c[7] = crouch as u8 as f32;
    c[8] = sprint as u8 as f32;
    c
}

#[test]
fn standing_still_is_silent() {
    let mut w = solo();
    assert!(sounds(&mut w, cmd(0.0, false, false), 200).is_empty());
}

#[test]
fn walking_steps_on_a_fixed_cadence() {
    let mut w = solo();
    let s = sounds(&mut w, cmd(1.0, false, false), 200);
    assert!(s.len() >= 5, "walk steps: {}", s.len());
    assert!(s.iter().all(|e| e.1 == 0 && e.2 == SoundKind::WalkStep));
    for pair in s.windows(2) {
        assert_eq!(pair[1].0 - pair[0].0, WALK_STEP_TICKS);
    }
    // Steps are at the feet, on the floor.
    assert!(s.iter().all(|e| e.3.y.abs() < 0.1));
}

#[test]
fn sprinting_is_louder_and_faster() {
    let mut w = solo();
    let s = sounds(&mut w, cmd(1.0, false, true), 200);
    let sprint: Vec<_> = s.iter().filter(|e| e.2 == SoundKind::SprintStep).collect();
    assert!(sprint.len() >= 6, "sprint steps: {}", sprint.len());
    for pair in sprint.windows(2) {
        assert_eq!(pair[1].0 - pair[0].0, SPRINT_STEP_TICKS);
    }
    let (sb, _) = SoundKind::SprintStep.loudness();
    let (wb, _) = SoundKind::WalkStep.loudness();
    assert!(sb > wb);
}

#[test]
fn crouching_and_crouch_sprinting_are_silent() {
    let mut w = solo();
    // Let the crouch settle first, then move.
    sounds(&mut w, cmd(0.0, true, false), 30);
    assert!(sounds(&mut w, cmd(1.0, true, false), 200).is_empty());
    assert!(sounds(&mut w, cmd(1.0, true, true), 200).is_empty());
}

#[test]
fn every_shot_is_a_gunshot_sound_at_the_muzzle_eye() {
    let mut w = solo();
    let n = w.pawns().len();
    let mut c = vec![0f32; n * 10];
    c[4] = 1.0;
    let mut shots = 0;
    for _ in 0..60 {
        w.step(&c, &[]);
        let fired: Vec<Vec3> = w
            .events()
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::Fired { from, .. } => Some(from),
                _ => None,
            })
            .collect();
        let bangs: Vec<Vec3> = w
            .events()
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::Sound {
                    kind: SoundKind::Gunshot,
                    at,
                } => Some(at),
                _ => None,
            })
            .collect();
        assert_eq!(fired, bangs);
        shots += fired.len();
    }
    assert!(shots >= 5, "shots: {shots}");
}

#[test]
fn damage_from_a_shot_carries_the_shooters_eye() {
    let mut w = duel(8.0);
    let mut c = vec![0f32; 20];
    c[4] = 1.0;
    let mut found = None;
    for _ in 0..120 {
        w.step(&c, &[]);
        let eye = w.pawn(0).eye_position();
        for e in w.events() {
            if let EventKind::Damaged { source, from, .. } = e.kind {
                assert_eq!(e.actor, 1);
                assert_eq!(source, Some(0));
                found = Some((from, eye));
            }
        }
        if found.is_some() {
            break;
        }
    }
    let (from, eye) = found.expect("the dummy was hit");
    let from = from.expect("a shot has an origin");
    // The shooter doesn't move while firing in place.
    assert!((from - eye).length() < 1e-9, "{from:?} vs {eye:?}");

    // Damage with no position has no origin.
    w.apply_damage(1, 1.0, None);
    assert!(w
        .events()
        .iter()
        .any(|e| matches!(e.kind, EventKind::Damaged { from: None, .. })));
}
