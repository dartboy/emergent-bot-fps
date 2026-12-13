//! Phase 2 gates: same-build replay, snapshot restore, independent worlds,
//! effective-input replay, and gameplay smoke checks.

use sim::{ControllerSpec, EventKind, PawnKind, Vec3, World, WorldConfig};

/// Deterministic but busy player commands: run, strafe, turn, jump, crouch,
/// slide, aim and fire, so the player shoots dummies and they die and respawn.
fn player_command(tick: u64, out: &mut [f32]) {
    let phase = (tick / 75) % 6;
    let wobble = ((tick * 7919) % 200) as f32 / 100.0 - 1.0;
    out[..10].fill(0.0);
    match phase {
        0 => {
            out[1] = 1.0;
            out[8] = 1.0;
        }
        1 => {
            out[1] = 1.0;
            out[8] = 1.0;
            out[7] = if tick % 75 > 10 { 1.0 } else { 0.0 };
        }
        2 => {
            out[0] = wobble;
            out[2] = 0.35;
            out[6] = if tick.is_multiple_of(30) { 1.0 } else { 0.0 };
        }
        3 => {
            out[3] = -0.05;
            out[5] = 1.0;
            out[4] = 1.0;
        }
        4 => {
            out[0] = -0.7;
            out[1] = -0.7;
            out[2] = -0.2 * wobble;
            out[9] = if tick % 75 == 5 { 1.0 } else { 0.0 };
        }
        _ => {
            out[4] = 1.0;
            out[2] = 0.1;
        }
    }
}

fn commands(world: &World, tick: u64) -> Vec<f32> {
    let mut c = vec![0.0f32; world.pawns().len() * 10];
    player_command(tick, &mut c);
    c
}

fn run(seed: u64, ticks: u64) -> Vec<u64> {
    let mut w = World::new(WorldConfig {
        seed,
        ..Default::default()
    });
    (0..ticks)
        .map(|_| {
            let c = commands(&w, w.tick());
            w.step(&c, &[]);
            w.state_hash()
        })
        .collect()
}

#[test]
fn same_build_replay_is_identical() {
    let a = run(42, 1500);
    let b = run(42, 1500);
    assert_eq!(a, b);
    let c = run(43, 1500);
    assert_ne!(a.last(), c.last(), "seed must matter (scripted timing)");
}

#[test]
fn snapshot_restore_replays_exactly() {
    let mut w = World::new(WorldConfig {
        seed: 9,
        ..Default::default()
    });
    for _ in 0..240 {
        let c = commands(&w, w.tick());
        w.step(&c, &[]);
    }
    let snap = w.snapshot();
    let mut first = Vec::new();
    let mut events = Vec::new();
    for _ in 0..300 {
        let c = commands(&w, w.tick());
        w.step(&c, &[]);
        first.push((w.tick(), w.state_hash()));
        events.push(w.events().to_vec());
    }
    // Keep running so the restore has state to overwrite.
    for _ in 0..50 {
        w.step(&[], &[]);
    }
    w.restore(&snap);
    assert_eq!(w.tick(), snap.tick());
    for (i, expect) in first.iter().enumerate() {
        let c = commands(&w, w.tick());
        w.step(&c, &[]);
        assert_eq!(
            (w.tick(), w.state_hash()),
            *expect,
            "diverged {i} ticks after restore"
        );
        assert_eq!(w.events(), &events[i][..]);
    }
}

#[test]
fn worlds_are_independent() {
    let alone = run(5, 600);
    let mut a = World::new(WorldConfig {
        seed: 5,
        ..Default::default()
    });
    let mut b = World::new(WorldConfig {
        seed: 77,
        ..Default::default()
    });
    b.set_tuning("walk_speed", 9.0);
    let mut interleaved = Vec::new();
    for _ in 0..600 {
        let cb = vec![0.3f32; b.pawns().len() * 10];
        b.step(&cb, &[]);
        let ca = commands(&a, a.tick());
        a.step(&ca, &[]);
        interleaved.push(a.state_hash());
        b.set_tuning("jump_height", 1.0 + (b.tick() % 10) as f64 * 0.1);
    }
    assert_eq!(alone, interleaved);
}

#[test]
fn recorded_effective_inputs_reproduce_the_match() {
    let mut live = World::new(WorldConfig {
        seed: 3,
        ..Default::default()
    });
    let mut recorded: Vec<Vec<f32>> = Vec::new();
    for _ in 0..900 {
        let c = commands(&live, live.tick());
        live.step(&c, &[]);
        recorded.push(
            live.applied_inputs()
                .iter()
                .flat_map(|s| s.to_array())
                .collect(),
        );
    }
    // Same seed: weapon spread and recoil come from the gameplay streams.
    let mut replay = World::new(WorldConfig {
        seed: 3,
        ..Default::default()
    });
    replay.set_replay_override(true);
    for c in &recorded {
        replay.step(c, &[]);
    }
    for (a, b) in live.pawns().iter().zip(replay.pawns()) {
        assert_eq!(a.position(), b.position(), "actor {}", a.id);
        assert_eq!(a.body.velocity, b.body.velocity);
        assert_eq!((a.yaw, a.pitch), (b.yaw, b.pitch));
        assert_eq!(a.health, b.health);
        assert_eq!(a.weapon.mag, b.weapon.mag);
    }
}

#[test]
fn changing_only_the_look_command_changes_the_next_pose_only() {
    let mut a = World::new(WorldConfig {
        seed: 4,
        ..Default::default()
    });
    for _ in 0..120 {
        let c = commands(&a, a.tick());
        a.step(&c, &[]);
    }
    let mut b = a.clone();
    let before = (a.pawn(0).position(), a.pawn(0).yaw, a.pawn(0).pitch);
    assert_eq!(
        before,
        (b.pawn(0).position(), b.pawn(0).yaw, b.pawn(0).pitch)
    );
    let mut ca = commands(&a, a.tick());
    let mut cb = ca.clone();
    cb[2] = 0.5;
    ca[2] = -0.5;
    a.step(&ca, &[]);
    b.step(&cb, &[]);
    assert_ne!(a.pawn(0).yaw, b.pawn(0).yaw);
}

#[test]
fn ads_burst_kills_static_dummy_at_8m_and_reload_refills() {
    let mut w = World::new(WorldConfig {
        seed: 11,
        populate: false,
        ..Default::default()
    });
    let player = w.add_pawn(
        PawnKind::Player,
        ControllerSpec::External,
        Vec3::new(0.0, 0.05, 6.0),
        0.0,
    );
    let dummy = w.add_pawn(
        PawnKind::Dummy,
        ControllerSpec::Scripted(sim::ScriptMode::Static),
        Vec3::new(0.0, 0.05, -2.0),
        0.0,
    );
    let mut c = vec![0.0f32; 20];
    // Settle, then pitch down ~3° toward the chest (1.64 m eye, 1.22 m chest, 8 m).
    for _ in 0..10 {
        w.step(&c, &[]);
    }
    let deg = (0.42f64 / 8.0).atan().to_degrees();
    c[3] = (-deg / 18.0) as f32;
    w.step(&c, &[]);
    c[3] = 0.0;
    c[5] = 1.0;
    for _ in 0..15 {
        w.step(&c, &[]);
    }
    let (mut shots, mut hits, mut killed) = (0, 0, false);
    c[4] = 1.0;
    for _ in 0..60 {
        w.step(&c, &[]);
        for e in w.events() {
            match e.kind {
                EventKind::Fired { .. } if e.actor == player => shots += 1,
                EventKind::Hit { killed: k, .. } if e.actor == player => {
                    hits += 1;
                    killed |= k;
                }
                _ => {}
            }
        }
        if killed {
            break;
        }
    }
    assert!(killed, "shots {shots} hits {hits}");
    assert!(hits >= 5 && shots <= 8, "shots {shots} hits {hits}");
    assert!(w.pawn(dummy).dead);

    // Reload by button.
    c[4] = 0.0;
    c[5] = 0.0;
    w.step(&c, &[]);
    c[9] = 1.0;
    w.step(&c, &[]);
    c[9] = 0.0;
    for _ in 0..120 {
        w.step(&c, &[]);
    }
    let wpn = &w.pawn(player).weapon;
    assert_eq!((wpn.mag, wpn.reserve), (30, 150 - shots));

    // The dummy respawns after two seconds.
    for _ in 0..60 {
        w.step(&c, &[]);
    }
    assert!(!w.pawn(dummy).dead);
    assert_eq!(w.pawn(dummy).health, 100.0);
}

#[test]
fn dummies_strafe_jump_and_stay_in_arena() {
    let mut w = World::new(WorldConfig::default());
    let start: Vec<Vec3> = w.pawns().iter().map(|p| p.position()).collect();
    let mut jumped = vec![false; w.pawns().len()];
    let mut crouched = vec![false; w.pawns().len()];
    for _ in 0..1200 {
        w.step(&[], &[]);
        for e in w.events() {
            if e.kind == EventKind::Jumped {
                jumped[e.actor as usize] = true;
            }
        }
        for p in w.pawns() {
            crouched[p.id as usize] |= p.crouch_amount > 0.9;
            let q = p.position();
            assert!(
                q.x.abs() < 20.0 && q.z.abs() < 20.0 && q.y > -0.01 && q.y < 1.5,
                "actor {} at {q:?}",
                p.id
            );
        }
    }
    let moved: Vec<f64> = w
        .pawns()
        .iter()
        .zip(&start)
        .map(|(p, s)| (p.position() - *s).horizontal().length())
        .collect();
    assert!(moved[1] < 0.01, "static dummy must not move");
    assert!(jumped[4], "strafe-jump dummy jumps");
    assert!(crouched[3], "strafe-crouch dummy crouches");
    assert!(w
        .pawns()
        .iter()
        .filter(|p| p.id != 4)
        .all(|p| p.is_on_floor()));
}
