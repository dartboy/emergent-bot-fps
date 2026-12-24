//! Healing over time: when it starts, how fast it runs and who gets it.

use sim::{ControllerSpec, MapSpec, PawnKind, World, WorldConfig};

const DELAY: usize = 120;

/// The default arena with nobody shooting: healing after 2 s at 30 per second.
fn world() -> World {
    let mut w = World::new(WorldConfig {
        opponent: ControllerSpec::External,
        ..Default::default()
    });
    w.set_tuning("health_regen_delay", 2.0);
    w.set_tuning("health_regen_rate", 30.0);
    w
}

fn idle(w: &mut World, ticks: usize) {
    for _ in 0..ticks {
        w.step(&[], &[]);
    }
}

#[test]
fn heals_after_the_delay_at_the_set_rate_up_to_full() {
    let mut w = world();
    w.apply_damage(0, 50.0, None);
    idle(&mut w, DELAY);
    assert_eq!(w.pawn(0).health, 50.0, "no healing during the delay");
    idle(&mut w, 1);
    assert!(w.pawn(0).health > 50.0, "healing starts right after it");
    idle(&mut w, 59);
    assert!((w.pawn(0).health - 80.0).abs() < 1e-9);
    idle(&mut w, 120);
    assert_eq!(w.pawn(0).health, w.pawn(0).max_health);
}

#[test]
fn damage_restarts_the_delay() {
    let mut w = world();
    w.apply_damage(0, 50.0, None);
    idle(&mut w, DELAY - 1);
    w.apply_damage(0, 10.0, None);
    idle(&mut w, DELAY);
    assert_eq!(w.pawn(0).health, 40.0);
    idle(&mut w, 60);
    assert!((w.pawn(0).health - 70.0).abs() < 1e-9);
    // A hit while healing stops it too.
    w.apply_damage(0, 10.0, None);
    let hurt = w.pawn(0).health;
    idle(&mut w, DELAY);
    assert_eq!(w.pawn(0).health, hurt);
}

#[test]
fn zero_rate_the_dead_and_dummies_do_not_heal() {
    let mut w = world();
    w.set_tuning("health_regen_rate", 0.0);
    w.apply_damage(0, 50.0, None);
    idle(&mut w, 600);
    assert_eq!(w.pawn(0).health, 50.0);

    let mut w = world();
    w.set_tuning("respawn_time", 10.0);
    w.set_tuning("health_regen_delay", 0.0);
    let dummy = w
        .pawns()
        .iter()
        .find(|p| p.kind == PawnKind::Dummy)
        .expect("the arena has dummies")
        .id;
    w.apply_damage(dummy, 50.0, None);
    assert!(w.apply_damage(0, 1000.0, None));
    idle(&mut w, 300);
    assert_eq!(w.pawn(dummy).health, 50.0);
    assert!(w.pawn(0).dead);
    assert_eq!(w.pawn(0).health, 0.0);
}

#[test]
fn the_bot_opponent_heals_like_the_player() {
    let mut w = World::new(WorldConfig {
        map: MapSpec::from_parts("generated", Some("1"), Some("A")).unwrap(),
        opponent: ControllerSpec::External,
        ..Default::default()
    });
    for actor in [0, 1] {
        w.apply_damage(actor, 50.0, None);
    }
    let wait = (w.tuning().health_regen_delay * 60.0) as usize;
    idle(&mut w, wait + 60);
    assert!(w.pawn(1).health > 50.0);
    assert_eq!(w.pawn(0).health, w.pawn(1).health);
}

#[test]
fn snapshot_keeps_the_healing_timer() {
    let mut w = world();
    w.apply_damage(0, 50.0, None);
    idle(&mut w, DELAY - 10);
    let snap = w.snapshot();
    let run = |w: &mut World| {
        (0..60)
            .map(|_| {
                w.step(&[], &[]);
                w.state_hash()
            })
            .collect::<Vec<_>>()
    };
    let first = run(&mut w);
    assert!(w.pawn(0).health > 50.0);
    w.restore(&snap);
    assert_eq!(run(&mut w), first);
}

#[test]
fn chase_follows_route_and_heals_only_to_forty() {
    for preset in ["hide", "run", "long_hide", "double_back", "fight_back"] {
        let mut w = World::new(WorldConfig {
            map: MapSpec::from_parts("generated", Some("1"), Some("A")).unwrap(),
            ..Default::default()
        });
        let mut setup = sim::scenario::Setup::default();
        setup.kind = sim::scenario::Kind::Chase;
        setup.params.preset = preset.into();
        w.configure_scenario(&setup).unwrap();
        let start = w.pawn(1).position();
        assert_eq!(w.pawn(1).health, 40.);
        assert_eq!(w.pawn(1).max_health, 40.);
        w.apply_damage(1, 20., None);
        let mut moved: f64 = 0.;
        for _ in 0..330 {
            idle(&mut w, 1);
            moved = moved.max((w.pawn(1).position() - start).horizontal().length());
        }
        assert!(moved > 1., "{preset} {moved}");
        assert_eq!(w.pawn(1).health, 40.);
    }
}
