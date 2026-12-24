//! Bots: bot-vs-bot matches, decision scheduling, state features, hearing
//! and damage direction, and resets on respawn.

use sim::bot::action::{intent_logits, LOOK_BINS};
use sim::bot::{step_world, Bot, BotConfig, PolicySource, LOGITS_SIZE, STALE_TICKS};
use sim::{ControllerSpec, EventKind, MapSpec, PawnKind, Vec3, World, WorldConfig};

/// A generated map whose opponent slot (actor 1) is external, so both
/// actors can be bots.
fn duel_map(map_seed: &str, seed: u64) -> World {
    World::new(WorldConfig {
        seed,
        map: MapSpec::from_parts("generated", Some(map_seed), Some("A")).unwrap(),
        opponent: ControllerSpec::External,
        ..Default::default()
    })
}

fn bots(w: &World, a: PolicySource, b: PolicySource) -> Vec<Bot> {
    let cfg = |policy| BotConfig {
        policy,
        ..BotConfig::default()
    };
    vec![Bot::new(w.seed(), 0, cfg(a)), Bot::new(w.seed(), 1, cfg(b))]
}

#[derive(Default, Debug, PartialEq)]
struct Tally {
    shots: [u32; 2],
    hits: [u32; 2],
    kills: [u32; 2],
    commands: Vec<f32>,
}

fn play(w: &mut World, bots: &mut [Bot], ticks: usize) -> Tally {
    let n = w.pawns().len();
    let mut cmd = vec![0f32; n * 10];
    let mut tally = Tally::default();
    for _ in 0..ticks {
        for b in bots.iter_mut() {
            b.capture(w);
        }
        cmd.fill(0.0);
        step_world(w, bots, &mut cmd);
        tally.commands.extend_from_slice(&cmd);
        for e in w.events() {
            let a = e.actor as usize;
            match e.kind {
                EventKind::Fired { .. } if a < 2 => tally.shots[a] += 1,
                EventKind::Hit { killed, .. } if a < 2 => {
                    tally.hits[a] += 1;
                    tally.kills[a] += killed as u32;
                }
                _ => {}
            }
        }
    }
    tally
}

/// Every decision period is answered and none is dropped. Whether bots meet
/// on generated maps is the encounter gate (`tests/encounter.rs`).
#[test]
fn scripted_bots_decide_every_period() {
    let mut w = duel_map("3", 7);
    assert_eq!(w.pawns().len(), 2);
    let mut b = bots(
        &w,
        PolicySource::Scripted(sim::bot::ScriptedPreset::Classic),
        PolicySource::Scripted(sim::bot::ScriptedPreset::Classic),
    );
    let t = play(&mut w, &mut b, 60 * 60);
    eprintln!(
        "scripted vs scripted: {:?} {:?} {:?}",
        t.shots, t.hits, t.kills
    );
    // 1,200 periods in 60 s, fewer while dead and waiting to respawn.
    assert!(t.kills.iter().sum::<u32>() > 0, "bots fight: {:?}", t.kills);
    assert!(b.iter().all(|b| b.decisions() > 600 && b.dropped() == 0));
}

#[test]
fn bot_matches_are_deterministic() {
    let run = || {
        let mut w = duel_map("3", 11);
        let mut b = bots(
            &w,
            PolicySource::Scripted(sim::bot::ScriptedPreset::Classic),
            PolicySource::Random,
        );
        b[1].config.temperature = 1.0;
        let t = play(&mut w, &mut b, 1800);
        (t, w.state_hash())
    };
    let (a, ha) = run();
    let (b, hb) = run();
    assert_eq!(ha, hb);
    assert_eq!(a, b);
}

#[test]
fn recorded_commands_replay_without_bots() {
    let mut w = duel_map("2", 5);
    let mut b = bots(
        &w,
        PolicySource::Scripted(sim::bot::ScriptedPreset::Classic),
        PolicySource::Random,
    );
    let t = play(&mut w, &mut b, 900);
    let mut r = duel_map("2", 5);
    for row in t.commands.chunks(20) {
        r.step(row, &[]);
    }
    assert_eq!(r.state_hash(), w.state_hash());
}

// ---------------------------------------------------------------- scheduling

/// Arena floor with two external pawns facing each other 10 m apart.
fn facing() -> World {
    let mut w = World::new(WorldConfig {
        populate: false,
        ..Default::default()
    });
    // Actor 0 faces -Z (yaw 0); actor 1 faces +Z (yaw pi).
    w.add_pawn(
        PawnKind::Player,
        ControllerSpec::External,
        Vec3::new(-14.0, 0.05, 16.0),
        0.0,
    );
    w.add_pawn(
        PawnKind::Dummy,
        ControllerSpec::External,
        Vec3::new(-14.0, 0.05, 6.0),
        std::f64::consts::PI,
    );
    w
}

fn external(w: &World, actor: u32, delay: u64) -> Bot {
    Bot::new(
        w.seed(),
        actor,
        BotConfig {
            policy: PolicySource::External,
            temperature: 0.0,
            reaction_delay: delay,
            inertia: false,
            perception_delay: false,
            ..Default::default()
        },
    )
}

fn turn_right_logits() -> [f32; LOGITS_SIZE] {
    let mut l = [0f32; LOGITS_SIZE];
    intent_logits([0.0, 0.0], [0.3, 0.0], [false; 6], &mut l);
    l
}

#[test]
fn decisions_apply_on_the_next_tick_and_go_stale() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    assert!(b.capture(&w));
    assert!(b.first_of_life());
    assert_eq!(b.awaiting(), Some(0));
    assert!(b.submit(0, &turn_right_logits()));
    assert!(!b.submit(0, &turn_right_logits()), "answered twice");
    // Not on the capture tick itself.
    assert_eq!(b.command(0)[2], 0.0);
    assert_eq!(b.command(1)[2], LOOK_BINS[18] as f32);
    // Held, then neutral once stale with nothing newer.
    assert_eq!(b.command(1 + STALE_TICKS - 1)[2], LOOK_BINS[18] as f32);
    assert_eq!(b.command(1 + STALE_TICKS)[2], 0.0);
    // Only capture ticks capture.
    let mut cmd = vec![0f32; 20];
    step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    assert!(!b.capture(&w));
}

#[test]
fn reaction_delay_and_stale_answers() {
    let mut w = facing();
    let mut b = external(&w, 0, 4);
    b.capture(&w);
    let mut cmd = vec![0f32; 20];
    for _ in 0..3 {
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    // Tick 3: a new capture; the tick-0 one can no longer be answered.
    assert!(b.capture(&w));
    assert!(!b.submit(0, &turn_right_logits()));
    assert_eq!(b.dropped(), 1);
    assert!(b.submit(3, &turn_right_logits()));
    assert_eq!(b.command(3 + 4)[2], 0.0);
    assert_eq!(b.command(3 + 1 + 4)[2], LOOK_BINS[18] as f32);
}

#[test]
fn turning_bot_turns_right() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    let yaw0 = w.pawn(0).yaw;
    let mut cmd = vec![0f32; 20];
    for _ in 0..30 {
        if b.capture(&w) {
            let t = b.awaiting().unwrap();
            b.submit(t, &turn_right_logits());
        }
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    // Yaw is positive left, so turning right lowers it.
    assert!(w.pawn(0).yaw < yaw0 - 1.0);
    // The state saw the turn: look_delta_x positive (right).
    assert!(b.state()[6] > 0.0, "{}", b.state()[6]);
}

// ---------------------------------------------------------------- features

#[test]
fn first_observation_has_full_health_and_ammo_and_no_history() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    // Let the pawns settle onto the floor; the first capture is at tick 9.
    let mut cmd = vec![0f32; 20];
    for _ in 0..9 {
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    assert!(b.capture(&w));
    assert!(b.first_of_life());
    let s = b.state();
    assert_eq!(s[19], 1.0, "health");
    assert_eq!(s[20], 1.0, "mag fraction");
    assert_eq!(s[21], 1.0, "30 rounds / 30");
    assert_eq!(s[22], 1.0, "reserve fraction");
    assert_eq!(s[8], 1.0, "grounded");
    assert_eq!((s[4], s[5]), (0.0, 1.0), "yaw 0");
    assert!(s[6..8]
        .iter()
        .chain(&s[30..34])
        .chain(&s[42..56])
        .all(|&x| x == 0.0));
    // The opponent straight ahead shows up in the spot channels, centred.
    let v = b.vision();
    let plane = 96 * 96;
    let (k, peak) = v[8 * plane..9 * plane]
        .iter()
        .enumerate()
        .fold((0, 0.0f32), |a, (k, &x)| if x > a.1 { (k, x) } else { a });
    assert!(
        peak > 0.5 && ((k % 96) as i32 - 48).abs() <= 1,
        "peak {peak} at {k}"
    );
}

#[test]
fn hearing_and_damage_point_at_the_shooter() {
    let mut w = facing();
    // Actor 0 (listener) turns to face +X: actor 1 is then on its left.
    let mut listener = external(&w, 0, 0);
    let mut shooter = Bot::new(w.seed(), 1, BotConfig::default());
    let mut cmd = vec![0f32; 20];
    // Turn the listener 90 degrees right: 5 ticks at full rate = 90 degrees.
    for _ in 0..5 {
        cmd.fill(0.0);
        cmd[2] = 1.0;
        w.step(&cmd, &[]);
    }
    // Shooter fires straight at the listener for half a second.
    for _ in 0..30 {
        cmd.fill(0.0);
        cmd[10 + 4] = 1.0;
        w.step(&cmd, &[]);
        listener.after_step(&w);
        shooter.after_step(&w);
    }
    let h = listener.senses().hearing;
    let loudest = (0..8).max_by(|&a, &b| h[a].total_cmp(&h[b])).unwrap();
    assert_eq!(loudest, 6, "shots from the left: {h:?}");
    assert!(
        w.pawn(0).health < w.pawn(0).max_health,
        "the listener was hit"
    );
    // Intensity fades after each hit; the direction is what matters here.
    let (s, c) = listener.senses().damage_feature(w.pawn(0).yaw);
    let i = (s * s + c * c).sqrt();
    assert!(i > 0.5 && s / i < -0.95, "damage from the left: {s} {c}");
}

#[test]
fn respawn_resets_the_bot() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    b.capture(&w);
    b.submit(0, &turn_right_logits());
    let mut cmd = vec![0f32; 20];
    step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    w.apply_damage(0, 1000.0, None);
    assert!(w.pawn(0).dead);
    // Dead: no captures.
    while w.pawn(0).dead {
        if w.tick().is_multiple_of(3) {
            assert!(!b.capture(&w));
        }
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    // Respawned this tick: the next capture starts a new life.
    while !b.capture(&w) {
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    assert!(b.first_of_life());
    assert!(b.state()[42..56].iter().all(|&x| x == 0.0));
    assert_eq!(b.command(w.tick())[2], 0.0, "old decisions are gone");
}

#[test]
fn seeded_scripted_presets_round_trip_and_repeat() {
    use sim::bot::ScriptedPreset;
    use sim::rng::Rng;
    assert_eq!(
        PolicySource::from_name("scripted"),
        Some(PolicySource::Scripted(ScriptedPreset::Classic))
    );
    for preset in ScriptedPreset::ALL {
        let policy = PolicySource::Scripted(preset);
        assert_eq!(PolicySource::from_name(policy.name()), Some(policy));
        let knobs = preset.knobs();
        let mut rng = Rng::from_state(912);
        assert_eq!(knobs.jitter(preset, &mut rng, 0.0), knobs);
        let ranges = preset.jitter_ranges();
        for (name, lo, hi) in &ranges {
            let v = knobs.values().into_iter().find(|f| f.0 == *name).unwrap().1;
            assert!(
                (*lo..=*hi).contains(&v),
                "{preset:?} {name}={v} outside {lo}..={hi}"
            );
        }
        let mut gained = false;
        for _ in 0..32 {
            let j = knobs.jitter(preset, &mut rng, 1.5);
            assert_eq!(j.engage_mode, knobs.engage_mode);
            assert_eq!(j.tags_to_hunt, 5);
            assert!(j.fire_delay_min_ms <= j.fire_delay_max_ms);
            let fields = j.values().map(|(name, value)| (name.to_string(), value));
            assert_eq!(knobs.with_overrides(&fields).unwrap(), j);
            for ((name, old), (_, new)) in knobs.values().into_iter().zip(j.values()) {
                match ranges.iter().find(|r| r.0 == name) {
                    Some(&(_, lo, hi)) => {
                        assert!(new >= lo - 0.5 && new <= hi + 0.5, "{name}={new}")
                    }
                    None if old == 0.0 => assert_eq!(new, 0.0, "{name}"),
                    None => {}
                }
                gained |= old == 0.0 && new != 0.0;
            }
        }
        if preset == ScriptedPreset::Classic {
            assert!(gained, "jittered classic gains settings it leaves at 0");
        }
        let run = || {
            let mut w = facing();
            let mut pair = bots(&w, policy, PolicySource::Random);
            pair[0].config.temperature = 1.0;
            let trace = play(&mut w, &mut pair, 120);
            assert!(pair[0].decisions() > 0 && pair[0].dropped() == 0);
            if preset == ScriptedPreset::Tagger {
                assert_eq!(trace.shots[0], 0);
            }
            trace
        };
        assert_eq!(run(), run(), "{preset:?}");
    }
    for (name, value) in [
        ("unknown", 0.0),
        ("tags_to_hunt", 4.0),
        ("aim_gain", f64::NAN),
        ("engage_mode", 1.5),
        ("fire_delay_min_ms", 1.0),
        ("ads_chance", 1.1),
    ] {
        assert!(ScriptedPreset::Classic
            .knobs()
            .with_overrides(&[(name.to_string(), value)])
            .is_err());
    }
}

#[test]
fn motor_caps_brakes_clips_and_resets() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    b.config.inertia = true;
    let mut cmd = [0.0; 20];
    let mut l = [0.0; LOGITS_SIZE];
    intent_logits(
        [0.5, 0.0],
        [1.0, 0.0],
        [true, true, false, false, false, false],
        &mut l,
    );
    b.capture(&w);
    assert!(b.submit(0, &l));
    for t in 0..16 {
        let a = b.command(t);
        assert_eq!(a, b.command(t));
        if t > 0 {
            assert_eq!(&a[4..6], &[1.0, 1.0]);
            assert!((a[2] - ((t as f32 - 0.5) / 6.0).min(1.0)).abs() < 1e-6);
        }
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
    }
    let mut travel = 0.;
    for t in 16..=22 {
        let a = b.command(t);
        assert_eq!(a[0], 0.);
        assert_eq!(a[4], 0.);
        travel += 18. * a[2];
    }
    assert!((travel - 54.).abs() < 1e-5);
    for y in [-1., 1.] {
        let mut w = facing();
        b.set_policy(PolicySource::External);
        b.reset();
        intent_logits([0.; 2], [1., y], [false; 6], &mut l);
        for _ in 0..12 {
            if b.capture(&w) {
                b.submit(w.tick(), &l);
            }
            step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
            assert!(cmd[2] * cmd[2] + cmd[3] * cmd[3] <= 1.000001);
        }
        b.capture(&w);
        assert!((w.pawn(0).pitch.to_degrees() - 89. * y).abs() < 1e-4);
        assert_eq!(b.state()[55], 0.);
        assert!(b.state()[54] > 0.6);
        b.set_policy(PolicySource::Random);
        assert_eq!(b.command(w.tick()), [0.; 10]);
    }
}

#[test]
fn delayed_frames_are_ordered_isolated_and_reset() {
    for seed in [7, 42, 99] {
        let mut w = facing();
        let mut b = Bot::new(
            seed,
            0,
            BotConfig {
                policy: PolicySource::External,
                perception_delay: true,
                ..Default::default()
            },
        );
        let mut other = facing();
        let mut c = b.clone();
        let mut last = None;
        let mut ages = [false; 5];
        for tick in 0..1200 {
            if b.capture(&w) {
                let s = b.state();
                if s[56] == 0. {
                    assert_eq!(s[61], 0.);
                }
                if s[56] == 0. {
                    assert!(tick < 12 && b.vision().iter().all(|&v| v == 0.));
                } else {
                    let age = (s[57] * 4.) as usize;
                    assert!((2..=4).contains(&age));
                    ages[age] = true;
                    let source = tick - age * 3;
                    if let Some(old) = last {
                        assert!((old..=old + 6).contains(&source));
                    }
                    last = Some(source);
                }
            }
            if tick <= 6 && c.capture(&other) {
                assert_eq!(b.vision(), c.vision());
                assert_eq!(b.state(), c.state());
            }
            w.step(&[], &[]);
            b.after_step(&w);
            if tick < 6 {
                let mut cmd = [0.; 20];
                cmd[10] = 1.;
                cmd[14] = 1.;
                cmd[12] = 1.;
                other.step(&cmd, &[]);
                c.after_step(&other);
            }
        }
        assert!(ages[2..].iter().filter(|&&a| a).count() > 1);
        b.reset();
        assert!(b.capture(&w));
        assert_eq!(b.state()[56], 0.);
    }
}

#[test]
fn damage_sound_and_ads_use_the_delivered_pose() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    b.config.perception_delay = true;
    let mut cmd = [0.; 20];
    // At tick zero, record a shot from ahead. The listener then turns right.
    for t in 0..=15 {
        if b.capture(&w) {
            let s = b.state();
            let source = t as i32 - (12. * s[57]) as i32;
            if t > 0 {
                assert!(s[19] < 1.);
                assert!(s[26] > 0.);
            }
            if s[56] == 0. || source == 0 {
                assert!(s[31..42].iter().all(|&x| x == 0.));
                assert_eq!(s[60], 0.);
            } else if source == 3 {
                assert!(s[31] > 0. && s[32] < -0.8 && s[33].abs() < 1e-5);
                assert!(s[40] > 0. && s[34] == 0.);
                assert!(s[60] > 0. && s[60] < s[26]);
                assert!((s[58] - 0.3).abs() < 1e-5);
                return;
            }
        }
        cmd[14] = if t == 0 { 1. } else { 0. };
        cmd[2] = if (1..=5).contains(&t) { 1. } else { 0. };
        cmd[5] = 1.;
        w.step(&cmd, &[]);
        b.after_step(&w);
    }
    panic!("never delivered the first shot");
}

#[test]
fn guess_choices_do_not_change_motor_or_evidence() {
    let mut w = facing();
    let mut b = external(&w, 0, 0);
    b.config.inertia = true;
    let mut reference = b.clone();
    let mut cmd = [0.; 20];
    for t in 0..36 {
        if b.capture(&w) {
            assert!(reference.capture(&w));
            assert_eq!(&reference.state()[..70], &b.state()[..70]);
            let mut l = turn_right_logits();
            assert!(reference.submit(t, &l));
            let choice = t as usize / 3;
            l[52 + choice] = 100.;
            assert!(b.submit(t, &l));
            assert_eq!(b.last_action().unwrap().marker as usize, choice);
        }
        assert_eq!(b.command(t), reference.command(t));
        step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
        reference.after_step(&w);
    }
}

/// Seconds in which Classic turned more than a full circle and a half, on
/// real maps against a player who sprints, jumps and changes direction.
#[test]
fn classic_does_not_spin_in_any_feel_mode() {
    for (inertia, perception_delay) in [(false, false), (true, false), (true, true)] {
        let mut spins = 0;
        for seed in 0..4u64 {
            let mut w = duel_map(&seed.to_string(), seed);
            let config = BotConfig {
                inertia,
                perception_delay,
                ..Default::default()
            };
            let mut b = Bot::new(seed, 1, config);
            let mut turned = 0.0;
            for t in 0..1800u64 {
                b.capture(&w);
                let mut cmd = [0.; 20];
                cmd[0] = if (t / 37) % 2 == 0 { 1. } else { -1. };
                cmd[1] = 0.8;
                cmd[2] = 0.1 * cmd[0];
                cmd[6] = f32::from((t / 20) % 4 == 0);
                cmd[8] = 1.;
                step_world(&mut w, std::slice::from_mut(&mut b), &mut cmd);
                turned += 18. * cmd[12].abs();
                if t % 60 == 59 {
                    spins += u32::from(turned > 540.);
                    turned = 0.;
                }
            }
        }
        assert_eq!(spins, 0, "inertia {inertia}, delay {perception_delay}");
    }
}

/// Delayed sight shows the source of a hit or sound late. Once facing it, the
/// bot must hold that heading, not follow the search hint away from it.
#[test]
fn classic_holds_its_heading_toward_a_hit_or_sound() {
    use sim::bot::policy::scripted_logits_guided;
    let vision = vec![0.; sim::bot::VISION_SIZE];
    let look = |cue: Option<usize>| {
        let mut state = [0.; sim::bot::STATE_SIZE];
        if let Some(i) = cue {
            state[i] = 1.;
        }
        let mut l = [0.; LOGITS_SIZE];
        scripted_logits_guided(&vision, &state, Some(-30.), true, &mut l);
        LOOK_BINS[(0..21)
            .max_by(|&a, &b| l[4 + a].total_cmp(&l[4 + b]))
            .unwrap()]
    };
    assert!(look(None) < 0., "searching follows the hint");
    // Damage from straight ahead, then a sound from straight ahead.
    assert_eq!(look(Some(33)), 0.);
    assert_eq!(look(Some(34)), 0.);
}

#[test]
fn hidden_routes_do_not_change_any_policy_input() {
    for delay in [false, true] {
        let (mut a, mut b) = (facing(), facing());
        let mut x = external(&a, 0, 0);
        x.config.perception_delay = delay;
        let mut y = x.clone();
        for t in 0..90 {
            if x.capture(&a) {
                assert!(y.capture(&b));
                assert_eq!(x.vision(), y.vision());
                assert_eq!(x.state(), y.state());
                if t >= 15 {
                    assert_eq!(x.state()[61], 1.);
                    assert_eq!(x.state()[70], 1.);
                }
                let mut l = turn_right_logits();
                l[55] = 100.;
                assert!(x.submit(t, &l) && y.submit(t, &l));
            }
            let mut cmd = [0.; 20];
            if (15..25).contains(&t) {
                cmd[2] = 1.;
            }
            if t > 30 {
                cmd[10] = 0.4;
            }
            a.step(&cmd, &[]);
            cmd[10] *= -1.;
            b.step(&cmd, &[]);
            // Suppress sounds by omitting after_step for both listeners.
        }
        assert_ne!(a.pawn(1).position(), b.pawn(1).position());
    }
}
