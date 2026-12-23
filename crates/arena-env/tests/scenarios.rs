use arena_env::{EnvConfig, OutputBuffers, VecEnv};
use serde_json::{json, Value};
use sim::{
    bot::LOGITS_SIZE,
    level::{flags, object_class},
    vision::PLANE_BYTES,
};

fn config(scenarios: Value) -> EnvConfig {
    EnvConfig::from_json(
        &json!({"worlds":1,"threads":1,"match_seconds":0.2,
        "actors":[{"policy":"external","temperature":0.},{"policy":"external","temperature":0.}],
        "scenarios":scenarios})
        .to_string(),
    )
    .unwrap()
}
fn forward() -> [f32; 2 * LOGITS_SIZE] {
    let mut l = [0.; 2 * LOGITS_SIZE];
    l[1] = 3.;
    l[14] = 5.;
    l[35] = 5.;
    l
}

#[test]
fn deterministic_and_no_phantom_decisions() {
    for kind in [
        "move_goal",
        "navigate_goal",
        "explore",
        "dummy",
        "bot",
        "match",
    ] {
        let cfg = config(
            json!([{"kind":kind,"id":"test","params":{"seconds":0.2},"reward":{"goal_reached":10.,"goal_approach":3.}}]),
        );
        let run = || {
            let mut env = VecEnv::new(cfg.clone()).unwrap();
            let mut out = OutputBuffers::new(2);
            env.reset(out.outputs());
            env.record_next(0, json!({}));
            for _ in 0..8 {
                assert_eq!(out.valid[1], u8::from(kind == "match"));
                env.step(&forward(), out.outputs());
                assert_eq!(out.acted[1], u8::from(kind == "match"));
            }
            let episodes = env.take_episodes();
            assert_eq!(episodes.len(), 2);
            for e in &episodes {
                assert_eq!(e.scenario, "test");
                if matches!(kind, "bot" | "match") {
                    assert_eq!(e.actors[0].reward, 0.);
                }
                if !matches!(kind, "bot" | "match") {
                    assert_eq!(e.actors[1].decisions, 0);
                }
            }
            (
                serde_json::to_string(&episodes).unwrap(),
                env.take_recordings(),
            )
        };
        assert_eq!(run(), run(), "{kind}");
    }
}

#[test]
fn weighted_draws_repeat_across_threads_and_vary_by_seed() {
    let draw = |threads, seed| {
        let mut cfg = config(json!([
            {"id":"a","kind":"move_goal","weight":3,"params":{"seconds":0.05,"room_size":12}},
            {"id":"b","kind":"dummy","params":{"seconds":0.05,"room_size":12}},
            {"id":"off","kind":"match","weight":0}
        ]));
        cfg.worlds = 8;
        cfg.threads = threads;
        cfg.seed = seed;
        let mut env = VecEnv::new(cfg).unwrap();
        let mut out = OutputBuffers::new(env.slots());
        let logits = vec![0.; LOGITS_SIZE * env.slots()];
        env.reset(out.outputs());
        for _ in 0..16 {
            env.step(&logits, out.outputs());
        }
        env.take_episodes()
            .into_iter()
            .map(|e| e.scenario)
            .collect::<Vec<_>>()
    };
    let ids = draw(1, 7);
    assert_eq!(ids, draw(4, 7));
    assert_ne!(ids, draw(4, 8));
    assert!(ids.iter().all(|s| s != "off"));
    assert!((75..115).contains(&ids.iter().filter(|s| *s == "a").count()));
}

#[test]
fn explicit_match_preserves_default_world_and_reward() {
    let cfg = config(json!([{"id":"match","kind":"match"}]));
    let plain = EnvConfig {
        scenarios: vec![],
        ..cfg.clone()
    };
    let play = |cfg| {
        let mut env = VecEnv::new(cfg).unwrap();
        let mut out = OutputBuffers::new(2);
        env.reset(out.outputs());
        let mut hashes = vec![];
        for _ in 0..12 {
            env.step(&forward(), out.outputs());
            hashes.push(env.arenas()[0].world().state_hash());
        }
        (hashes, serde_json::to_string(&env.take_episodes()).unwrap())
    };
    assert_eq!(play(cfg), play(plain));
}

#[test]
fn invalid_drills_are_rejected_even_when_locked() {
    for bad in [
        json!({"id":"off","kind":"dummy","params":{"motion":"fly"}}),
        json!({"id":"off","kind":"bot","params":{"knobs":{"unknown":1.}}}),
        json!({"id":"off","kind":"bot","reward":{"unknown":1.}}),
        json!({"id":"off","kind":"move_goal","params":{"distance":[10,5]}}),
        json!({"id":"off","kind":"navigate_goal","params":{"size_weights":[0,0,0]}}),
        json!({"id":"live","kind":"match"}),
    ] {
        let mut bad = bad;
        bad["weight"] = json!(0.);
        let data = json!({"scenarios":[{"id":"live","kind":"match"},bad]});
        assert!(EnvConfig::from_json(&data.to_string()).is_err(), "{data}");
    }
}

#[test]
fn weights_replace_only_at_episode_boundary() {
    let mut env = VecEnv::new(config(json!([
        {"id":"solo","kind":"explore","params":{"seconds":0.1}},
        {"id":"game","kind":"match","weight":0.}
    ])))
    .unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    assert_eq!(out.valid, [1, 0]);
    assert!(env
        .set_scenario_weights([("missing".into(), 1.)].into())
        .is_err());
    assert!(env
        .set_scenario_weights([("solo".into(), 0.)].into())
        .is_err());
    env.set_scenario_weights([("game".into(), 1.)].into())
        .unwrap();
    env.step(&forward(), out.outputs());
    assert_eq!(out.valid, [1, 0]);
    env.step(&forward(), out.outputs());
    assert_eq!(out.valid, [1, 1]);
    assert_eq!(out.acted, [1, 0]);
    assert_eq!(env.take_episodes()[0].scenario, "solo");
    assert_eq!(env.arenas()[0].scenario_id(), "game");
    env.set_scenario_weights([("solo".into(), 1.)].into())
        .unwrap();
    for _ in 0..4 {
        env.step(&forward(), out.outputs());
    }
    assert_eq!(out.valid, [1, 0]);
    assert_eq!(out.acted, [1, 1]);
}

#[test]
fn generated_paths_and_visibility() {
    for placement in ["visible", "hidden", "far"] {
        let mut cfg = config(
            json!([{"kind":"navigate_goal","id":"nav","params":{"placement":placement,"min_path":5.}}]),
        );
        // Inspect placement at tick zero, before a delayed frame can arrive.
        cfg.perception_delay = false;
        cfg.worlds = 96;
        cfg.threads = 4;
        let mut env = VecEnv::new(cfg).unwrap();
        let mut out = OutputBuffers::new(env.slots());
        env.reset(out.outputs());
        for a in env.arenas() {
            let w = a.world();
            assert_eq!(w.pawns().len(), 1);
            assert!(!w.placement_miss(), "{placement} {}", w.level().id);
            assert!(w.goal_distance().unwrap() >= 5.);
            let seen = a.bots()[0].planes()[PLANE_BYTES..2 * PLANE_BYTES]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[3] & object_class::OBJECTIVE != 0 && p[2] & flags::INTERACTABLE != 0);
            if placement != "far" {
                assert_eq!(seen, placement == "visible");
            }
            assert_eq!(
                seen,
                a.bots()[0].vision()[7 * 96 * 96..8 * 96 * 96].contains(&2.)
            );
        }
    }
}

#[test]
fn approach_telescopes_and_beacon_is_not_solid() {
    let mut env=VecEnv::new(config(json!([{"kind":"move_goal","id":"go","params":{"distance":[5.,6.],"bearing":[-4.,4.],"seconds":2.},"reward":{"goal_approach":0.5,"goal_reached":7.}}]))).unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    let mut w = env.arenas()[0].world().clone();
    let start = w.goal_distance().unwrap();
    let goal = w.beacon().unwrap().center;
    let mut sum = 0.;
    for _ in 0..40 {
        env.step(&forward(), out.outputs());
        sum += out.reward[0] as f64;
        if out.done[0] != 0 {
            break;
        }
    }
    let e = env.take_episodes().remove(0);
    assert!(e.success && e.goals_reached == 1 && e.time_to_goal.is_some());
    let mut cmd = [0.; sim::INPUT_FLOATS];
    cmd[1] = sim::math::tanh(3.) as f32;
    for _ in 0..e.ticks {
        w.step(&cmd, &[]);
    }
    assert_eq!(sum, 7. + 0.5 * (start - w.goal_distance().unwrap()));
    assert_eq!(sum, e.actors[0].reward);
    for _ in 0..40 {
        w.step(&cmd, &[]);
    }
    assert!(w.pawn(0).position().z < goal.z);
}

#[test]
fn multi_goal_resets_the_potential_and_terminates() {
    let mut env = VecEnv::new(config(json!([{
        "kind":"move_goal","id":"go",
        "params":{"goals":2,"distance":[3.,5.],"bearing":[-6.,6.],"seconds":4.},
        "reward":{"goal_reached":2.,"goal_approach":0.}
    }])))
    .unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    let initial = env.arenas()[0].world().beacon().unwrap().center;
    let mut changed = false;
    for _ in 0..80 {
        env.step(&forward(), out.outputs());
        if out.done[0] != 0 {
            break;
        }
        let w = env.arenas()[0].world();
        if w.goals_reached() == 1 {
            assert_ne!(w.beacon().unwrap().center, initial);
            changed = true;
        }
    }
    let e = env.take_episodes().remove(0);
    assert!(changed && e.success);
    assert_eq!(e.goals_reached, 2);
    assert_eq!(e.actors[0].reward, 4.);
    assert!(e.actors[0].distance_moved > 3.);
    assert!(e.actors[0].moving_share > 0.9);
}

#[test]
fn dummy_kill_records_hit_and_ends_early() {
    let mut env=VecEnv::new(config(json!([{
        "kind":"dummy","id":"aim","params":{"health":1.,"distance":[3.,4.],"bearing":[-5.,5.],"seconds":4.}
    }]))).unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    let mut fire = forward();
    fire[1] = 0.;
    fire[46] = 10.;
    for _ in 0..80 {
        env.step(&fire, out.outputs());
        if out.done[0] != 0 {
            break;
        }
    }
    let e = env.take_episodes().remove(0);
    assert!(e.success && e.ticks < 240 && e.dummy_kills == 1 && e.time_to_first_hit.is_some());
    assert!(e.actors[0].visible_seconds > 0. && e.actors[0].accuracy > 0.);
}

#[test]
fn passive_never_fires() {
    let mut env = VecEnv::new(config(
        json!([{"id":"passive","kind":"bot","params":{"preset":"passive","seconds":5.}}]),
    ))
    .unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    for _ in 0..100 {
        env.step(&forward(), out.outputs());
    }
    let e = env.take_episodes().remove(0);
    assert!(e.actors[1].decisions > 0);
    assert_eq!(e.actors[1].shots, 0);
}

#[test]
fn dummy_motion_and_respawn() {
    for mode in ["static", "strafe", "jump", "random"] {
        let env=VecEnv::new(config(json!([{"kind":"dummy","id":"aim","params":{"motion":mode,"health":25.,"respawn":0.1}}]))).unwrap();
        let mut w = env.arenas()[0].world().clone();
        assert_eq!(w.pawn(1).health, 25.);
        let mut moved = false;
        let mut jumped = false;
        let mut depth = false;
        for _ in 0..240 {
            w.step(&[], &[]);
            let p = w.pawn(1);
            moved |= p.horizontal_speed() > 0.1;
            jumped |= p.position().y > 0.3;
            depth |= p.current_input.move_y != 0.;
        }
        assert_eq!(moved, mode != "static");
        if mode != "random" {
            assert_eq!(jumped, mode == "jump");
        }
        assert_eq!(depth, mode == "random");
        w.apply_damage(1, 100., Some(0));
        assert!(w.pawn(1).dead);
        for _ in 0..9 {
            w.step(&[], &[]);
        }
        assert_eq!(w.pawn(1).health, 25.);
    }
}
