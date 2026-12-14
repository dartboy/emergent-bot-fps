//! VecEnv: determinism across thread counts, reward bookkeeping, auto-reset,
//! and episode recordings that replay with no policy.

use arena_env::{EnvConfig, OutputBuffers, VecEnv};
use serde_json::Value;
use sim::bot::policy::scripted_logits;
use sim::bot::{LOGITS_SIZE, STATE_SIZE, VISION_SIZE};
use sim::{MapSpec, Tuning, World, WorldConfig, INPUT_FLOATS};

fn config(extra: &str) -> EnvConfig {
    let base = r#"{"worlds": 3, "seed": 11, "match_seconds": 20, "map": {"seed": 3}}"#;
    let mut v: Value = serde_json::from_str(base).unwrap();
    let e: Value = serde_json::from_str(extra).unwrap();
    for (k, x) in e.as_object().unwrap() {
        v[k] = x.clone();
    }
    EnvConfig::from_json(&v.to_string()).unwrap()
}

/// Answer every valid slot like the scripted policy would (an external
/// stand-in for a model).
fn scripted_answers(env: &VecEnv, out: &OutputBuffers, logits: &mut [f32]) {
    logits.fill(0.0);
    for s in 0..env.slots() {
        if out.valid[s] == 1 {
            let state: [f32; STATE_SIZE] = out.state[s * STATE_SIZE..(s + 1) * STATE_SIZE].try_into().unwrap();
            let mut l = [0f32; LOGITS_SIZE];
            scripted_logits(&out.vision[s * VISION_SIZE..(s + 1) * VISION_SIZE], &state, &mut l);
            logits[s * LOGITS_SIZE..(s + 1) * LOGITS_SIZE].copy_from_slice(&l);
        }
    }
}

/// Run `steps` decision periods; return a digest of every output and the
/// episodes.
fn run(cfg: EnvConfig, steps: usize) -> (u64, Vec<String>) {
    let mut env = VecEnv::new(cfg).unwrap();
    let mut out = OutputBuffers::new(env.slots());
    let mut logits = vec![0f32; env.slots() * LOGITS_SIZE];
    env.reset(out.outputs());
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |x: &[u8]| {
        for b in x {
            h = (h ^ *b as u64).wrapping_mul(0x100000001b3);
        }
    };
    for _ in 0..steps {
        scripted_answers(&env, &out, &mut logits);
        env.step(&logits, out.outputs());
        for v in [&out.vision, &out.state, &out.reward, &out.act_move, &out.diag] {
            feed(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
        }
        feed(&out.valid);
        feed(&out.first);
        feed(&out.done);
        feed(&out.acted);
        feed(&out.act_buttons);
        feed(&out.act_look.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
    }
    let eps = env.take_episodes().iter().map(|e| serde_json::to_string(e).unwrap()).collect();
    (h, eps)
}

#[test]
fn contract_patches_and_active_ids() {
    use sim::bot::{PolicySource, ScriptedPreset};
    for preset in ScriptedPreset::ALL {
        let source = PolicySource::Scripted(preset);
        assert_eq!(PolicySource::from_name(source.name()), Some(source));
    }
    let mut env = VecEnv::new(config(r#"{"worlds":1,"match_seconds":0.05}"#)).unwrap();
    let mut out = OutputBuffers::new(env.slots());
    env.reset(out.outputs());
    env.set_reward_weights(serde_json::json!({"explore":0.002})).unwrap();
    assert_eq!(env.config().reward.kill, 1.0);
    assert_eq!(env.config().reward.explore, 0.002);
    let p = PolicySource::Scripted(ScriptedPreset::Tagger);
    env.set_policy_with_assignment(0, 1, p, 0.25, Some(17));
    env.step(&[0.0; 2 * LOGITS_SIZE], out.outputs());
    let finished = env.take_episodes().pop().unwrap();
    assert_eq!((finished.episode_id, finished.assignment_id), (0, 0));
    let active = &env.arenas()[0];
    assert_eq!((active.episode(), active.assignment_id), (1, 17));
    assert_eq!(active.bots()[1].config.temperature, 0.25);
    assert_eq!(active.bots()[1].config.policy, p);
}

#[test]
fn identical_whatever_the_thread_count() {
    // 20 s matches: 400 steps per episode; run past one rollover.
    let a = run(config(r#"{"threads": 1, "map": {}}"#), 460);
    let b = run(config(r#"{"threads": 4, "map": {}}"#), 460);
    assert_eq!(a.1.len(), 3, "each world finished one match");
    assert_eq!(a, b);
}

#[test]
fn rewards_are_delivered_once_and_match_the_stats() {
    let cfg = config(r#"{"reward": {"kill": 1, "death": -1, "damage_dealt": 0.01, "shot": -0.001, "alive": 0.002}}"#);
    let mut env = VecEnv::new(cfg).unwrap();
    let mut out = OutputBuffers::new(env.slots());
    let mut logits = vec![0f32; env.slots() * LOGITS_SIZE];
    env.reset(out.outputs());
    assert!((0..env.worlds()).all(|w| out.valid[w * 2] == 1 && out.first[w * 2] == 1));
    assert!((0..env.worlds()).all(|w| out.valid[w * 2 + 1] == 0), "in-sim opponents are never valid");
    let mut delivered = vec![0f64; env.slots()];
    let (mut dead_gaps, mut lives) = (0, 0);
    let mut was_valid = vec![true; env.slots()];
    for _ in 0..400 {
        scripted_answers(&env, &out, &mut logits);
        env.step(&logits, out.outputs());
        for s in 0..env.slots() {
            delivered[s] += out.reward[s] as f64;
            if s % 2 == 0 {
                if out.valid[s] == 0 && out.done[s] == 0 {
                    assert_eq!(out.reward[s], 0.0, "rewards wait for the next observation");
                }
                if out.valid[s] == 1 && !was_valid[s] {
                    dead_gaps += 1;
                    assert_eq!(out.first[s], 1, "a life starts with first");
                }
                lives += out.first[s] as usize;
                was_valid[s] = out.valid[s] == 1;
            }
        }
        assert!(out.done.iter().all(|&d| d == out.done[0]), "same match length everywhere");
    }
    assert!(out.done.iter().all(|&d| d == 1), "400 steps = one 20 s match");
    let eps = env.take_episodes();
    assert_eq!(eps.len(), 3);
    let kills: u32 = eps.iter().map(|e| e.actors[0].kills + e.actors[1].kills).sum();
    assert!(kills > 0, "scripted bots fight on map 3: {eps:?}");
    for e in &eps {
        let s = e.world * 2;
        let st = &e.actors[0];
        assert!(
            (delivered[s] - st.reward).abs() < 1e-3,
            "world {}: delivered {} vs stats {}",
            e.world,
            delivered[s],
            st.reward
        );
        assert_eq!(e.ticks, 1200);
        assert!(st.decisions > 150, "decisions {} (dead time has none)", st.decisions);
    }
    assert!(dead_gaps > 0 && lives > 3, "deaths and respawns happened ({dead_gaps} gaps, {lives} lives)");
}

#[test]
fn recorded_episodes_replay_without_a_policy() {
    let mut env = VecEnv::new(config(r#"{"worlds": 2, "match_seconds": 10, "jitter": {"fraction": 0.1}}"#)).unwrap();
    env.record_next(1, serde_json::json!({"run": "test", "iteration": 0}));
    let mut out = OutputBuffers::new(env.slots());
    let mut logits = vec![0f32; env.slots() * LOGITS_SIZE];
    env.reset(out.outputs());
    // World 1's current episode is already running: the recording starts with
    // its next one.
    for _ in 0..400 {
        scripted_answers(&env, &out, &mut logits);
        env.step(&logits, out.outputs());
    }
    let recs = env.take_recordings();
    assert_eq!(recs.len(), 1);
    let (world, episode, text) = &recs[0];
    assert_eq!((*world, *episode), (1, 1));
    let v: Value = serde_json::from_str(text).unwrap();
    assert_eq!(v["format"], "fps-recording-v1");
    assert_eq!(v["training"]["run"], "test");
    assert_eq!(v["agents"][0]["policy"], "external");
    assert_eq!(v["bots"].as_array().unwrap().len(), 1, "only the in-sim bot is re-runnable");
    // Replay the commands in a fresh world built from the file alone.
    let mut tuning = Tuning::default();
    for (k, x) in v["tuning"].as_object().unwrap() {
        tuning.set(k, x.as_f64().unwrap());
    }
    assert_ne!(tuning, Tuning::default(), "jitter changed the tuning");
    let m = &v["map"];
    let map = MapSpec::from_parts(m["kind"].as_str().unwrap(), m["map_seed"].as_str(), m["side"].as_str()).unwrap();
    let mut w = World::new(WorldConfig {
        seed: v["seed"].as_u64().unwrap(),
        tuning,
        map,
        opponent: sim::ControllerSpec::External,
        ..Default::default()
    });
    let cmds = v["commands"].as_array().unwrap();
    assert_eq!(cmds.len(), 600);
    for (i, c) in cmds.iter().enumerate() {
        let c: Vec<f32> = c.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        assert_eq!(c.len(), 2 * INPUT_FLOATS);
        w.step(&c, &[]);
        assert_eq!(format!("{:016x}", w.state_hash()), v["hashes"][i].as_str().unwrap(), "tick {}", i + 1);
    }
}

#[test]
fn bad_configs_are_refused() {
    for bad in [
        r#"{"worlds": 0}"#,
        r#"{"actors": [{"policy": "external"}]}"#,
        r#"{"actors": [{"policy": "external"}, {"policy": "smart"}]}"#,
        r#"{"tuning": {"no_such_param": 1}}"#,
        r#"{"map": {"side": "C"}}"#,
        r#"{"reward": {"kills": 1}}"#,
    ] {
        assert!(EnvConfig::from_json(bad).is_err(), "{bad}");
    }
    assert_eq!(EnvConfig::from_json("{}").unwrap().match_ticks(), 7200);
}
