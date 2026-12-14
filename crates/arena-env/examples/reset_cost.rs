//! Cost of an episode reset on generated maps (fix-up step 5).
//!
//!     cargo run --release -p arena-env --example reset_cost -- [profile] [resets]
//!
//! One world, one thread. Episodes last one decision, so every step resets.
//! Compares that with a step inside a long match, and times one map
//! generation, to estimate generator calls per reset (the size-band search
//! regenerates up to 32 seeds, then the world builds the map once more).

use arena_env::{EnvConfig, OutputBuffers, VecEnv};
use sim::bot::LOGITS_SIZE;
use std::time::Instant;

fn per_step(profile: &str, match_seconds: f64, steps: usize) -> f64 {
    let cfg = EnvConfig::from_json(&format!(
        r#"{{"worlds": 1, "threads": 1, "match_seconds": {match_seconds}, "map": {{"profile": "{profile}"}}}}"#
    ))
    .unwrap();
    let mut env = VecEnv::new(cfg).unwrap();
    let mut out = OutputBuffers::new(env.slots());
    env.reset(out.outputs());
    let logits = vec![0f32; env.slots() * LOGITS_SIZE];
    let t = Instant::now();
    for _ in 0..steps {
        env.step(&logits, out.outputs());
        env.take_episodes();
    }
    t.elapsed().as_secs_f64() / steps as f64
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let profile = a.first().map_or("training", String::as_str);
    let resets: usize = a.get(1).map_or(200, |s| s.parse().unwrap());
    let p = sim::MapProfile::from_name(profile).expect("profile");
    let t = Instant::now();
    for seed in 0..resets as u64 {
        std::hint::black_box(sim::mapgen::generate_profile(seed * 7919 + 1, p));
    }
    let gen = t.elapsed().as_secs_f64() / resets as f64;
    let reset_step = per_step(profile, 0.05, resets);
    let match_step = per_step(profile, 600.0, resets * 4);
    let reset = reset_step - match_step;
    println!(
        "{profile}: generate {:.2} ms, step in a match {:.2} ms, step with reset {:.2} ms, reset {:.2} ms (~{:.1} generations)",
        gen * 1e3,
        match_step * 1e3,
        reset_step * 1e3,
        reset * 1e3,
        reset / gen
    );
    // A 60 s match is 1,200 decision steps per world.
    println!(
        "  share of a 60 s match's step time: {:.2}%",
        100.0 * reset / (reset + 1200.0 * match_step)
    );
}
