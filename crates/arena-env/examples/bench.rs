//! Throughput of the environment with random external logits.
//!
//!     cargo run --release -p arena-env --example bench -- [worlds] [threads] [steps] [match_seconds]
//!
//! Prints steps/s, observations/s (every bot renders, in-sim opponents too)
//! and learner decisions/s.

use arena_env::{EnvConfig, OutputBuffers, VecEnv};
use sim::bot::LOGITS_SIZE;
use std::time::Instant;

fn main() {
    let a: Vec<u64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let worlds = *a.first().unwrap_or(&48);
    let threads = *a.get(1).unwrap_or(&0);
    let steps = *a.get(2).unwrap_or(&300);
    let match_seconds = *a.get(3).unwrap_or(&120);
    let cfg = EnvConfig::from_json(&format!(
        r#"{{"worlds": {worlds}, "threads": {threads}, "match_seconds": {match_seconds}}}"#
    ))
    .unwrap();
    let t0 = Instant::now();
    let mut env = VecEnv::new(cfg).unwrap();
    let build = t0.elapsed().as_secs_f64();
    let mut out = OutputBuffers::new(env.slots());
    env.reset(out.outputs());
    let mut logits = vec![0f32; env.slots() * LOGITS_SIZE];
    let mut x: u32 = 1;
    let (mut decisions, mut obs) = (0u64, 0u64);
    let t0 = Instant::now();
    for _ in 0..steps {
        for l in logits.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *l = (x as f32 / u32::MAX as f32) * 6.0 - 3.0;
        }
        decisions += out.valid.iter().map(|&v| v as u64).sum::<u64>();
        env.step(&logits, out.outputs());
        obs += env
            .arenas()
            .iter()
            .map(|a| a.world().pawns().iter().filter(|p| !p.dead).count() as u64)
            .sum::<u64>();
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{worlds} worlds, {} threads: build {build:.2} s; {steps} steps in {dt:.2} s = {:.1} steps/s, ~{:.0} observations/s, {:.0} learner decisions/s ({:.0} bot-seconds/s)",
        env.threads(),
        steps as f64 / dt,
        obs as f64 / dt,
        decisions as f64 / dt,
        decisions as f64 * 3.0 / 60.0 / dt,
    );
}
