//! cargo run --release -p arena-env --example scenarios
use arena_env::{EnvConfig, OutputBuffers, VecEnv};
use serde_json::json;
use sim::bot::LOGITS_SIZE;
use std::time::Instant;
fn main() {
    for kind in [
        "move_goal",
        "navigate_goal",
        "explore",
        "dummy",
        "bot",
        "match",
    ] {
        let params = match kind {
            "move_goal" => json!({"placement":"visible","distance":[5.,15.]}),
            "navigate_goal" => json!({"placement":"hidden"}),
            "dummy" => json!({"motion":"strafe"}),
            _ => json!({}),
        };
        let cfg = EnvConfig::from_json(
            &json!({"worlds":96,"scenarios":[{"kind":kind,"id":kind,"params":params}]}).to_string(),
        )
        .unwrap();
        let mut env = VecEnv::new(cfg).unwrap();
        let mut out = OutputBuffers::new(env.slots());
        let logits = vec![0.; env.slots() * LOGITS_SIZE];
        env.reset(out.outputs());
        for _ in 0..5 {
            env.step(&logits, out.outputs());
        }
        let start = Instant::now();
        let mut decisions = 0;
        for _ in 0..100 {
            env.step(&logits, out.outputs());
            decisions += out.acted.iter().step_by(2).filter(|&&a| a == 1).count();
        }
        println!(
            "{kind}: {:.0} learner decisions/s ({} threads)",
            decisions as f64 / start.elapsed().as_secs_f64(),
            env.threads()
        );
    }
}
