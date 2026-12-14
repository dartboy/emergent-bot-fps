//! Native runner for the simulation.
//!
//!   replay bench [--ticks N]
//!       Time the full arena (player + five dummies) in this build.
//!   replay tuning
//!       Print tuning defaults, ranges and steps as JSON.
//!   replay verify FILE...
//!       Rerun browser recordings (fps-recording-v1) and check every tick's hash.
//!   replay rehash FILE --out FILE
//!       Re-run an older recording's commands in this sim and write it with
//!       this version's hashes (inputs unchanged; not for bot recordings).
//!   replay extract FILE... --out DIR [--workers N] [--label-shift T] [--idle-seconds S]
//!       Verify human recordings and stream observation and action arrays.
//!   replay gen-fixture [--out FILE] [--ticks N] [--seed S] [--map-seed M [--side A|B]]
//!       Write a native recording for the native/WASM parity check (arena,
//!       or the generated map M), with sensor digests from actor 0 every
//!       third tick.
//!   replay gen-fixture --bots [--out FILE] [--ticks N] [--seed S] [--map-seed M] [--side A|B]
//!                     [--a POLICY@T] [--b POLICY@T]
//!       A bot-vs-bot match on a generated map (policies scripted|random,
//!       temperature T; default scripted@0 vs random@1), every actor's
//!       command recorded.
//!   replay gen-fixture --scenario KIND [--out FILE]
//!   replay gen-fixture --traversal [--out FILE] [--seed S]
//!       The scripted route through the arena's traversal corner.
//!   replay mapgen --seed S
//!       Print a generated map's parameters, attempts and an ASCII top view.
//!   replay mapgen --count N [--start S]
//!       Sweep N map seeds: rejection rate, fallbacks, worst generation time.

mod extract;
mod mapgen;
mod recording;

use std::time::Instant;

use sim::{World, WorldConfig};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let rest = if args.is_empty() {
        &args[..]
    } else {
        &args[1..]
    };
    let opt = |name: &str| {
        rest.iter()
            .position(|a| a == name)
            .and_then(|i| rest.get(i + 1))
            .cloned()
    };
    match cmd {
        "extract" => {
            if let Err(e) = extract::run(rest) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        "bench" => bench(
            opt("--ticks")
                .and_then(|s| s.parse().ok())
                .unwrap_or(60 * 60 * 5),
        ),
        "tuning" => tuning(),
        "verify" => {
            let mut ok = true;
            for f in rest.iter().filter(|a| !a.starts_with("--")) {
                match recording::verify(f) {
                    Ok(n) => println!("ok   {f}: {n} ticks, identical hashes"),
                    Err(e) => {
                        ok = false;
                        println!("FAIL {e}");
                    }
                }
            }
            std::process::exit(if ok { 0 } else { 1 });
        }
        "rehash" => {
            let file = rest
                .iter()
                .find(|a| !a.starts_with("--"))
                .expect("rehash FILE --out FILE");
            let out = opt("--out").expect("--out FILE");
            match recording::rehash(file, &out) {
                Ok(n) => println!("wrote {out}: {n} ticks rehashed for {}", sim::SIM_VERSION),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
        "gen-fixture" if opt("--scenario").is_some() => {
            let kind = opt("--scenario").unwrap();
            let mut v = scenario_fixture(&kind);
            recording::add_vision(&mut v);
            let out =
                opt("--out").unwrap_or_else(|| format!("fixtures/parity/scenario_{kind}_v1.json"));
            std::fs::write(&out, v.to_string()).expect("write fixture");
            println!("wrote {out}");
        }
        "gen-fixture" if args.iter().any(|a| a == "--bots") => {
            let out = opt("--out").unwrap_or_else(|| "fixtures/parity/bots_v1.json".into());
            let ticks = opt("--ticks").and_then(|s| s.parse().ok()).unwrap_or(3600);
            let seed = opt("--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            let map = sim::MapSpec::from_parts(
                "generated",
                Some(&opt("--map-seed").unwrap_or_else(|| "1".into())),
                opt("--side").as_deref(),
            )
            .expect("--map-seed: decimal or 0x hex, --side A|B");
            let policy = |name: &str, default: &str| {
                let s = opt(name).unwrap_or_else(|| default.into());
                let (p, t) = s.split_once('@').unwrap_or((&s, "0"));
                (
                    sim::bot::PolicySource::from_name(p).expect("policy: scripted|random"),
                    t.parse::<f64>().expect("temperature"),
                )
            };
            let policies = [policy("--a", "scripted@0"), policy("--b", "random@1")];
            let (mut v, summary) = recording::generate_bots(ticks, seed, map, policies);
            let spotted = recording::add_vision(&mut v);
            let summary = format!("{summary}; {spotted} observations with a presence spot");
            std::fs::write(&out, serde_json::to_string(&v).unwrap()).expect("write fixture");
            println!("wrote {out}: {summary}");
        }
        "gen-fixture" if args.iter().any(|a| a == "--traversal") => {
            let out = opt("--out").unwrap_or_else(|| "fixtures/parity/traversal_v1.json".into());
            let seed = opt("--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            let (mut v, summary) = recording::generate_traversal(seed);
            let spotted = recording::add_vision(&mut v);
            let summary = format!("{summary}; {spotted} observations with a presence spot");
            std::fs::write(&out, serde_json::to_string(&v).unwrap()).expect("write fixture");
            println!("wrote {out}: {summary}");
        }
        "gen-fixture" => {
            let out = opt("--out").unwrap_or_else(|| "fixtures/parity/wasm_parity_v1.json".into());
            let ticks = opt("--ticks").and_then(|s| s.parse().ok()).unwrap_or(3600);
            let seed = opt("--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            let map = match opt("--map-seed") {
                Some(m) => {
                    sim::MapSpec::from_parts("generated", Some(&m), opt("--side").as_deref())
                        .expect("--map-seed: decimal or 0x hex, --side A|B")
                }
                None => sim::MapSpec::Arena,
            };
            let (mut v, summary) = recording::generate(ticks, seed, map);
            let spotted = recording::add_vision(&mut v);
            let summary = format!("{summary}; {spotted} observations with a presence spot");
            if let Some(dir) = std::path::Path::new(&out).parent() {
                std::fs::create_dir_all(dir).expect("create fixture dir");
            }
            std::fs::write(&out, serde_json::to_string(&v).unwrap()).expect("write fixture");
            println!("wrote {out}: {summary}");
        }
        "mapgen" => {
            let seed =
                |n: &str| opt(n).map(|s| mapgen::parse_seed(&s).expect("seed: decimal or 0x hex"));
            if let Some(count) = opt("--count").and_then(|s| s.parse().ok()) {
                mapgen::sweep(seed("--start").unwrap_or(0), count);
            } else {
                mapgen::show(seed("--seed").unwrap_or(1));
            }
        }
        _ => {
            eprintln!("usage: replay [bench|tuning|verify|rehash|extract|gen-fixture|mapgen] ...");
            std::process::exit(2);
        }
    }
}

/// Exercise the same recorder and auto-reset as the Python trainer.
fn scenario_fixture(kind: &str) -> serde_json::Value {
    use arena_env::{EnvConfig, OutputBuffers, VecEnv};
    use serde_json::json;
    let mut params = json!({"seconds":3.});
    match kind {
        "move_goal" => {
            params = json!({"seconds":3.,"cover_density":0.25,"placement":"visible","distance":[3.,5.],"bearing":[-5.,5.],"goals":2})
        }
        "navigate_goal" => params = json!({"seconds":3.,"placement":"hidden","min_path":8.}),
        "dummy" => params = json!({"seconds":3.,"motion":"random","bearing":[-20.,20.]}),
        "bot" => params = json!({"seconds":3.,"preset":"weak"}),
        _ => {}
    }
    let cfg = EnvConfig::from_json(
        &json!({"worlds":1,"seed":7,"match_seconds":3.,
        "actors":[{"policy":"external","temperature":0.},{"policy":"scripted","temperature":0.}],
        "scenarios":[{"id":kind,"kind":kind,"params":params}]})
        .to_string(),
    )
    .unwrap();
    let mut env = VecEnv::new(cfg).unwrap();
    let mut out = OutputBuffers::new(2);
    env.reset(out.outputs());
    env.record_next(0, json!({}));
    let mut logits = [0.; 2 * sim::bot::LOGITS_SIZE];
    logits[1] = 1.;
    logits[14] = 10.;
    logits[35] = 10.;
    logits[46..52].fill(-10.);
    loop {
        env.step(&logits, out.outputs());
        if let Some((_, _, s)) = env.take_recordings().pop() {
            return serde_json::from_str(&s).unwrap();
        }
    }
}

fn bench(ticks: u64) {
    let mut w = World::new(WorldConfig::default());
    let n = w.pawns().len();
    let mut cmds = vec![0.0f32; n * 10];
    let start = Instant::now();
    let mut worst = 0.0f64;
    for i in 0..ticks {
        // Player runs a looping pattern: sprint forward, turn, jump, fire.
        let phase = (i / 90) % 4;
        cmds[0] = if phase == 2 { 1.0 } else { 0.0 };
        cmds[1] = 1.0;
        cmds[2] = if phase == 1 { 0.3 } else { 0.0 };
        cmds[4] = if phase == 3 { 1.0 } else { 0.0 };
        cmds[6] = if i % 45 == 0 { 1.0 } else { 0.0 };
        cmds[8] = if phase == 0 { 1.0 } else { 0.0 };
        let t0 = Instant::now();
        w.step(&cmds, &[]);
        worst = worst.max(t0.elapsed().as_secs_f64());
    }
    let el = start.elapsed().as_secs_f64();
    println!(
        "{} ticks, {} pawns: {:.3} s total, {:.2} us/tick mean, {:.2} us worst, {:.0}x real time",
        ticks,
        n,
        el,
        el / ticks as f64 * 1e6,
        worst * 1e6,
        (ticks as f64 / 60.0) / el
    );
    println!("final hash {:016x}", w.state_hash());

    // Vision sensor: one 96x96 observation every third tick (20 Hz).
    let mut sensor = sim::vision::VisionSensor::new();
    let obs = (ticks / 3).clamp(1, 600);
    let mut worst = 0.0f64;
    let start = Instant::now();
    for _ in 0..obs {
        let t0 = Instant::now();
        sensor.observe(&w, 0);
        worst = worst.max(t0.elapsed().as_secs_f64());
        w.step(&cmds, &[]);
    }
    let el = start.elapsed().as_secs_f64();
    println!(
        "vision: {} observations, {:.2} ms mean, {:.2} ms worst",
        obs,
        el / obs as f64 * 1e3,
        worst * 1e3
    );
}

fn tuning() {
    let mut s = String::from("[\n");
    for (i, p) in sim::PARAMS.iter().enumerate() {
        s.push_str(&format!(
            "  {{\"name\":\"{}\",\"default\":{:?},\"min\":{:?},\"max\":{:?},\"step\":{:?},\"category\":\"{}\"}}{}\n",
            p.name,
            p.default,
            p.min,
            p.max,
            p.step,
            p.category,
            if i + 1 < sim::PARAMS.len() { "," } else { "" }
        ));
    }
    s.push(']');
    println!("{s}");
}
