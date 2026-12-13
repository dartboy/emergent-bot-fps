//! Replay Godot reference traces (`fixtures/godot_traces`, format godot_trace v1)
//! through the Rust simulation and measure divergence tick by tick.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde_json::Value;
use sim::{ControllerSpec, EventKind, PawnKind, Vec3, World, WorldConfig};

/// Position error above this marks a scenario's first divergence.
pub const POS_DIVERGENCE_M: f64 = 0.01;

/// Acceptance limits (metres, m/s) for every scenario. They sit just above
/// the measured residuals of the capsule-vs-box solver against Jolt; see
/// docs/parity.md.
fn limits(_name: &str) -> (f64, f64) {
    (0.02, 0.01)
}

#[derive(Default)]
struct Report {
    name: String,
    ticks: usize,
    max_pos: f64,
    max_pos_tick: usize,
    max_vel: f64,
    max_yaw: f64,
    max_crouch: f64,
    max_timer: f64,
    max_normal: f64,
    discrete: usize,
    first_discrete: Option<(usize, String)>,
    events: usize,
    first_div: Option<(usize, String)>,
}

fn v3(v: &Value) -> Vec3 {
    let a = v.as_array().expect("vec3");
    Vec3::new(
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    )
}

fn f(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(0.0)
}

fn b(v: &Value, k: &str) -> bool {
    v[k].as_bool().unwrap_or(false)
}

fn event_names(evs: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for e in evs.as_array().into_iter().flatten() {
        if let Some(o) = e.as_object() {
            for k in o.keys() {
                if k != "teleported" {
                    out.push(k.clone());
                }
            }
        }
    }
    out.sort();
    out
}

fn sim_event_names(w: &World, actor: u32) -> Vec<String> {
    let mut out: Vec<String> = w
        .events()
        .iter()
        .filter(|e| e.actor == actor)
        .filter_map(|e| match e.kind {
            EventKind::Jumped => Some("jumped"),
            EventKind::Landed { .. } => Some("landed"),
            EventKind::SlideStarted => Some("slide_started"),
            EventKind::Died { .. } => Some("died"),
            EventKind::Respawned => Some("respawned"),
            _ => None,
        })
        .map(String::from)
        .collect();
    out.sort();
    out
}

fn run_scenario(path: &Path, verbose: bool) -> Report {
    let text = fs::read_to_string(path).expect("read trace");
    let lines: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect();
    let header = &lines[0];
    let name = header["scenario"].as_str().unwrap_or("?").to_string();

    let mut tuning = sim::Tuning::default();
    // The Godot prototype has no crouch sprint: crouch + sprint moves at
    // crouch_speed there. Model that unless the trace sets it explicitly.
    tuning.crouch_sprint_speed = tuning.crouch_speed;
    if let Some(obj) = header["tuning"].as_object() {
        for (k, v) in obj {
            if let Some(x) = v.as_f64() {
                tuning.set(k, x);
            }
        }
    }
    let mut w = World::new(WorldConfig {
        seed: 1,
        tuning,
        populate: false,
    });
    let extra = &header["extra"];
    let blocker = extra.get("blocker").map(v3);
    if let Some(bp) = blocker {
        w.add_pawn(PawnKind::Dummy, ControllerSpec::External, bp, 0.0);
    }
    let spawn = &header["spawn"];
    let actor = w.add_pawn(
        PawnKind::Dummy,
        ControllerSpec::External,
        v3(&spawn["pos"]),
        f(spawn, "yaw"),
    );
    let kill_at = extra.get("kill_at").and_then(Value::as_u64);
    let n = w.pawns().len();

    let mut r = Report {
        name: name.clone(),
        ..Default::default()
    };
    let (pos_limit, _) = limits(&name);
    for row in lines.iter().skip(1) {
        let tick = row["tick"].as_i64().unwrap();
        if tick < 0 {
            continue;
        }
        let tick = tick as usize;
        let input: Vec<f32> = row["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let mut cmds = vec![0.0f32; n * 10];
        cmds[actor as usize * 10..actor as usize * 10 + 10].copy_from_slice(&input);
        w.step(&cmds, &[]);
        let mut evs = sim_event_names(&w, actor);
        if kill_at == Some(tick as u64) {
            w.set_pawn_position(actor, Vec3::new(-15.0, 0.05, -15.0));
            w.apply_damage(actor, 10000.0, None);
            evs = sim_event_names(&w, actor);
        }

        let g = &row["state"];
        let p = w.pawn(actor);
        let dp = (p.position() - v3(&g["pos"])).length();
        let dv = (p.body.velocity - v3(&g["vel"])).length();
        let dyaw = {
            let d = (p.yaw - f(g, "yaw")).abs();
            d.min(std::f64::consts::TAU - d)
        };
        let dpitch = (p.pitch - f(g, "pitch")).abs();
        let dcrouch = (p.crouch_amount - f(g, "crouch"))
            .abs()
            .max((p.height() - f(g, "height")).abs());
        let dtimer = [
            (p.slide_time, "slide_time"),
            (p.slide_cooldown, "slide_cooldown"),
            (p.coyote, "coyote"),
            (p.jump_buffer, "jump_buffer"),
            (p.air_time, "air_time"),
        ]
        .iter()
        .map(|(v, k)| (v - f(g, k)).abs())
        .fold(0.0, f64::max);

        if p.is_on_floor() && b(g, "floor") {
            let dn = (p.body.floor_normal - v3(&g["floor_normal"])).length();
            r.max_normal = r.max_normal.max(dn);
        }
        let mut mismatches = Vec::new();
        let checks = [
            ("floor", p.is_on_floor(), b(g, "floor")),
            ("wall", p.body.state.wall, b(g, "wall")),
            ("ceiling", p.body.state.ceiling, b(g, "ceiling")),
            ("sprinting", p.is_sprinting, b(g, "sprinting")),
            ("sliding", p.is_sliding, b(g, "sliding")),
            ("dead", p.dead, b(g, "dead")),
        ];
        for (k, a, e) in checks {
            if a != e {
                mismatches.push(format!("{k} {a}!={e}"));
            }
        }
        // Godot reports crouch sprint as plain crouch (it has no such state).
        let ms = match p.movement_state() {
            sim::MoveState::CrouchSprint => "crouch",
            m => m.as_str(),
        };
        let gms = g["move_state"].as_str().unwrap_or("");
        if ms != gms {
            mismatches.push(format!("move_state {ms}!={gms}"));
        }
        if (p.health - f(g, "hp")).abs() > 1e-9 {
            mismatches.push(format!("hp {}!={}", p.health, f(g, "hp")));
        }
        let gevs = event_names(&row["events"]);
        if evs != gevs {
            r.events += 1;
            mismatches.push(format!("events {evs:?}!={gevs:?}"));
        }

        r.ticks += 1;
        if dp > r.max_pos {
            r.max_pos = dp;
            r.max_pos_tick = tick;
        }
        r.max_vel = r.max_vel.max(dv);
        r.max_yaw = r.max_yaw.max(dyaw).max(dpitch);
        r.max_crouch = r.max_crouch.max(dcrouch);
        r.max_timer = r.max_timer.max(dtimer);
        if !mismatches.is_empty() {
            r.discrete += 1;
            if r.first_discrete.is_none() {
                r.first_discrete = Some((tick, mismatches.join(", ")));
            }
        }
        if r.first_div.is_none() && dp > POS_DIVERGENCE_M {
            let gp = v3(&g["pos"]);
            let pp = p.position();
            r.first_div = Some((
                tick,
                format!(
                    "pos ({:.4},{:.4},{:.4}) vs godot ({:.4},{:.4},{:.4}), input {:?}",
                    pp.x, pp.y, pp.z, gp.x, gp.y, gp.z, input
                ),
            ));
        }
        if verbose && (dp > pos_limit * 0.2 || !mismatches.is_empty()) {
            let gp = v3(&g["pos"]);
            let gv = v3(&g["vel"]);
            let pp = p.position();
            let pv = p.body.velocity;
            println!(
                "  t{tick:3} dp {dp:.4} rust p({:.4},{:.4},{:.4}) v({:.3},{:.3},{:.3}) | godot p({:.4},{:.4},{:.4}) v({:.3},{:.3},{:.3}) {}",
                pp.x, pp.y, pp.z, pv.x, pv.y, pv.z, gp.x, gp.y, gp.z, gv.x, gv.y, gv.z,
                mismatches.join(", ")
            );
        }
    }
    r
}

pub fn run(dir: &str, only: Option<&str>, verbose: bool, markdown: Option<&str>) -> bool {
    let mut paths: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {dir}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    paths.sort();
    let mut reports = Vec::new();
    for p in &paths {
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        if only.is_some_and(|o| o != stem) {
            continue;
        }
        if verbose {
            println!("== {stem}");
        }
        reports.push(run_scenario(p, verbose));
    }

    let mut out = String::new();
    writeln!(out, "| Scenario | Ticks | Max pos err (m) | at tick | Max vel err (m/s) | Look err (rad) | Crouch/height err | Timer err (s) | Floor normal err | Ticks with state mismatch | Event mismatches | First divergence > {POS_DIVERGENCE_M} m | Result |").unwrap();
    writeln!(out, "|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let mut all_ok = true;
    for r in &reports {
        let (pl, vl) = limits(&r.name);
        let ok = r.max_pos <= pl
            && r.max_vel <= vl
            && r.discrete == 0
            && r.events == 0
            && r.max_timer < 1e-6
            && r.max_crouch < 1e-6
            && r.max_yaw < 1e-6;
        all_ok &= ok;
        writeln!(
            out,
            "| {} | {} | {:.4} | {} | {:.3} | {:.1e} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {} |",
            r.name,
            r.ticks,
            r.max_pos,
            r.max_pos_tick,
            r.max_vel,
            r.max_yaw,
            r.max_crouch,
            r.max_timer,
            r.max_normal,
            r.discrete,
            r.events,
            r.first_div
                .as_ref()
                .map_or("-".into(), |(t, _)| format!("t{t}")),
            if ok { "pass" } else { "FAIL" }
        )
        .unwrap();
    }
    println!("{out}");
    for r in &reports {
        if let Some((t, d)) = &r.first_discrete {
            println!("{}: first state mismatch t{t}: {d}", r.name);
        }
    }
    for r in &reports {
        if let Some((t, d)) = &r.first_div {
            println!("{}: first divergence t{t}: {d}", r.name);
        }
    }
    if let Some(md) = markdown {
        fs::write(md, &out).expect("write markdown");
    }
    all_ok
}
