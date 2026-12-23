//! Browser recordings (`fps-recording-v1`): the player's command and assist
//! floats per tick plus the state hash after each tick, starting from a fresh
//! populated world with the recorded seed, tuning and map (`map`, absent in
//! older recordings = the arena).
//!
//! Used two ways: the browser's F5 recordings are rerun natively, and
//! `gen-fixture` writes a native recording that `client/tests/parity.mjs`
//! reruns through the WASM build. Same hashes on every tick = parity.

use serde_json::{json, Value};
use sim::{ControllerSpec, EventKind, MapSpec, Tuning, World, WorldConfig, INPUT_FLOATS};

pub struct RecordedBot {
    pub actor: u32,
    pub config: sim::bot::BotConfig,
    pub knobs: Vec<(String, f64)>,
}

pub struct Recording {
    pub setup: sim::scenario::Setup,
    pub meta: Option<Value>,
    pub seed: u64,
    pub map: MapSpec,
    /// Controller of the opponent slot; `external` in bot recordings.
    pub opponent: ControllerSpec,
    pub level_id: Option<String>,
    pub tuning: Vec<(String, f64)>,
    /// Per tick: ten floats for actor 0 (browser recordings) or ten per
    /// actor (bot recordings, where every actor's command is recorded).
    pub commands: Vec<Vec<f32>>,
    /// Bots that produced their actors' commands; `verify` re-runs them.
    pub bots: Vec<RecordedBot>,
    pub assist: Vec<[f32; 2]>,
    pub hashes: Vec<String>,
}

pub(crate) fn world_for(
    seed: u64,
    tuning: &[(String, f64)],
    map: MapSpec,
    opponent: ControllerSpec,
) -> World {
    let mut t = Tuning::default();
    for (k, v) in tuning {
        t.set(k, *v);
    }
    World::new(WorldConfig {
        seed,
        tuning: t,
        map,
        opponent,
        ..Default::default()
    })
}

/// The recording's `map` object; absent means the arena.
fn parse_map(v: &Value) -> Result<MapSpec, String> {
    if v.is_null() {
        return Ok(MapSpec::Arena);
    }
    let kind = v["kind"].as_str().ok_or("map without kind")?;
    // Accept the seed as a string (as written) or a JSON integer.
    let seed = match &v["map_seed"] {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    };
    MapSpec::from_options(
        kind,
        seed.as_deref(),
        v["side"].as_str(),
        v["profile"].as_str(),
        v["pair_mode"].as_str(),
    )
}

/// The recording's `map` as written: the seed is a string.
pub fn map_json(map: MapSpec) -> Value {
    serde_json::from_str(&map.to_json()).unwrap()
}

pub(crate) fn step(w: &mut World, cmd: &[f32], assist: &[f32; 2]) -> String {
    let n = w.pawns().len();
    let mut c = vec![0.0f32; n * INPUT_FLOATS];
    let mut a = vec![0.0f32; n * 2];
    c[..cmd.len()].copy_from_slice(cmd);
    a[..2].copy_from_slice(assist);
    w.step(&c, &a);
    format!("{:016x}", w.state_hash())
}

/// Re-run an old recording's commands in this sim and write it with this
/// version's hashes (`replay rehash`). The inputs are kept as recorded
/// (frame timing, look preview, assist); only the hashes and version change.
/// Recordings driven by bots (`bots`) can't be rehashed: their commands
/// depend on the bots, so regenerate those with `gen-fixture --bots`.
pub fn rehash(path: &str, out: &str) -> Result<usize, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    if v["bots"].as_array().is_some_and(|b| !b.is_empty()) {
        return Err(format!(
            "{path}: bot recordings must be regenerated, not rehashed"
        ));
    }
    let old = v["sim_version"].clone();
    v["sim_version"] = Value::from(sim::SIM_VERSION);
    let r = parse(&v, path)?;
    let mut w = world_for(r.seed, &r.tuning, r.map, r.opponent);
    w.configure_scenario(&r.setup)?;
    let mut hashes = Vec::with_capacity(r.commands.len());
    for (cmd, assist) in r.commands.iter().zip(&r.assist) {
        hashes.push(Value::from(step(&mut w, cmd, assist)));
    }
    v["hashes"] = Value::Array(hashes);
    v["rehashed_from"] = old;
    let n = r.commands.len();
    std::fs::write(out, serde_json::to_string(&v).unwrap()).map_err(|e| format!("{out}: {e}"))?;
    Ok(n)
}

pub fn load(path: &str) -> Result<Recording, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    parse(&v, path)
}

pub(crate) fn parse(v: &Value, path: &str) -> Result<Recording, String> {
    if v["format"] != "fps-recording-v1" {
        return Err(format!("{path}: not an fps-recording-v1 file"));
    }
    if v["sim_version"] != sim::SIM_VERSION {
        return Err(format!(
            "{path}: recorded with {} but this is {}",
            v["sim_version"],
            sim::SIM_VERSION
        ));
    }
    let floats = |x: &Value| -> Vec<f32> {
        x.as_array()
            .map(|a| a.iter().map(|f| f.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_default()
    };
    let commands = v["commands"]
        .as_array()
        .ok_or("missing commands")?
        .iter()
        .map(|c| {
            let mut f = floats(c);
            let rows = f.len().div_ceil(INPUT_FLOATS).max(1);
            f.resize(rows * INPUT_FLOATS, 0.0);
            f
        })
        .collect::<Vec<_>>();
    let assist = v["assist"]
        .as_array()
        .ok_or("missing assist")?
        .iter()
        .map(|c| {
            let f = floats(c);
            [
                f.first().copied().unwrap_or(0.0),
                f.get(1).copied().unwrap_or(0.0),
            ]
        })
        .collect();
    let tuning = v["tuning"]
        .as_object()
        .ok_or("missing tuning")?
        .iter()
        .map(|(k, x)| (k.clone(), x.as_f64().unwrap_or(f64::NAN)))
        .collect();
    let opponent = match v["opponent"].as_str() {
        None => sim::world::opponent_controller(),
        Some(s) => ControllerSpec::from_name(s).ok_or(format!("{path}: unknown opponent {s}"))?,
    };
    let mut bots = Vec::new();
    for b in v["bots"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let actor = b["actor"]
            .as_u64()
            .and_then(|a| u32::try_from(a).ok())
            .ok_or(format!("{path}: invalid bot actor"))?;
        let policy = b["policy"]
            .as_str()
            .and_then(sim::bot::PolicySource::from_name)
            .ok_or(format!("{path}: bot {actor} has no known policy"))?;
        let knobs = b["knobs"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(key, value)| Ok((key.clone(), value.as_f64().ok_or("invalid knob")?)))
            .collect::<Result<Vec<_>, String>>()?;
        bots.push(RecordedBot {
            actor,
            knobs,
            config: sim::bot::BotConfig {
                policy,
                temperature: b["temperature"].as_f64().unwrap_or(0.0),
                reaction_delay: b["reaction_ticks"].as_u64().unwrap_or(0),
                inertia: b["inertia"].as_bool().unwrap_or(false),
                perception_delay: b["perception_delay"].as_bool().unwrap_or(false),
                delay_captures: match b.get("delay_captures") {
                    None => sim::bot::DELAY_CAPTURES,
                    Some(v) => serde_json::from_value(v.clone())
                        .ok()
                        .filter(|&[min, max]: &[u8; 2]| min <= max && max <= 4)
                        .ok_or("bad delay_captures")?,
                },
            },
        });
    }
    Ok(Recording {
        setup: v
            .get("scenario_setup")
            .map(|x| serde_json::from_value(x.clone()))
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default(),
        meta: v.get("meta").cloned(),
        bots,
        opponent,
        seed: v["seed"].as_u64().ok_or("missing seed")?,
        map: parse_map(&v["map"]).map_err(|e| format!("{path}: {e}"))?,
        level_id: v["level_id"].as_str().map(str::to_string),
        tuning,
        commands,
        assist,
        hashes: v["hashes"]
            .as_array()
            .ok_or("missing hashes")?
            .iter()
            .map(|h| h.as_str().unwrap_or("").to_string())
            .collect(),
    })
}

/// FNV-1a, 32-bit: small enough to recompute quickly in JS.
pub fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    h
}

/// Add sensor digests for the native/WASM parity check: replay the recording
/// and, after every tick whose completed-tick count is a multiple of 3,
/// observe from actor 0 with one sensor (so flow is exercised) and store the
/// FNV-1a 32 of all planes. Returns how many observations had a presence spot.
pub fn add_vision(v: &mut Value) -> usize {
    use sim::vision::{VisionSensor, OBSERVATION_FORMAT, PLANE_BYTES};
    let r = parse(v, "generated").expect("own fixture parses");
    let mut w = world_for(r.seed, &r.tuning, r.map, r.opponent);
    w.configure_scenario(&r.setup).expect("fixture setup");
    let mut sensor = VisionSensor::new();
    let mut digests = Vec::new();
    let mut spotted = 0;
    for (c, a) in r.commands.iter().zip(&r.assist) {
        step(&mut w, c, a);
        if w.tick().is_multiple_of(3) {
            sensor.observe(&w, 0);
            let planes = sensor.planes();
            spotted += planes[2 * PLANE_BYTES..].iter().any(|&b| b > 0) as usize;
            digests.push(format!("{:08x}", fnv1a32(planes)));
        }
    }
    v["vision"] = json!({
        "observation_format": OBSERVATION_FORMAT,
        "actor": 0,
        "every": 3,
        "digests": digests,
    });
    spotted
}

/// Rerun a recording; Ok(ticks) when every tick's hash matches.
pub fn verify(path: &str) -> Result<usize, String> {
    let r = load(path)?;
    verify_ticks(&r, path, |_| {})?;
    Ok(r.commands.len())
}

pub(crate) fn verify_ticks(
    r: &Recording,
    path: &str,
    mut after: impl FnMut(&World),
) -> Result<(), String> {
    let mut w = world_for(r.seed, &r.tuning, r.map, r.opponent);
    w.configure_scenario(&r.setup)?;
    if r.assist.len() != r.commands.len()
        || r.hashes.len() != r.commands.len()
        || r.commands
            .iter()
            .any(|c| c.len() > w.pawns().len() * INPUT_FLOATS)
    {
        return Err(format!("{path}: invalid recording lengths"));
    }
    // The level id carries the generator version: a recording made with
    // another generator must not replay on a different map.
    if let Some(id) = &r.level_id {
        if *id != w.level().id {
            return Err(format!(
                "{path}: recorded on level {id} but this build builds {}",
                w.level().id
            ));
        }
    }
    // Re-run the recorded bots natively: their commands must match the
    // recording exactly (for browser recordings this is WASM-vs-native
    // parity of the bot code itself).
    let mut bots = Vec::new();
    for spec in &r.bots {
        if spec.actor as usize >= w.pawns().len() || spec.config.reaction_delay > u64::MAX / 2 {
            return Err(format!("{path}: invalid bot configuration"));
        }
        if spec.config.policy == sim::bot::PolicySource::External {
            continue;
        }
        let mut bot = sim::bot::Bot::new(r.seed, spec.actor, spec.config);
        if let Some(knobs) = bot.scripted_knobs() {
            bot.set_scripted_knobs(knobs.with_overrides(&spec.knobs)?);
        }
        bots.push(bot);
    }
    for (i, (c, a)) in r.commands.iter().zip(&r.assist).enumerate() {
        for b in bots.iter_mut() {
            b.capture(&w);
            let want = c
                .get(b.actor as usize * INPUT_FLOATS..(b.actor as usize + 1) * INPUT_FLOATS)
                .ok_or("missing bot command")?;
            let got = b.command(w.tick());
            if got[..] != *want {
                return Err(format!(
                    "{path}: bot {} differs at tick {}: recorded {want:?}, native {got:?}",
                    b.actor,
                    i + 1
                ));
            }
        }
        let h = step(&mut w, c, a);
        after(&w);
        for b in bots.iter_mut() {
            b.after_step(&w);
        }
        if r.hashes.get(i) != Some(&h) {
            return Err(format!(
                "{path}: diverged at tick {} (recorded {:?}, native {h})",
                i + 1,
                r.hashes.get(i)
            ));
        }
    }
    Ok(())
}

/// Level boxes packed as the browser adapter packs them (f32: id, kind,
/// flags, center, half, basis columns), so the WASM parity check can compare
/// the generated geometry exactly. Empty for the arena.
fn level_boxes(w: &World) -> Vec<f32> {
    if w.level().generator.is_none() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for b in &w.level().boxes {
        out.extend_from_slice(&[b.id as f32, b.kind as u8 as f32, b.flags as f32]);
        for v in [b.center, b.half, b.basis.x, b.basis.y, b.basis.z] {
            out.extend_from_slice(&[v.x as f32, v.y as f32, v.z as f32]);
        }
    }
    out
}

/// SplitMix64-based generator for fixture commands (independent of sim streams).
struct Gen(u64);
impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
}

/// A recording that exercises movement, look, combat, deaths and assist.
pub fn generate(ticks: usize, seed: u64, map: MapSpec) -> (Value, String) {
    let tuning: Vec<(String, f64)> = Vec::new();
    let mut w = world_for(seed, &tuning, map, sim::world::opponent_controller());
    let mut g = Gen(0xC0FFEE ^ seed);
    let (mut commands, mut assist, mut hashes) = (Vec::new(), Vec::new(), Vec::new());
    let mut seg_left = 0;
    let mut slide_combo = false;
    let mut seg_len = 0;
    let mut seg = [0.0f32; INPUT_FLOATS];
    let mut seg_assist = [0.0f32; 2];
    let (mut fired, mut hits, mut kills, mut jumps, mut slides, mut traversals) =
        (0, 0, 0, 0, 0, 0);
    for t in 0..ticks {
        if seg_left == 0 {
            seg_left = 10 + (g.next() % 80) as usize;
            let a = g.range(0.0, std::f32::consts::TAU);
            let m = if g.f() < 0.2 { 0.0 } else { g.range(0.3, 1.0) };
            seg = [
                a.cos() * m,
                a.sin() * m,
                g.range(-0.15, 0.15),
                g.range(-0.05, 0.05),
                (g.f() < 0.35) as u8 as f32,
                (g.f() < 0.3) as u8 as f32,
                (g.f() < 0.15) as u8 as f32,
                (g.f() < 0.15) as u8 as f32,
                (g.f() < 0.3) as u8 as f32,
                (g.f() < 0.05) as u8 as f32,
            ];
            // Sprint forward, then crouch partway through: a slide.
            slide_combo = g.f() < 0.2;
            if slide_combo {
                seg_left = 70;
                seg[0] = 0.0;
                seg[1] = 1.0;
                seg[7] = 0.0;
                seg[8] = 1.0;
            }
            seg_len = seg_left;
            seg_assist = if g.f() < 0.3 {
                [g.range(-0.05, 0.05), g.range(-0.02, 0.02)]
            } else {
                [0.0, 0.0]
            };
        }
        seg_left -= 1;
        let mut c = seg;
        if slide_combo && seg_len - seg_left > 30 {
            c[7] = 1.0;
        }
        // Mostly face the arena centre so shots land; aim leans toward the nearest live dummy.
        let me = w.pawn(0);
        let target = w
            .pawns()
            .iter()
            .filter(|p| p.id != 0 && !p.dead)
            .min_by(|a, b| {
                let da = (a.body.position - me.body.position).length();
                let db = (b.body.position - me.body.position).length();
                da.total_cmp(&db)
            });
        if let Some(p) = target {
            let d = p.aim_point() - me.eye_position();
            let want = (-d.x).atan2(-d.z);
            let err = sim::math::wrapf(want - me.yaw, -std::f64::consts::PI, std::f64::consts::PI);
            c[2] = (c[2] as f64 - err * 2.0).clamp(-1.0, 1.0) as f32;
            let pitch_want = d.y.atan2(d.horizontal().length());
            c[3] = (c[3] as f64 + (pitch_want - me.pitch) * 2.0).clamp(-1.0, 1.0) as f32;
        }
        // Brief jitter so the stream is not piecewise constant.
        c[2] += g.range(-0.02, 0.02);
        let h = step(&mut w, &c, &seg_assist);
        for e in w.events() {
            match e.kind {
                EventKind::Fired { .. } if e.actor == 0 => fired += 1,
                EventKind::Hit { killed, .. } if e.actor == 0 => {
                    hits += 1;
                    kills += killed as u32;
                }
                EventKind::Jumped if e.actor == 0 => jumps += 1,
                EventKind::SlideStarted if e.actor == 0 => slides += 1,
                EventKind::TraversalStarted { .. } if e.actor == 0 => traversals += 1,
                _ => {}
            }
        }
        commands.push(c.to_vec());
        assist.push(seg_assist.to_vec());
        hashes.push(h);
        let _ = t;
    }
    let summary = format!(
        "{ticks} ticks: {fired} shots, {hits} hits, {kills} kills, {jumps} jumps, {slides} slides, {traversals} traversals"
    );
    let v = json!({
        "format": "fps-recording-v1",
        "sim_version": sim::SIM_VERSION,
        "level_id": w.level().id,
        "map": map_json(map),
        "level_boxes": level_boxes(&w),
        "seed": seed,
        "actors": w.pawns().len(),
        "tuning": serde_json::from_str::<Value>(&Tuning::default().to_json()).unwrap(),
        "commands": commands,
        "assist": assist,
        "hashes": hashes,
        "summary": summary,
    });
    (v, summary)
}

/// One step of the scripted traversal route.
#[derive(Clone, Copy)]
enum Route {
    /// Walk to (x, z) on the floor or a top.
    Go(f64, f64),
    /// Turn to a yaw (radians).
    Face(f64),
    /// Walk forward at 0.6 holding jump for this many ticks.
    Press(usize),
    /// Walk forward at full speed for this many ticks.
    Walk(usize),
    Wait(usize),
}

/// The playground's traversal corner, every move once or more, recorded on
/// the arena so the native/WASM parity check covers traversal paths: vault
/// the rail both ways, mantle the ledge, climb the 2 m block, mantle the step
/// then the 2.6 m wall above it, hold-grab the 2.6 m wall from the floor and
/// jump at the no_mantle block.
pub fn generate_traversal(seed: u64) -> (Value, String) {
    use std::f64::consts::FRAC_PI_2;
    use Route::*;
    const EAST: f64 = -FRAC_PI_2;
    const WEST: f64 = FRAC_PI_2;
    let route = [
        Go(13.0, 18.0),
        Go(15.2, 18.0),
        Face(EAST),
        Press(3),
        Wait(60),
        Go(16.9, 18.0),
        Face(WEST),
        Press(3),
        Wait(60),
        Go(13.0, 14.5),
        Go(15.2, 14.5),
        Face(EAST),
        Press(3),
        Wait(45),
        Walk(40),
        Go(19.2, 11.0),
        Go(18.75, 11.0),
        Face(WEST),
        Press(3),
        Wait(80),
        Walk(40),
        Go(13.0, 11.0),
        Go(13.0, 7.0),
        Go(13.3, 7.0),
        Face(EAST),
        Press(3),
        Wait(45),
        Go(15.4, 7.0),
        Face(EAST),
        Press(3),
        Wait(60),
        Walk(40),
        Go(19.0, 3.0),
        Go(18.9, 3.0),
        Face(WEST),
        Press(20),
        Wait(60),
        Go(19.0, 7.0),
        Go(18.9, 7.0),
        Face(WEST),
        Press(45),
        Wait(60),
    ];
    let tuning: Vec<(String, f64)> = Vec::new();
    let mut w = world_for(
        seed,
        &tuning,
        MapSpec::Arena,
        sim::world::opponent_controller(),
    );
    let (mut commands, mut assist, mut hashes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut kinds, mut jumps) = (Vec::new(), 0);
    let none = [0.0f32; 2];
    let turn = |want: f64, yaw: f64| -> f32 {
        let err = sim::math::wrapf(want - yaw, -std::f64::consts::PI, std::f64::consts::PI);
        // look.x is a fraction of 18 degrees per tick; positive turns right.
        (-err.to_degrees() / 18.0).clamp(-1.0, 1.0) as f32
    };
    for step_ in route {
        let mut n = 0usize;
        loop {
            let me = w.pawn(0);
            let (pos, yaw) = (me.position(), me.yaw);
            let mut c = [0.0f32; INPUT_FLOATS];
            let done = match step_ {
                Go(x, z) => {
                    let d = sim::Vec3::new(x - pos.x, 0.0, z - pos.z);
                    if d.length() < 0.2 || n >= 400 {
                        true
                    } else {
                        let want = (-d.x).atan2(-d.z);
                        c[2] = turn(want, yaw);
                        let err = sim::math::wrapf(
                            want - yaw,
                            -std::f64::consts::PI,
                            std::f64::consts::PI,
                        );
                        c[1] = if err.abs() < 0.5 {
                            (d.length() as f32 * 2.0).min(1.0)
                        } else {
                            0.0
                        };
                        false
                    }
                }
                Face(want) => {
                    c[2] = turn(want, yaw);
                    sim::math::wrapf(want - yaw, -std::f64::consts::PI, std::f64::consts::PI).abs()
                        < 1e-3
                        || n >= 60
                }
                Press(k) => {
                    c[1] = 0.6;
                    c[6] = 1.0;
                    n >= k
                }
                Walk(k) => {
                    c[1] = 1.0;
                    n >= k
                }
                Wait(k) => n >= k,
            };
            if done {
                if std::env::var_os("TRAVERSAL_TRACE").is_some() {
                    eprintln!(
                        "{} done after {n}: {:.2?} on_floor={}",
                        commands.len(),
                        pos,
                        me.is_on_floor()
                    );
                }
                break;
            }
            let h = step(&mut w, &c, &none);
            for e in w.events() {
                match e.kind {
                    EventKind::TraversalStarted { kind } if e.actor == 0 => {
                        kinds.push(kind.as_str())
                    }
                    EventKind::Jumped if e.actor == 0 => jumps += 1,
                    _ => {}
                }
            }
            commands.push(c.to_vec());
            assist.push(none.to_vec());
            hashes.push(h);
            n += 1;
        }
    }
    let ticks = commands.len();
    let summary = format!(
        "{ticks} ticks: {jumps} jumps, traversals [{}]",
        kinds.join(", ")
    );
    let v = json!({
        "format": "fps-recording-v1",
        "sim_version": sim::SIM_VERSION,
        "level_id": w.level().id,
        "map": map_json(MapSpec::Arena),
        "level_boxes": level_boxes(&w),
        "seed": seed,
        "actors": w.pawns().len(),
        "tuning": serde_json::from_str::<Value>(&Tuning::default().to_json()).unwrap(),
        "commands": commands,
        "assist": assist,
        "hashes": hashes,
        "summary": summary,
    });
    (v, summary)
}

/// A bot-vs-bot match on `map`: the opponent slot is external and both
/// actors are `sim::bot` bots with the given policies and temperatures. Every
/// actor's command is recorded, so replaying needs no bot code.
pub fn generate_bots(
    ticks: usize,
    seed: u64,
    map: MapSpec,
    policies: [(sim::bot::PolicySource, f64); 2],
) -> (Value, String) {
    use sim::bot::{step_world, Bot, BotConfig};
    let tuning: Vec<(String, f64)> = Vec::new();
    let mut w = world_for(seed, &tuning, map, ControllerSpec::External);
    let n = w.pawns().len();
    let mut bots: Vec<Bot> = policies
        .iter()
        .enumerate()
        .map(|(a, &(policy, temperature))| {
            Bot::new(
                seed,
                a as u32,
                BotConfig {
                    policy,
                    temperature,
                    reaction_delay: 0,
                    // Off by default; on here so the fixture covers it.
                    perception_delay: true,
                    ..Default::default()
                },
            )
        })
        .collect();
    let (mut commands, mut hashes) = (Vec::new(), Vec::new());
    let mut cmd = vec![0f32; n * INPUT_FLOATS];
    let (mut shots, mut hits, mut kills) = ([0u32; 2], [0u32; 2], [0u32; 2]);
    let mut travelled = [0.0f64; 2];
    let mut closest = f64::INFINITY;
    for _ in 0..ticks {
        for b in bots.iter_mut() {
            b.capture(&w);
        }
        cmd.fill(0.0);
        let before: Vec<_> = (0..2).map(|a| w.pawn(a).position()).collect();
        step_world(&mut w, &mut bots, &mut cmd);
        for a in 0..2u32 {
            let p = w.pawn(a);
            if !p.dead {
                let d = (p.position() - before[a as usize]).length();
                if d < 1.0 {
                    travelled[a as usize] += d;
                }
            }
        }
        if !w.pawn(0).dead && !w.pawn(1).dead {
            closest = closest.min((w.pawn(0).position() - w.pawn(1).position()).length());
        }
        for e in w.events() {
            let a = e.actor as usize;
            match e.kind {
                EventKind::Fired { .. } if a < 2 => shots[a] += 1,
                EventKind::Hit { killed, .. } if a < 2 => {
                    hits[a] += 1;
                    kills[a] += killed as u32;
                }
                _ => {}
            }
        }
        commands.push(cmd.clone());
        hashes.push(format!("{:016x}", w.state_hash()));
    }
    let names = policies.map(|(p, t)| format!("{}@{t}", p.name()));
    let bot_list: Vec<Value> = policies
        .iter()
        .enumerate()
        .map(|(a, (p, t))| json!({"actor": a, "policy": p.name(), "knobs": bots[a].scripted_knobs().map(|k| std::collections::BTreeMap::from(k.values())), "temperature": t, "reaction_ticks": 0,"inertia":true,"perception_delay":true}))
        .collect();
    let summary = format!(
        "{ticks} ticks, {} vs {}: shots {shots:?}, hits {hits:?}, kills {kills:?}, travelled [{:.0}, {:.0}] m, closest {closest:.1} m",
        names[0], names[1], travelled[0], travelled[1]
    );
    let v = json!({
        "format": "fps-recording-v1",
        "sim_version": sim::SIM_VERSION,
        "level_id": w.level().id,
        "map": map_json(map),
        "level_boxes": level_boxes(&w),
        "opponent": ControllerSpec::External.name(),
        "bots": bot_list,
        "seed": seed,
        "actors": n,
        "tuning": serde_json::from_str::<Value>(&Tuning::default().to_json()).unwrap(),
        "commands": commands,
        "assist": vec![[0.0f32; 2]; ticks],
        "hashes": hashes,
        "summary": summary,
    });
    (v, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_fixtures_replay_natively() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/parity/");
        for kind in [
            "move_goal",
            "navigate_goal",
            "explore",
            "dummy",
            "bot",
            "match",
        ] {
            verify(&format!("{dir}scenario_{kind}_v1.json")).unwrap();
        }
        assert_eq!(verify(&format!("{dir}wasm_parity_v1.json")), Ok(3600));
        // Recorded in the browser (WASM, real frame timing and look preview).
        let browser = format!("{dir}browser_session_v1.json");
        let file: Value =
            serde_json::from_str(&std::fs::read_to_string(&browser).unwrap()).unwrap();
        assert_eq!(file["sim_version"], sim::SIM_VERSION);
        assert_eq!(verify(&browser), Ok(237));
        // Generated maps, one per symmetry.
        assert_eq!(verify(&format!("{dir}gen_rotate_v1.json")), Ok(1800));
        assert_eq!(verify(&format!("{dir}gen_mirror_v1.json")), Ok(1800));
        // Scripted route through the playground's traversal corner.
        assert!(verify(&format!("{dir}traversal_v1.json")).is_ok_and(|n| n > 1000));
    }

    #[test]
    fn metadata_and_map_options_survive_parsing() {
        let v = json!({"format":"fps-recording-v1","sim_version":sim::SIM_VERSION,"seed":1,
            "commands":[],"assist":[],"hashes":[],"tuning":{},
            "map":{"kind":"generated","map_seed":"3","side":"B","profile":"training","pair_mode":"any"},
            "meta":{"source":"human","future":{"field":true}}});
        let rec = parse(&v, "test").unwrap();
        assert_eq!(rec.meta.as_ref(), v.get("meta"));
        assert_eq!(map_json(rec.map), v["map"]);
    }

    #[test]
    fn old_recordings_without_map_are_the_arena() {
        assert_eq!(parse_map(&Value::Null), Ok(MapSpec::Arena));
        let m = json!({"kind": "generated", "map_seed": "18446744073709551615", "side": "B"});
        assert_eq!(
            parse_map(&m),
            Ok(MapSpec::Generated {
                profile: Default::default(),
                pair_mode: Default::default(),
                map_seed: u64::MAX,
                player_side: sim::Side::B
            })
        );
        assert_eq!(parse_map(&map_json(MapSpec::Arena)), Ok(MapSpec::Arena));
    }
}
