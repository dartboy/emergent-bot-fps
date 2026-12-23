//! Verify first, then stream one memory-mappable shard per match. Only the
//! recording and tick masks scale with match length, never the vision buffers.
use crate::recording::{self, Recording};
use serde_json::{json, Value};
use sim::bot::{Bot, BotConfig, PolicySource, DECISION_EVERY};
use sim::{Tuning, INPUT_FLOATS};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const WINDOW: usize = DECISION_EVERY as usize;

struct Options {
    out: PathBuf,
    shift: usize,
    idle: usize,
    synthetic: bool,
    build: String,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut paths = vec![];
    let mut out = None;
    let mut workers = 2usize;
    let mut shift = 1usize;
    let mut seconds = 20.0f64;
    let mut synthetic = false;
    let mut build = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(value()?)),
            "--workers" => workers = value()?.parse().map_err(|_| "invalid workers")?,
            "--label-shift" => shift = value()?.parse().map_err(|_| "invalid label shift")?,
            "--idle-seconds" => seconds = value()?.parse().map_err(|_| "invalid idle seconds")?,
            "--client-build" => build = value()?.clone(),
            "--allow-synthetic" => synthetic = true,
            "--stdin" => {
                for line in io::stdin().lines() {
                    paths.push(line.map_err(|e| e.to_string())?);
                }
            }
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            _ => paths.push(arg.clone()),
        }
    }
    if paths.is_empty() || !(1..=16).contains(&workers) || !seconds.is_finite() || seconds <= 0. {
        return Err("need recordings, 1..16 workers and positive idle seconds".into());
    }
    let opts = Options {
        out: out.ok_or("missing --out")?,
        shift,
        idle: (seconds * 60.).ceil() as usize,
        synthetic,
        build,
    };
    fs::create_dir_all(&opts.out).map_err(|e| e.to_string())?;
    if fs::read_dir(&opts.out)
        .map_err(|e| e.to_string())?
        .next()
        .is_some()
    {
        return Err("use an empty output directory".into());
    }
    let next = AtomicUsize::new(0);
    let mut sources = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(paths.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut rows = Vec::new();
                    loop {
                        let id = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = paths.get(id) else { break };
                        match prepare(path, &opts) {
                            Ok((r, ticks)) => rows.push(write_match(&opts, path, id, &r, &ticks)?),
                            Err(e) => eprintln!("skip {path}: {e}"),
                        }
                    }
                    Ok::<_, io::Error>(rows)
                })
            })
            .collect();
        let mut all = vec![];
        for h in handles {
            all.extend(h.join().unwrap().map_err(|e| e.to_string())?);
        }
        Ok::<_, String>(all)
    })?;
    sources.sort_by_key(|s| s["id"].as_u64());
    let count: u64 = sources.iter().map(|s| s["count"].as_u64().unwrap()).sum();
    let manifest = json!({"format":"fps-bc-v2","policy_contract":sim::bot::POLICY_CONTRACT,"sim_version":sim::SIM_VERSION,
        "obs_format":sim::vision::OBSERVATION_FORMAT,"mapgen_version":sim::MAPGEN_VERSION,
        "label_shift":shift,"window":WINDOW,"idle_seconds":seconds,"count":count,
        "matches":sources.len(),"skipped":paths.len()-sources.len(),"sources":sources});
    fs::write(
        opts.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    println!(
        "{} matches, {count} decisions, {} skipped",
        sources.len(),
        paths.len() - sources.len()
    );
    if count == 0 {
        return Err("no usable decisions".into());
    }
    Ok(())
}

fn prepare(path: &str, opts: &Options) -> Result<(Recording, Vec<usize>), String> {
    let v: Value =
        serde_json::from_reader(BufReader::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    prepare_value(v, path, opts)
}

fn prepare_value(v: Value, path: &str, opts: &Options) -> Result<(Recording, Vec<usize>), String> {
    if v["sim_version"] != sim::SIM_VERSION {
        return Err(format!(
            "sim version {} expected {}",
            v["sim_version"],
            sim::SIM_VERSION
        ));
    }
    let meta = &v["meta"];
    let synthetic = opts.synthetic && meta["source"] == "synthetic";
    if !synthetic {
        if meta["source"] != "human" {
            return Err("bot or unknown source".into());
        }
        let build = meta["client_build"]
            .as_str()
            .ok_or("missing client build")?;
        if build != "dev" && !(build.len() >= 7 && opts.build.starts_with(build)) {
            return Err(format!("client build mismatch: {build}"));
        }
        if !matches!(
            meta["input_device"].as_str(),
            Some("mouse" | "gamepad" | "mixed")
        ) || !matches!(
            meta["outcome"]["ended"].as_str(),
            Some("quit" | "limit" | "manual" | "change" | "hidden")
        ) {
            return Err("incomplete match metadata".into());
        }
        // A scripted opponent must be reproducible, even when only its
        // recorded commands would have sufficed to reproduce the hashes.
        if let Some(policy) = meta["opponent"]["policy"]
            .as_str()
            .and_then(PolicySource::from_name)
        {
            if policy != PolicySource::External
                && !v["bots"].as_array().is_some_and(|bots| {
                    bots.iter().any(|b| {
                        b["actor"] == 1
                            && b["policy"].as_str().and_then(PolicySource::from_name)
                                == Some(policy)
                            && b["temperature"].is_number()
                            && b["reaction_ticks"].is_u64()
                            && (policy == PolicySource::Random || b["knobs"].is_object())
                    })
                })
            {
                return Err("missing effective opponent settings".into());
            }
        }
    }
    let defaults: Value = serde_json::from_str(&Tuning::default().to_json()).unwrap();
    let tuning = v["tuning"].as_object().ok_or("missing tuning")?;
    if tuning.len() != defaults.as_object().unwrap().len()
        || tuning
            .iter()
            .any(|(k, x)| x.as_f64().is_none() || x.as_f64() != defaults[k].as_f64())
    {
        return Err("incompatible tuning".into());
    }
    let actors = v["actors"]
        .as_u64()
        .filter(|n| (1..=256).contains(n))
        .ok_or("invalid actor count")? as usize;
    let width = if v["opponent"] == "external" {
        actors * INPUT_FLOATS
    } else {
        INPUT_FLOATS
    };
    for (key, n) in [("commands", width), ("assist", 2)] {
        for row in v[key].as_array().ok_or("missing tick data")? {
            let a = row.as_array().ok_or("invalid tick")?;
            if a.len() != n
                || a.iter()
                    .any(|x| !x.as_f64().is_some_and(|f| (f as f32).is_finite()))
            {
                return Err(format!("invalid {key} row"));
            }
        }
    }
    let r = recording::parse(&v, path)?;
    if r.level_id.is_none()
        || r.commands.is_empty()
        || r.bots.iter().any(|b| b.actor == 0)
        || v["agents"]
            .as_array()
            .is_some_and(|a| a.iter().any(|b| b["actor"] == 0 && b["policy"] != "player"))
    {
        return Err("incomplete or bot-controlled recording".into());
    }
    drop(v);
    let mut valid = Vec::new();
    let mut alive_before = true;
    recording::verify_ticks(&r, path, |w| {
        let alive = !w.pawn(0).dead && w.pawns().len() == actors;
        valid.push(alive && alive_before);
        alive_before = alive;
    })?;
    let mut start = 0;
    for i in 0..=valid.len() {
        if i == valid.len() || r.commands[i][..INPUT_FLOATS].iter().any(|&x| x != 0.) {
            if i - start >= opts.idle {
                valid[start..i].fill(false);
            }
            start = i + 1;
        }
    }
    // Prefix count rejects even a gap between capture and a delayed label.
    let mut bad = vec![0usize];
    for ok in valid {
        bad.push(bad.last().unwrap() + usize::from(!ok));
    }
    let span = opts
        .shift
        .checked_add(WINDOW)
        .ok_or("label shift overflow")?;
    let ticks: Vec<_> = (0..bad.len().saturating_sub(span))
        .step_by(WINDOW)
        .filter(|&t| bad[t] == bad[t + span])
        .collect();
    if ticks.is_empty() {
        return Err("no complete active windows".into());
    }
    Ok((r, ticks))
}

// NumPy v1.0, C order. Keep the data offset aligned to 64 bytes.
fn array(
    opts: &Options,
    id: usize,
    name: &str,
    dtype: &str,
    shape: &str,
) -> io::Result<BufWriter<File>> {
    let mut f = BufWriter::new(File::create_new(opts.out.join(format!("{id}-{name}.npy")))?);
    let header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({shape}), }}");
    let len = (header.len() + 11).next_multiple_of(64) - 10;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(len as u16).to_le_bytes())?;
    writeln!(f, "{header:<width$}", width = len - 1)?;
    Ok(f)
}

fn label(rows: &[Vec<f32>]) -> [f32; INPUT_FLOATS] {
    let mut y = [0.; INPUT_FLOATS];
    for row in rows {
        let row = sim::InputState::from_array(row).to_array();
        for (i, x) in y.iter_mut().enumerate() {
            *x += if i < 4 {
                row[i]
            } else {
                u8::from(row[i] > 0.5) as f32
            };
        }
    }
    for (i, x) in y.iter_mut().enumerate() {
        match i {
            0 | 1 => *x /= WINDOW as f32,
            2 | 3 => (),
            5 | 8 => *x = u8::from(*x >= 2.) as f32,
            _ => *x = u8::from(*x > 0.) as f32,
        }
    }
    y
}

fn write_match(
    opts: &Options,
    path: &str,
    id: usize,
    r: &Recording,
    ticks: &[usize],
) -> io::Result<Value> {
    let n = ticks.len();
    let mut vision = array(opts, id, "vision", "|u1", &format!("{n},3,96,96,4"))?;
    let mut state = array(
        opts,
        id,
        "state",
        "<f4",
        &format!("{n},{}", sim::bot::STATE_SIZE),
    )?;
    let mut actions = array(opts, id, "actions", "<f4", &format!("{n},10"))?;
    let mut flags = array(opts, id, "flags", "<u8", &format!("{n},4"))?;
    let mut world = recording::world_for(r.seed, &r.tuning, r.map, r.opponent);
    world
        .configure_scenario(&r.setup)
        .map_err(io::Error::other)?;
    let mut sensor = Bot::new(
        r.seed,
        0,
        BotConfig {
            policy: PolicySource::External,
            ..Default::default()
        },
    );
    let mut k = 0;
    for (t, (c, a)) in r.commands.iter().zip(&r.assist).enumerate() {
        if sensor.capture(&world) && ticks.get(k) == Some(&t) {
            let first = sensor.first_of_life() || k == 0 || ticks[k - 1] + WINDOW != t;
            vision.write_all(sensor.planes())?;
            for x in sensor.state() {
                state.write_all(&x.to_le_bytes())?;
            }
            let begin = t + opts.shift;
            for x in label(&r.commands[begin..begin + WINDOW]) {
                actions.write_all(&x.to_le_bytes())?;
            }
            for x in [t as u64, first as u64, 1, id as u64] {
                flags.write_all(&x.to_le_bytes())?;
            }
            k += 1;
        }
        recording::step(&mut world, c, a);
        sensor.after_step(&world);
    }
    assert_eq!(k, n);
    for mut file in [vision, state, actions, flags] {
        file.flush()?;
    }
    Ok(
        json!({"id":id,"file":path,"meta":r.meta,"count":n,"seed":r.seed,"level":r.level_id,
        "match":format!("{}:{}",r.seed,r.level_id.as_ref().unwrap())}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_controls() {
        let mut rows = vec![vec![0.; INPUT_FLOATS]; WINDOW];
        for row in &mut rows {
            row[2] = 0.17;
            row[3] = -0.05;
        }
        rows[1][4..].fill(1.);
        rows[2][5] = 1.;
        let y = label(&rows);
        assert!((y[2] / 3. - 0.17).abs() < 1e-6 && (y[3] / 3. + 0.05).abs() < 1e-6);
        assert_eq!(y[4..], [1., 1., 1., 1., 0., 1.]);
    }

    // The Python integration check requests a current-version fixture and
    // independent float observations for comparison with its byte decoder.
    #[test]
    fn held_fixture() {
        let dir = std::env::var_os("FPS_BC_FIXTURE").map(PathBuf::from);
        let (mut v, _) = recording::generate(40, 7, sim::MapSpec::Arena);
        let r = recording::parse(&v, "fixture").unwrap();
        let mut w = recording::world_for(r.seed, &r.tuning, r.map, r.opponent);
        let mut observer = Bot::new(r.seed, 0, BotConfig::default());
        let mut reference = Vec::new();
        for t in 0..40 {
            if observer.capture(&w) {
                for x in observer.vision().iter().chain(observer.state()) {
                    reference.write_all(&x.to_le_bytes()).unwrap();
                }
            }
            let mut c = [0.; INPUT_FLOATS];
            if !(12..18).contains(&t) {
                c[1] = 0.5;
                c[2] = 0.17;
                c[3] = -0.05;
                c[4] = 1.;
            }
            let assist = [0.01, 0.02];
            v["commands"][t] = json!(c);
            v["assist"][t] = json!(assist);
            v["hashes"][t] = json!(recording::step(&mut w, &c, &assist));
            observer.after_step(&w);
        }
        v["meta"] = json!({"source":"synthetic","input_device":"mixed"});
        let opts = Options {
            out: PathBuf::new(),
            shift: 1,
            idle: 6,
            synthetic: false,
            build: "1234567".into(),
        };
        assert!(prepare_value(v.clone(), "fixture", &opts).is_err());
        if let Some(dir) = dir {
            fs::write(dir.join("reference.bin"), reference).unwrap();
            fs::write(dir.join("held.json"), serde_json::to_vec(&v).unwrap()).unwrap();
        }
        v["meta"] = json!({"source":"human","input_device":"mixed","client_build":"1234567",
            "outcome":{"ended":"limit","kills":0,"deaths":1}});
        let (_, ticks) = prepare_value(v.clone(), "fixture", &opts).unwrap();
        assert_eq!(ticks, [0, 3, 6, 18, 21, 24, 27, 30, 33, 36]);
        for (key, value) in [
            ("source", "bot"),
            ("source", "unknown"),
            ("client_build", "abcdef0"),
        ] {
            let mut changed = v.clone();
            changed["meta"][key] = json!(value);
            assert!(prepare_value(changed, "fixture", &opts).is_err());
        }
        let mut short = v.clone();
        short["assist"].as_array_mut().unwrap().pop();
        assert!(prepare_value(short, "fixture", &opts).is_err());
        v["tuning"]["max_turn_rate"] = json!(123);
        assert!(prepare_value(v, "fixture", &opts).is_err());
    }
}
