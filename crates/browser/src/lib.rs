//! wasm-bindgen adapter. JS calls `step` once per tick with ten floats per
//! actor, then reads packed f32 buffers through views on WASM memory
//! (`*_ptr` / `*_len`). The layout is described by `layout()` (versioned);
//! the simulation's own Rust layout stays private.
//!
//! Views must be recreated whenever `memory.buffer` changes (memory growth).

use sim::assist::AimAssist;
use sim::bot::{Bot, BotConfig, PolicySource};
use sim::level::SurfaceKind;
use sim::vision::VisionSensor;
use sim::{EventKind, MapSpec, Snapshot, World, WorldConfig, INPUT_FLOATS};
use wasm_bindgen::prelude::*;

pub const LAYOUT_VERSION: u32 = 2;

/// Pawn record fields, in order. Stride = `PAWN_FIELDS.len()`.
pub const PAWN_FIELDS: &[&str] = &[
    "prev_x",
    "prev_y",
    "prev_z",
    "x",
    "y",
    "z",
    "prev_yaw",
    "yaw",
    "prev_pitch",
    "pitch",
    "recoil_x",
    "recoil_y",
    "vx",
    "vy",
    "vz",
    "height",
    "crouch",
    "flags",
    "move_state",
    "health",
    "max_health",
    "mag",
    "reserve",
    "ads_amount",
    "bloom",
    "spread",
    "reload_progress",
    "kind",
    "hspeed",
    "respawn_in",
    "damage_taken",
    "reserved",
];
/// Bits of the `flags` field.
pub const PAWN_FLAGS: &[&str] = &[
    "on_floor",
    "on_wall",
    "on_ceiling",
    "sprinting",
    "sliding",
    "dead",
    "ads",
    "firing",
    "reloading",
    "crouch_sprinting",
];
pub const MOVE_STATES: &[&str] = &[
    "idle",
    "walk",
    "sprint",
    "crouch",
    "air",
    "slide",
    "dead",
    "crouch_sprint",
    "vault",
    "mantle",
    "climb",
];
pub const EVENT_STRIDE: usize = 12;
/// Event types (index = type id). Payload p0..p9 per type in `layout()`.
pub const EVENT_TYPES: &[(&str, &str)] = &[
    ("none", ""),
    ("jumped", ""),
    ("landed", "impact_speed"),
    ("slide_started", ""),
    ("damaged", "amount,source,has_from,from_x,from_y,from_z"),
    ("died", "killer"),
    ("respawned", ""),
    (
        "fired",
        "from_x,from_y,from_z,to_x,to_y,to_z,normal_x,normal_y,normal_z,hit_world",
    ),
    ("hit", "victim,damage,headshot,killed"),
    ("dry_fire", ""),
    ("reload_started", ""),
    ("reload_finished", ""),
    ("picked_up", "pickup,kind"),
    ("pickup_respawned", "pickup"),
    ("traversal_started", "kind"),
    ("sound", "kind,x,y,z"),
];
/// Pickup record: id, kind (0 = ammo), base xyz, half extents xyz, active,
/// seconds until it reappears (0 while active).
pub const PICKUP_FIELDS: &[&str] = &[
    "id",
    "kind",
    "x",
    "y",
    "z",
    "hx",
    "hy",
    "hz",
    "active",
    "respawn_in",
];
/// Static box record: id, kind, flags, center xyz, half xyz, basis columns x/y/z.
pub const BOX_FIELDS: &[&str] = &[
    "id", "kind", "flags", "cx", "cy", "cz", "hx", "hy", "hz", "ax_x", "ax_y", "ax_z", "ay_x",
    "ay_y", "ay_z", "az_x", "az_y", "az_z",
];

#[wasm_bindgen]
pub struct Sim {
    world: World,
    pawns: Vec<f32>,
    events: Vec<f32>,
    applied: Vec<f32>,
    boxes: Vec<f32>,
    pickups: Vec<f32>,
    assist: AimAssist,
    human: u32,
    snapshot: Option<Snapshot>,
    sensor: VisionSensor,
    /// Bot-driven actors (`sim::bot`), run inside `step`.
    bots: Vec<Bot>,
    /// The raw commands of the last `step` (ten floats per actor), bots'
    /// slots included: recording these replays the tick exactly.
    commands: Vec<f32>,
    assist_buf: Vec<f32>,
}

fn parse_policy(s: &str) -> Result<PolicySource, JsError> {
    PolicySource::from_name(s)
        .ok_or_else(|| JsError::new(&format!("unknown policy {s} (scripted, random, external)")))
}

/// Parse `{"a": 1.5, "b": 2}` (no nesting, no escapes in keys).
/// Strict parser for a flat JSON object of numbers: `{"name": 1.5, ...}`.
/// Keys are plain strings (no escapes), values JSON numbers; anything else
/// (nesting, strings, booleans, null, trailing commas) is an error.
fn parse_knob_object(s: &str) -> Result<Vec<(String, f64)>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let ws = |i: &mut usize| {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    let expect = |i: &mut usize, c: u8| -> Result<(), String> {
        ws(i);
        if b.get(*i) == Some(&c) {
            *i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, *i))
        }
    };
    expect(&mut i, b'{')?;
    let mut out = Vec::new();
    ws(&mut i);
    if b.get(i) == Some(&b'}') {
        i += 1;
    } else {
        loop {
            expect(&mut i, b'"')?;
            let start = i;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' || b[i] < 0x20 {
                    return Err(format!("unsupported character in key at byte {i}"));
                }
                i += 1;
            }
            let key = std::str::from_utf8(&b[start..i])
                .map_err(|e| e.to_string())?
                .to_string();
            expect(&mut i, b'"')?;
            expect(&mut i, b':')?;
            ws(&mut i);
            let start = i;
            if b.get(i) == Some(&b'-') {
                i += 1;
            }
            let digits = |i: &mut usize| {
                let s = *i;
                while *i < b.len() && b[*i].is_ascii_digit() {
                    *i += 1;
                }
                *i > s
            };
            let int_start = i;
            if !digits(&mut i) || (b[int_start] == b'0' && i - int_start > 1) {
                return Err(format!("expected a number for {key:?}"));
            }
            if b.get(i) == Some(&b'.') {
                i += 1;
                if !digits(&mut i) {
                    return Err(format!("bad fraction for {key:?}"));
                }
            }
            if matches!(b.get(i), Some(b'e' | b'E')) {
                i += 1;
                if matches!(b.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                if !digits(&mut i) {
                    return Err(format!("bad exponent for {key:?}"));
                }
            }
            let value: f64 = std::str::from_utf8(&b[start..i])
                .unwrap()
                .parse()
                .map_err(|_| format!("bad number for {key:?}"))?;
            out.push((key, value));
            ws(&mut i);
            match b.get(i) {
                Some(b',') => i += 1,
                Some(b'}') => {
                    i += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' at byte {i}")),
            }
        }
    }
    ws(&mut i);
    if i != b.len() {
        return Err(format!("trailing characters at byte {i}"));
    }
    Ok(out)
}

fn parse_flat_json(s: &str) -> Vec<(String, f64)> {
    s.trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split(',')
        .filter_map(|kv| {
            let (k, v) = kv.split_once(':')?;
            Some((
                k.trim().trim_matches('"').to_string(),
                v.trim().parse().ok()?,
            ))
        })
        .collect()
}

/// Value of `"key"` in a flat JSON object: a string's contents or a bare token.
fn json_field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let at = s.find(&format!("\"{key}\""))? + key.len() + 2;
    let rest = s[at..].trim_start().strip_prefix(':')?.trim_start();
    if let Some(r) = rest.strip_prefix('"') {
        return r.split('"').next();
    }
    rest.split([',', '}']).next().map(str::trim)
}

fn parse_map_json(s: &str) -> Result<MapSpec, String> {
    let kind = json_field(s, "kind").ok_or("map spec without kind")?;
    MapSpec::from_options(
        kind,
        json_field(s, "map_seed"),
        json_field(s, "side"),
        json_field(s, "profile"),
        json_field(s, "pair_mode"),
    )
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

#[wasm_bindgen]
impl Sim {
    /// A populated arena (player = actor 0, five scripted dummies).
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u64) -> Sim {
        Sim::with_tuning(seed, "{}")
    }

    /// A populated arena whose starting tuning comes from a flat JSON object
    /// (`{"name": value, ...}`, as `tuning_json` writes). Unlike `set_tuning`,
    /// this is starting configuration, not a logged change.
    pub fn with_tuning(seed: u64, tuning_json: &str) -> Sim {
        Sim::build(
            seed,
            tuning_json,
            MapSpec::Arena,
            sim::world::opponent_controller(),
        )
    }

    /// A populated world on the map `map_json` names: `{"kind":"arena"}` or
    /// `{"kind":"generated","map_seed":"<u64 as decimal string>","side":"A"|"B"}`.
    /// Starting tuning as in `with_tuning`.
    pub fn with_map(seed: u64, tuning_json: &str, map_json: &str) -> Result<Sim, JsError> {
        let spec = parse_map_json(map_json).map_err(|e| JsError::new(&e))?;
        Ok(Sim::build(
            seed,
            tuning_json,
            spec,
            sim::world::opponent_controller(),
        ))
    }

    /// As `with_map`, with the opponent slot (actor 1) driven by `opponent`:
    /// `external` (a bot or a replay drives it), `static`, `strafe`,
    /// `strafe_crouch` or `strafe_jump`.
    pub fn with_opponent(
        seed: u64,
        tuning_json: &str,
        map_json: &str,
        opponent: &str,
    ) -> Result<Sim, JsError> {
        let spec = parse_map_json(map_json).map_err(|e| JsError::new(&e))?;
        let op = sim::ControllerSpec::from_name(opponent)
            .ok_or_else(|| JsError::new(&format!("unknown opponent controller {opponent}")))?;
        Ok(Sim::build(seed, tuning_json, spec, op))
    }

    /// Apply a training recording's setup before the first tick.
    pub fn configure_scenario(&mut self, json: &str) -> Result<(), JsError> {
        let setup = serde_json::from_str(json).map_err(|e| JsError::new(&e.to_string()))?;
        self.world
            .configure_scenario(&setup)
            .map_err(|e| JsError::new(&e))?;
        self.pack_boxes();
        self.pack();
        Ok(())
    }
    pub fn beacon_center(&self) -> Vec<f32> {
        self.world
            .beacon()
            .map_or_else(Vec::new, |b| b.center.to_array().map(|x| x as f32).to_vec())
    }

    /// The world's level (JSON): `level_id`, `map` (the spec, as `with_map`
    /// takes it), `symmetry` and generator diagnostics (null on the arena).
    pub fn level_info(&self) -> String {
        let l = self.world.level();
        let g = l.generator;
        format!(
            "{{\"level_id\":{},\"map\":{},\"symmetry\":{},\"generator_attempts\":{},\"fallback\":{},\"width\":{},\"depth\":{}}}",
            json_str(&l.id),
            self.world.map_spec().to_json(),
            l.symmetry.map_or("null".into(), |s| json_str(s.as_str())),
            g.map_or("null".into(), |g| g.attempts.to_string()),
            g.is_some_and(|g| g.fallback),
            g.map_or("null".into(), |g| format!("{:?}", g.width)),
            g.map_or("null".into(), |g| format!("{:?}", g.depth)),
        )
    }

    /// Layout descriptor (JSON): strides, field offsets, flag bits, event types.
    /// `level_id` is the default level's; a world's own is in `level_info`.
    pub fn layout() -> String {
        let list = |v: &[&str]| v.iter().map(|s| json_str(s)).collect::<Vec<_>>().join(",");
        let events = EVENT_TYPES
            .iter()
            .map(|(n, p)| {
                format!(
                    "{{\"name\":{},\"payload\":[{}]}}",
                    json_str(n),
                    list(&p.split(',').filter(|x| !x.is_empty()).collect::<Vec<_>>())
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"version\":{LAYOUT_VERSION},\"scalar\":\"f32\",\"tick_rate\":{},\"input_floats\":{INPUT_FLOATS},\
             \"input_order\":[\"move_x\",\"move_y\",\"look_x\",\"look_y\",\"fire\",\"ads\",\"jump\",\"crouch\",\"sprint\",\"reload\"],\
             \"pawn\":{{\"stride\":{},\"fields\":[{}],\"flags\":[{}],\"move_states\":[{}]}},\
             \"event\":{{\"stride\":{EVENT_STRIDE},\"header\":[\"type\",\"actor\"],\"types\":[{events}]}},\
             \"box\":{{\"stride\":{},\"fields\":[{}],\"kinds\":[\"floor\",\"wall\",\"cover\"]}},\
             \"pickup\":{{\"stride\":{},\"fields\":[{}],\"kinds\":[\"ammo\"]}},\
             \"observation_format\":{},\
             \"sim_version\":{},\"mapgen_version\":{},\"policy_contract\":{},\"state_layout\":{},\"action_layout\":{},\"level_id\":{},\"rng\":{}}}",
            sim::TICK_RATE,
            PAWN_FIELDS.len(),
            list(PAWN_FIELDS),
            list(PAWN_FLAGS),
            list(MOVE_STATES),
            BOX_FIELDS.len(),
            list(BOX_FIELDS),
            PICKUP_FIELDS.len(),
            list(PICKUP_FIELDS),
            sim::vision::OBSERVATION_FORMAT,
            json_str(sim::SIM_VERSION),
            json_str(sim::MAPGEN_VERSION),
            sim::bot::POLICY_CONTRACT,
            sim::bot::STATE_LAYOUT,
            sim::bot::ACTION_LAYOUT,
            json_str(sim::level::ARENA_LEVEL_ID),
            json_str(sim::rng::RNG_STREAM_VERSION),
        )
    }

    pub fn actor_count(&self) -> u32 {
        self.world.pawns().len() as u32
    }
    /// Number of completed ticks.
    pub fn tick(&self) -> u32 {
        self.world.tick() as u32
    }
    pub fn seed(&self) -> u64 {
        self.world.seed()
    }

    /// Advance one tick. `commands`: ten floats per actor in ID order (or
    /// empty); `assist`: two floats per actor (or empty). Bot actors' slots
    /// are replaced by their bots' commands (and their assist zeroed): each
    /// bot captures first when the tick is a decision tick. Returns the
    /// number of the tick just simulated. Buffers are refreshed before
    /// returning; `commands_ptr` then holds what was actually stepped.
    pub fn step(&mut self, commands: &[f32], assist: &[f32]) -> u32 {
        let n = self.world.pawns().len() * INPUT_FLOATS;
        assert!(
            commands.is_empty() || commands.len() == n,
            "commands must hold {n} floats"
        );
        self.commands.clear();
        if commands.is_empty() {
            self.commands.resize(n, 0.0);
        } else {
            self.commands.extend_from_slice(commands);
        }
        self.assist_buf.clear();
        self.assist_buf.extend_from_slice(assist);
        let tick = self.world.tick();
        for b in self.bots.iter_mut() {
            b.capture(&self.world);
            let a = b.actor as usize;
            self.commands[a * INPUT_FLOATS..(a + 1) * INPUT_FLOATS]
                .copy_from_slice(&b.command(tick));
            if !self.assist_buf.is_empty() {
                self.assist_buf[a * 2] = 0.0;
                self.assist_buf[a * 2 + 1] = 0.0;
            }
        }
        let t = self.world.step(&self.commands, &self.assist_buf);
        for b in self.bots.iter_mut() {
            b.after_step(&self.world);
        }
        self.pack();
        t as u32
    }

    /// Raw commands of the last `step`, ten floats per actor (bots included).
    pub fn commands_ptr(&self) -> *const f32 {
        self.commands.as_ptr()
    }
    pub fn commands_len(&self) -> usize {
        self.commands.len()
    }

    // ---- bots (sim::bot; policy contract v3)
    /// Let a bot drive `actor`, whose world controller must be external (the
    /// player slot, or the opponent slot of a world built `with_opponent(..,
    /// "external")`). `policy`: `scripted`, `random` or `external` (a model
    /// answers through `bot_submit`). `reaction_ticks` delays its decisions.
    pub fn bot_add(
        &mut self,
        actor: u32,
        policy: &str,
        temperature: f64,
        reaction_ticks: u32,
    ) -> Result<(), JsError> {
        let p = self
            .world
            .pawns()
            .get(actor as usize)
            .ok_or_else(|| JsError::new(&format!("no actor {actor}")))?;
        if !matches!(p.controller, sim::pawn::Controller::External) {
            return Err(JsError::new(&format!(
                "actor {actor} is scripted; a bot needs an external actor"
            )));
        }
        let policy = parse_policy(policy)?;
        self.bots.retain(|b| b.actor != actor);
        self.bots.push(Bot::new(
            self.world.seed(),
            actor,
            BotConfig {
                policy,
                temperature: temperature.max(0.0),
                reaction_delay: reaction_ticks as u64,
                ..Default::default()
            },
        ));
        self.bots.sort_by_key(|b| b.actor);
        Ok(())
    }
    pub fn bot_feel(
        &mut self,
        actor: u32,
        inertia: bool,
        perception_delay: bool,
    ) -> Result<(), JsError> {
        let b = self.bot_mut(actor)?;
        b.config.inertia = inertia;
        b.config.perception_delay = perception_delay;
        b.reset();
        Ok(())
    }
    /// Range of the perception delay in captures of 50 ms, at most 4.
    pub fn bot_delay(&mut self, actor: u32, min: u8, max: u8) -> Result<(), JsError> {
        if min > max || max > 4 {
            return Err(JsError::new(
                "delay must be 0 to 4 captures, shortest first",
            ));
        }
        let b = self.bot_mut(actor)?;
        b.config.delay_captures = [min, max];
        b.reset();
        Ok(())
    }
    pub fn bot_remove(&mut self, actor: u32) {
        self.bots.retain(|b| b.actor != actor);
    }
    pub fn bot_set_knobs(&mut self, actor: u32, json: &str) -> Result<(), JsError> {
        let fields = parse_knob_object(json)
            .map_err(|e| JsError::new(&format!("expected a flat object of numeric knobs: {e}")))?;
        let b = self.bot_mut(actor)?;
        let knobs = b
            .scripted_knobs()
            .ok_or_else(|| JsError::new("expected scripted policy"))?;
        b.set_scripted_knobs(
            knobs
                .with_overrides(&fields)
                .map_err(|e| JsError::new(&e))?,
        );
        Ok(())
    }

    /// Switch a bot's policy source; a change resets its memory.
    pub fn bot_set_policy(&mut self, actor: u32, policy: &str) -> Result<(), JsError> {
        let policy = parse_policy(policy)?;
        self.bot_mut(actor)?.set_policy(policy);
        Ok(())
    }
    /// Change temperature and reaction delay (applies from the next decision).
    pub fn bot_configure(
        &mut self,
        actor: u32,
        temperature: f64,
        reaction_ticks: u32,
    ) -> Result<(), JsError> {
        let b = self.bot_mut(actor)?;
        b.config.temperature = temperature.max(0.0);
        b.config.reaction_delay = reaction_ticks as u64;
        Ok(())
    }
    /// The bot actors (ascending).
    pub fn bot_actors(&self) -> Vec<u32> {
        self.bots.iter().map(|b| b.actor).collect()
    }
    /// JSON: actor, policy, temperature, reaction_ticks, decisions, dropped,
    /// awaiting (capture tick or null), first_of_life.
    pub fn bot_info(&self, actor: u32) -> Result<String, JsError> {
        let b = self.bot_ref(actor)?;
        let knobs = b.scripted_knobs().map_or_else(
            || "null".to_string(),
            |k| {
                let entries = k.values().map(|(key, v)| format!("{}:{v}", json_str(key)));
                format!("{{{}}}", entries.join(","))
            },
        );
        Ok(format!(
            "{{\"actor\":{},\"policy\":{},\"temperature\":{:?},\"reaction_ticks\":{},\"inertia\":{},\"perception_delay\":{},\"delay_captures\":{:?},\"knobs\":{knobs},\"decisions\":{},\"dropped\":{},\"awaiting\":{},\"first_of_life\":{}}}",
            b.actor,
            json_str(b.config.policy.name()),
            b.config.temperature,
            b.config.reaction_delay,
            b.config.inertia,
            b.config.perception_delay,
            b.config.delay_captures,
            b.decisions(),
            b.dropped(),
            b.awaiting().map_or("null".to_string(), |t| t.to_string()),
            b.first_of_life(),
        ))
    }
    /// Saved only for replay overlays, never used for inference.
    pub fn bot_markers(&self, actor: u32) -> Result<String, JsError> {
        let b = self.bot_ref(actor)?;
        Ok(
            serde_json::json!({"points":b.marker_points(),"checked":b.state()[63]>0.,
          "uncertainty":10.*b.state()[65],"action":b.last_action().map(|a|a.marker)})
            .to_string(),
        )
    }
    /// Observation planes (format v5) of the bot's latest capture.
    pub fn bot_planes_ptr(&self, actor: u32) -> Result<*const u8, JsError> {
        Ok(self.bot_ref(actor)?.planes().as_ptr())
    }
    /// Decoded `[10,96,96]` vision tensor of the latest capture (f32).
    pub fn bot_vision_ptr(&self, actor: u32) -> Result<*const f32, JsError> {
        Ok(self.bot_ref(actor)?.vision().as_ptr())
    }
    /// State vector `[76]` of the latest capture (f32).
    pub fn bot_state_ptr(&self, actor: u32) -> Result<*const f32, JsError> {
        Ok(self.bot_ref(actor)?.state().as_ptr())
    }
    /// Answer an external-policy bot's capture with 64 logits. False when
    /// stale, out of order or non-finite (the decision is dropped).
    pub fn bot_submit(
        &mut self,
        actor: u32,
        capture_tick: u32,
        logits: &[f32],
    ) -> Result<bool, JsError> {
        if logits.len() < sim::bot::LOGITS_SIZE {
            return Err(JsError::new("logits must hold 64 floats"));
        }
        Ok(self.bot_mut(actor)?.submit(capture_tick as u64, logits))
    }

    // ---- packed buffers (views on wasm memory)
    pub fn pawns_ptr(&self) -> *const f32 {
        self.pawns.as_ptr()
    }
    pub fn pawns_len(&self) -> usize {
        self.pawns.len()
    }
    pub fn events_ptr(&self) -> *const f32 {
        self.events.as_ptr()
    }
    pub fn events_len(&self) -> usize {
        self.events.len()
    }
    /// Validated commands each actor used on the last tick (ten floats each).
    pub fn applied_ptr(&self) -> *const f32 {
        self.applied.as_ptr()
    }
    pub fn applied_len(&self) -> usize {
        self.applied.len()
    }
    /// Static level geometry; published once per `Sim`, never changes (a new
    /// map is a new `Sim`).
    pub fn boxes_ptr(&self) -> *const f32 {
        self.boxes.as_ptr()
    }
    pub fn boxes_len(&self) -> usize {
        self.boxes.len()
    }
    /// Pickups (refreshed every step).
    pub fn pickups_ptr(&self) -> *const f32 {
        self.pickups.as_ptr()
    }
    pub fn pickups_len(&self) -> usize {
        self.pickups.len()
    }

    // ---- vision sensor (observation format v5; read-only on the world)
    /// Render one 96x96 observation from `actor`'s eye into the sensor
    /// buffer: plane A (proximity, normal), plane B (flow, flags, object
    /// class), plane C (opponent body and head spots).
    pub fn vision_observe(&mut self, actor: u32) {
        self.sensor.observe(&self.world, actor);
    }
    pub fn vision_ptr(&self) -> *const u8 {
        self.sensor.planes().as_ptr()
    }
    pub fn vision_len(&self) -> usize {
        self.sensor.planes().len()
    }
    /// Zero motion on the next observation (respawn, restore, reset).
    pub fn vision_reset(&mut self) {
        self.sensor.reset();
    }
    pub fn vision_size() -> u32 {
        sim::vision::SENSOR_SIZE as u32
    }

    // ---- tuning
    pub fn tuning_meta() -> String {
        let items: Vec<String> = sim::PARAMS
            .iter()
            .map(|p| {
                format!(
                    "{{\"name\":{},\"default\":{:?},\"min\":{:?},\"max\":{:?},\"step\":{:?},\"category\":{}}}",
                    json_str(p.name),
                    p.default,
                    p.min,
                    p.max,
                    p.step,
                    json_str(p.category)
                )
            })
            .collect();
        format!("[{}]", items.join(","))
    }
    pub fn tuning_json(&self) -> String {
        self.world.tuning().to_json()
    }
    pub fn get_tuning(&self, name: &str) -> f64 {
        self.world.tuning().get(name).unwrap_or(f64::NAN)
    }
    /// Set and log a tuning value; returns the clamped value or NaN.
    pub fn set_tuning(&mut self, name: &str, value: f64) -> f64 {
        let v = self.world.set_tuning(name, value).unwrap_or(f64::NAN);
        self.pack();
        v
    }

    // ---- aim assist for the human actor
    /// Once per tick, after `step`.
    pub fn assist_tick(&mut self, ads: bool) {
        self.assist.tick(&self.world, self.human, ads);
    }
    /// Per frame: [slowdown, correction_x deg/s, correction_y deg/s, has_target, strength].
    pub fn assist_frame(&self, yaw: f64, pitch: f64, stick_mag: f64) -> Vec<f32> {
        let f = self
            .assist
            .frame(&self.world, self.human, yaw, pitch, stick_mag);
        vec![
            f.slowdown as f32,
            f.correction.0 as f32,
            f.correction.1 as f32,
            if self.assist.target.is_some() {
                1.0
            } else {
                0.0
            },
            self.assist.strength as f32,
        ]
    }
    pub fn assist_reset(&mut self) {
        self.assist.reset();
    }

    // ---- snapshots, hashing, developer tools
    pub fn save_snapshot(&mut self) {
        self.snapshot = Some(self.world.snapshot());
    }
    pub fn restore_snapshot(&mut self) -> bool {
        let Some(s) = &self.snapshot else {
            return false;
        };
        self.world.restore(s);
        self.assist.reset();
        self.sensor.reset();
        // Bots are not part of the world snapshot: start them afresh.
        for b in self.bots.iter_mut() {
            b.reset();
        }
        self.pack();
        true
    }
    /// 64-bit state hash as 16 hex digits.
    pub fn state_hash(&self) -> String {
        format!("{:016x}", self.world.state_hash())
    }
    pub fn debug_damage(&mut self, actor: u32, amount: f64) {
        self.world.apply_damage(actor, amount, None);
        self.pack();
    }
    pub fn respawn_dead(&mut self) {
        let dead: Vec<u32> = self
            .world
            .pawns()
            .iter()
            .filter(|p| p.dead)
            .map(|p| p.id)
            .collect();
        self.world.respawn_all();
        for b in self.bots.iter_mut().filter(|b| dead.contains(&b.actor)) {
            b.reset();
        }
        self.pack();
    }
    pub fn set_replay_override(&mut self, on: bool) {
        self.world.set_replay_override(on);
    }
}

impl Sim {
    pub fn world(&self) -> &World {
        &self.world
    }

    fn bot_ref(&self, actor: u32) -> Result<&Bot, JsError> {
        self.bots
            .iter()
            .find(|b| b.actor == actor)
            .ok_or_else(|| JsError::new(&format!("actor {actor} has no bot")))
    }
    fn bot_mut(&mut self, actor: u32) -> Result<&mut Bot, JsError> {
        self.bots
            .iter_mut()
            .find(|b| b.actor == actor)
            .ok_or_else(|| JsError::new(&format!("actor {actor} has no bot")))
    }

    fn build(seed: u64, tuning_json: &str, map: MapSpec, opponent: sim::ControllerSpec) -> Sim {
        let mut tuning = sim::Tuning::default();
        for (k, v) in parse_flat_json(tuning_json) {
            tuning.set(&k, v);
        }
        let world = World::new(WorldConfig {
            seed,
            tuning,
            map,
            opponent,
            ..Default::default()
        });
        let mut s = Sim {
            world,
            pawns: Vec::new(),
            events: Vec::new(),
            applied: Vec::new(),
            boxes: Vec::new(),
            pickups: Vec::new(),
            assist: AimAssist::default(),
            human: 0,
            snapshot: None,
            sensor: VisionSensor::new(),
            bots: Vec::new(),
            commands: Vec::new(),
            assist_buf: Vec::new(),
        };
        s.pack_boxes();
        s.pack();
        s
    }

    fn pack_boxes(&mut self) {
        self.boxes.clear();
        for b in &self.world.level().boxes {
            let kind = match b.kind {
                SurfaceKind::Floor => 0.0,
                SurfaceKind::Wall => 1.0,
                SurfaceKind::Cover => 2.0,
            };
            self.boxes
                .extend_from_slice(&[b.id as f32, kind, b.flags as f32]);
            for v in [b.center, b.half, b.basis.x, b.basis.y, b.basis.z] {
                self.boxes
                    .extend_from_slice(&[v.x as f32, v.y as f32, v.z as f32]);
            }
        }
    }

    fn pack(&mut self) {
        let t = self.world.tuning().clone();
        let tick = self.world.tick();
        self.pawns.clear();
        self.applied.clear();
        for p in self.world.pawns() {
            let b = &p.body;
            let flags = [
                b.state.floor,
                b.state.wall,
                b.state.ceiling,
                p.is_sprinting,
                p.is_sliding,
                p.dead,
                p.is_ads,
                p.is_firing,
                p.weapon.reloading,
                p.is_crouch_sprinting,
            ]
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, &on)| acc | ((on as u32) << i));
            let respawn_in = p
                .respawn_tick
                .map_or(0.0, |r| r.saturating_sub(tick) as f64 * sim::DT);
            let rec = [
                p.prev_position.x,
                p.prev_position.y,
                p.prev_position.z,
                b.position.x,
                b.position.y,
                b.position.z,
                p.prev_yaw,
                p.yaw,
                p.prev_pitch,
                p.pitch,
                p.recoil.0,
                p.recoil.1,
                b.velocity.x,
                b.velocity.y,
                b.velocity.z,
                p.height(),
                p.crouch_amount,
                flags as f64,
                p.movement_state() as u8 as f64,
                p.health,
                p.max_health,
                p.weapon.mag as f64,
                p.weapon.reserve as f64,
                p.weapon.ads_amount,
                p.weapon.bloom,
                p.weapon.spread(&t, p.horizontal_speed(), p.is_on_floor()),
                p.weapon.reload_progress(&t),
                p.kind as u8 as f64,
                p.horizontal_speed(),
                respawn_in,
                p.damage_taken,
                0.0,
            ];
            debug_assert_eq!(rec.len(), PAWN_FIELDS.len());
            self.pawns.extend(rec.iter().map(|&v| v as f32));
        }
        self.pickups.clear();
        for k in self.world.pickups() {
            let half = k.obb().half;
            let respawn_in = k
                .respawn_tick
                .map_or(0.0, |r| r.saturating_sub(tick) as f64 * sim::DT);
            self.pickups.extend(
                [
                    k.id as f64,
                    k.kind as u8 as f64,
                    k.base.x,
                    k.base.y,
                    k.base.z,
                    half.x,
                    half.y,
                    half.z,
                    k.active as u8 as f64,
                    respawn_in,
                ]
                .iter()
                .map(|&v| v as f32),
            );
        }
        for s in self.world.applied_inputs() {
            self.applied.extend_from_slice(&s.to_array());
        }
        self.events.clear();
        for e in self.world.events() {
            let mut r = [0.0f32; EVENT_STRIDE];
            r[1] = e.actor as f32;
            let opt = |o: Option<u32>| o.map_or(-1.0, |v| v as f32);
            match e.kind {
                EventKind::Jumped => r[0] = 1.0,
                EventKind::Landed { impact_speed } => {
                    r[0] = 2.0;
                    r[2] = impact_speed as f32;
                }
                EventKind::SlideStarted => r[0] = 3.0,
                EventKind::Damaged {
                    amount,
                    source,
                    from,
                } => {
                    r[0] = 4.0;
                    r[2] = amount as f32;
                    r[3] = opt(source);
                    if let Some(f) = from {
                        r[4] = 1.0;
                        r[5] = f.x as f32;
                        r[6] = f.y as f32;
                        r[7] = f.z as f32;
                    }
                }
                EventKind::Died { killer } => {
                    r[0] = 5.0;
                    r[2] = opt(killer);
                }
                EventKind::Respawned => r[0] = 6.0,
                EventKind::Fired {
                    from,
                    to,
                    normal,
                    hit_world,
                } => {
                    r[0] = 7.0;
                    for (i, v) in [from, to, normal].iter().enumerate() {
                        r[2 + i * 3] = v.x as f32;
                        r[3 + i * 3] = v.y as f32;
                        r[4 + i * 3] = v.z as f32;
                    }
                    r[11] = hit_world as u8 as f32;
                }
                EventKind::Hit {
                    victim,
                    damage,
                    headshot,
                    killed,
                } => {
                    r[0] = 8.0;
                    r[2] = victim as f32;
                    r[3] = damage as f32;
                    r[4] = headshot as u8 as f32;
                    r[5] = killed as u8 as f32;
                }
                EventKind::DryFire => r[0] = 9.0,
                EventKind::ReloadStarted => r[0] = 10.0,
                EventKind::ReloadFinished => r[0] = 11.0,
                EventKind::PickedUp { pickup, kind } => {
                    r[0] = 12.0;
                    r[2] = pickup as f32;
                    r[3] = kind as u8 as f32;
                }
                EventKind::PickupRespawned { pickup } => {
                    r[0] = 13.0;
                    r[2] = pickup as f32;
                }
                EventKind::TraversalStarted { kind } => {
                    r[0] = 14.0;
                    r[2] = kind as u8 as f32;
                }
                EventKind::Sound { kind, at } => {
                    r[0] = 15.0;
                    r[2] = kind as u8 as f32;
                    r[3] = at.x as f32;
                    r[4] = at.y as f32;
                    r[5] = at.z as f32;
                }
            }
            self.events.extend_from_slice(&r);
        }
    }
}

#[cfg(test)]
mod knob_parser_tests {
    use super::parse_knob_object;

    #[test]
    fn accepts_flat_numeric_objects() {
        assert_eq!(parse_knob_object(" { } ").unwrap(), vec![]);
        assert_eq!(
            parse_knob_object(r#"{"aim_gain": 0.5, "burst_ms":250,"aim_lead":-1.5e-1}"#).unwrap(),
            vec![
                ("aim_gain".into(), 0.5),
                ("burst_ms".into(), 250.0),
                ("aim_lead".into(), -0.15)
            ]
        );
    }

    #[test]
    fn rejects_everything_else() {
        for bad in [
            "",
            "[]",
            r#"{"a": 1,}"#,
            r#"{"a": "1"}"#,
            r#"{"a": true}"#,
            r#"{"a": null}"#,
            r#"{"a": {"b": 1}}"#,
            r#"{"a": [1]}"#,
            r#"{"a": 1, "b": "x,y"}"#,
            r#"{"a": 01}"#,
            r#"{"a": 1.}"#,
            r#"{"a": .5}"#,
            r#"{"a": +1}"#,
            r#"{"a\"b": 1}"#,
            r#"{a: 1}"#,
            r#"{"a": 1} x"#,
            r#"{"a" 1}"#,
            r#"{"a": NaN}"#,
        ] {
            assert!(parse_knob_object(bad).is_err(), "accepted {bad:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_consistent() {
        let s = Sim::new(1);
        assert_eq!(s.pawns_len(), 6 * PAWN_FIELDS.len());
        assert_eq!(s.boxes_len(), 20 * BOX_FIELDS.len());
        let l = Sim::layout();
        assert!(l.starts_with("{\"version\":2"));
        assert_eq!(s.pickups_len(), 3 * PICKUP_FIELDS.len());
        assert!(l.contains("\"fired\""));
    }

    #[test]
    fn tuning_json_round_trips_as_starting_config() {
        let mut a = Sim::new(1);
        a.set_tuning("jump_height", 1.35);
        let b = Sim::with_tuning(1, &a.tuning_json());
        assert_eq!(b.get_tuning("jump_height"), 1.35);
        assert_eq!(b.world().tuning(), a.world().tuning());
    }

    #[test]
    fn with_map_builds_generated_worlds() {
        let s = Sim::with_map(
            3,
            "{}",
            r#"{"kind":"generated","map_seed":"18446744073709551615","side":"B"}"#,
        )
        .ok()
        .unwrap();
        assert_eq!(s.actor_count(), 2);
        let info = s.level_info();
        assert!(
            info.contains(r#""level_id":"gen_v3:standard:ffffffffffffffff""#),
            "{info}"
        );
        assert!(
            info.contains(r#""map_seed":"18446744073709551615","side":"B""#),
            "{info}"
        );
        let training = Sim::with_map(
            3,
            "{}",
            r#"{"kind":"generated","map_seed":"42","side":"A","profile":"training","pair_mode":"any"}"#,
        )
        .ok()
        .unwrap();
        let info = training.level_info();
        assert!(info.contains("gen_v3:training:000000000000002a"));
        assert!(info.contains(r#""pair_mode":"any""#));
        let m = sim::mapgen::generate(u64::MAX);
        assert_eq!(s.boxes_len(), m.boxes.len() * BOX_FIELDS.len());
        let a = Sim::with_map(1, "{}", r#"{"kind":"arena"}"#).ok().unwrap();
        assert_eq!(a.actor_count(), 6);
        assert!(a.level_info().contains(r#""level_id":"arena_v1""#));
        assert!(parse_map_json(r#"{"kind":"nope"}"#).is_err());
        assert_eq!(
            parse_map_json(r#"{"kind": "generated", "map_seed": "0x10", "side": "A"}"#),
            Ok(MapSpec::Generated {
                profile: Default::default(),
                pair_mode: Default::default(),
                map_seed: 16,
                player_side: sim::Side::A
            })
        );
    }

    #[test]
    fn step_packs_events_and_inputs() {
        let mut s = Sim::new(1);
        let mut c = vec![0.0f32; 60];
        c[6] = 1.0; // player jump
        for _ in 0..10 {
            s.step(&c, &[]);
        }
        assert_eq!(s.applied_len(), 60);
        assert_eq!(s.tick(), 10);
    }
}
