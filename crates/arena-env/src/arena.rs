//! One world of a [`crate::VecEnv`]: its matches (episodes), bots, rewards,
//! statistics and optional recording.

use crate::config::{ActorSpec, EnvConfig, RewardWeights};
use serde_json::{json, Value};
use sim::bot::{
    step_world, Bot, BotConfig, PolicySource, DECISION_EVERY, LOGITS_SIZE, STATE_SIZE, VISION_SIZE,
};
use sim::scenario::{Kind, Setup};

use sim::{ControllerSpec, EventKind, MapSpec, Side, Tuning, World, WorldConfig, INPUT_FLOATS};
use std::collections::HashSet;

/// Per-actor episode statistics (also the training log's raw numbers).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct ActorStats {
    pub distance_moved: f64,
    pub moving_share: f64,
    pub sprinting_share: f64,
    pub crouching_share: f64,
    pub sliding_share: f64,
    pub jumps: u32,
    pub visible_seconds: f64,
    pub mean_engagement_distance: f64,
    pub accuracy: f64,
    pub time_to_first_hit: Option<f64>,
    pub policy: String,
    pub knobs: Option<std::collections::BTreeMap<String, f64>>,
    pub base_return: f64,
    pub shaping_return: f64,
    pub no_target_shots: u32,
    pub cells_explored: u32,
    pub reward: f64,
    pub kills: u32,
    pub deaths: u32,
    pub damage_dealt: f64,
    pub damage_taken: f64,
    pub shots: u32,
    pub hits: u32,
    pub headshots: u32,
    pub pickups: u32,
    pub visible_ticks: u64,
    pub alive_ticks: u64,
    pub decisions: u64,
}

/// A finished episode, for the trainer's log.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EpisodeSummary {
    pub scenario: String,
    pub scenario_kind: Kind,
    pub placement_miss: bool,
    pub success: bool,
    pub goals_reached: u32,
    pub shortest_path: Option<f64>,
    pub time_to_goal: Option<f64>,
    pub dummy_kills: u32,
    pub time_to_first_hit: Option<f64>,
    pub episode_id: u64,
    /// Actor 1's assignment (the opponent slot); see `assignment_ids`.
    pub assignment_id: u64,
    /// Assignment per actor slot, as queued for this episode (0 = none).
    pub assignment_ids: Vec<u64>,
    pub elapsed_ticks: u64,
    pub winner: i32,
    pub world: usize,
    pub episode: u64,
    pub world_seed: u64,
    pub map: Value,
    pub requested_band: Option<&'static str>,
    pub size_miss: bool,
    pub level_id: String,
    pub side: String,
    pub ticks: u64,
    /// Each actor's policy source and temperature in this episode.
    pub policies: Vec<crate::config::ActorSpec>,
    pub actors: Vec<ActorStats>,
}

/// What one slot (actor) reports after a step. Mirrors the output arrays.
pub struct SlotOut<'a> {
    pub vision: &'a mut [f32],
    pub state: &'a mut [f32],
    pub valid: &'a mut u8,
    pub first: &'a mut u8,
    pub reward: &'a mut f32,
    pub done: &'a mut u8,
    pub acted: &'a mut u8,
    pub act_move: &'a mut [f32],
    pub act_look: &'a mut [i32],
    pub act_marker: &'a mut u8,
    pub act_buttons: &'a mut [u8],
    pub diag: &'a mut [f32],
}

/// Floats of diagnostics per slot: the nearest opponent's chest relative to
/// the actor's eye in its yaw frame (right, up, forward; metres) and 1 if
/// that opponent is alive. Never a policy input (docs/archive/bot-plan.md, "Memory").
pub const DIAG_SIZE: usize = 4;

/// splitmix64: derives independent episode seeds from the root seed.
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform in [0, 1) from a seed.
fn unit(seed: u64) -> f64 {
    (mix(seed) >> 11) as f64 / (1u64 << 53) as f64
}

pub struct Arena {
    pub index: usize,
    config: EnvConfig,
    scenario: Option<usize>,
    setup: Setup,
    weights: RewardWeights,
    goals: u32,
    shortest_path: Option<f64>,
    time_to_goal: Option<f64>,
    kill_limit: u32,
    low_health: [f64; 2],
    visible: Vec<bool>,
    visited: Vec<HashSet<(i32, i32, i32)>>,
    requested_band: Option<&'static str>,
    size_miss: bool,
    match_ticks: u64,
    episode: u64,
    /// Assignment per actor slot for the running episode (0 = none).
    pub assignment_ids: Vec<u64>,
    next_assignment_ids: Vec<u64>,
    world: World,
    bots: Vec<Bot>,
    map: MapSpec,
    world_seed: u64,
    commands: Vec<f32>,
    /// Reward accumulated per actor since its last valid observation.
    pending_reward: Vec<f64>,
    stats: Vec<ActorStats>,
    /// Record the next episode (with this metadata merged under `training`).
    record_next: Option<Value>,
    recording: Option<Recorder>,
    pub finished: Vec<EpisodeSummary>,
    pub recordings: Vec<(usize, u64, String)>,
}

struct Recorder {
    meta: Value,
    commands: Vec<Vec<f32>>,
    markers: Vec<Value>,
    hashes: Vec<String>,
}

fn effective_knobs(b: &Bot) -> Option<std::collections::BTreeMap<String, f64>> {
    b.scripted_knobs().map(|k| {
        k.values()
            .into_iter()
            .map(|(key, v)| (key.to_owned(), v))
            .collect()
    })
}

impl Arena {
    pub fn new(index: usize, config: &EnvConfig) -> Arena {
        let mut a = Arena {
            index,
            config: config.clone(),
            scenario: None,
            setup: Setup::default(),
            weights: config.reward.clone(),
            goals: 0,
            shortest_path: None,
            time_to_goal: None,
            kill_limit: config.kill_limit,
            low_health: [0.; 2],
            visible: vec![false; config.actors.len()],
            visited: vec![HashSet::new(); config.actors.len()],
            requested_band: None,
            size_miss: false,
            match_ticks: config.match_ticks(),
            episode: 0,
            assignment_ids: vec![0; config.actors.len()],
            next_assignment_ids: vec![0; config.actors.len()],
            world: World::new(WorldConfig::default()),
            bots: Vec::new(),
            map: MapSpec::Arena,
            world_seed: 0,
            commands: Vec::new(),
            pending_reward: vec![0.0; config.actors.len()],
            stats: Vec::new(),
            record_next: None,
            recording: None,
            finished: Vec::new(),
            recordings: Vec::new(),
        };
        a.begin_episode();
        a
    }

    pub(crate) fn set_reward_weights(&mut self, weights: &RewardWeights) {
        self.config.reward = weights.clone();
        self.weights = self.effective_reward();
    }
    fn effective_reward(&self) -> RewardWeights {
        self.scenario.map_or_else(
            || self.config.reward.clone(),
            |i| {
                self.config.scenarios[i]
                    .weights(&self.config.reward)
                    .expect("validated")
            },
        )
    }
    pub fn scenario_id(&self) -> &str {
        self.scenario
            .map_or("match", |i| self.config.scenarios[i].id.as_str())
    }
    pub(crate) fn set_scenarios(&mut self, scenarios: &[crate::Scenario]) {
        self.config.scenarios.clone_from_slice(scenarios);
    }
    fn draw_scenario(&self) -> Option<usize> {
        let scenarios = &self.config.scenarios;
        if scenarios.is_empty() {
            return None;
        }
        let max = scenarios.iter().map(|s| s.weight).fold(0., f64::max);
        let total = scenarios.iter().map(|s| s.weight / max).sum::<f64>();
        let mut draw = unit(self.episode_seed(5)) * total;
        let mut last = None;
        for (i, s) in scenarios.iter().enumerate() {
            if s.weight > 0. {
                last = Some(i);
                draw -= s.weight / max;
                if draw < 0. {
                    break;
                }
            }
        }
        last
    }

    pub fn actors(&self) -> usize {
        self.config.actors.len()
    }
    pub fn world(&self) -> &World {
        &self.world
    }
    pub fn episode(&self) -> u64 {
        self.episode
    }
    pub fn bots(&self) -> &[Bot] {
        &self.bots
    }

    /// Record the next episode this world starts.
    pub fn record_next(&mut self, meta: Value) {
        self.record_next = Some(meta);
    }

    /// Change actor `actor`'s policy from the next episode on.
    pub fn set_policy(&mut self, actor: usize, policy: PolicySource, temperature: f64) {
        self.queue(
            actor,
            ActorSpec {
                policy: policy.name().into(),
                temperature,
                knobs: None,
                jitter: 0.0,
            },
            None,
        );
    }

    /// Actor 1's assignment (the opponent slot), as the league reads it.
    pub fn assignment_id(&self) -> u64 {
        self.assignment_ids.get(1).copied().unwrap_or(0)
    }

    pub(crate) fn queue(&mut self, actor: usize, spec: ActorSpec, assignment_id: Option<u64>) {
        self.config.actors[actor] = spec;
        self.next_assignment_ids[actor] = assignment_id.unwrap_or(0);
    }

    /// Seeds of episode `episode` of this world.
    fn episode_seed(&self, salt: u64) -> u64 {
        mix(mix(mix(self.config.seed) ^ self.index as u64) ^ self.episode) ^ mix(salt)
    }

    fn draw_map(&self, profile: sim::MapProfile) -> (u64, Option<&'static str>, bool) {
        if let Some(seed) = self.config.map.seed {
            return (seed, None, false);
        }
        let weights = if self.setup.kind == Kind::Match {
            self.config.map.size_weights
        } else {
            self.setup
                .params
                .size_weights
                .unwrap_or(self.config.map.size_weights)
        };
        let scale = weights.into_iter().fold(0.0, f64::max);
        let [small, medium, large] = weights.map(|w| w / scale);
        let draw = unit(self.episode_seed(4)) * (small + medium + large);
        let band = if draw < small {
            "small"
        } else if draw < small + medium {
            "medium"
        } else {
            "large"
        };
        let first = self.episode_seed(2);
        // Standard cannot reach the small band. Keep the first unmodified
        // seed on a miss, including when the generator exhausts our budget.
        if band != "small" || sim::mapgen::MapGenParams::for_profile(profile).size_min < 36.0 {
            let mut seed = first;
            for _ in 0..32 {
                let map = sim::mapgen::generate_profile(seed, profile);
                let side = map.width.min(map.depth);
                let actual = if side < 36.0 {
                    "small"
                } else if side < 52.0 {
                    "medium"
                } else {
                    "large"
                };
                if actual == band {
                    return (seed, Some(band), false);
                }
                seed = mix(seed);
            }
        }
        (first, Some(band), true)
    }

    fn begin_episode(&mut self) {
        self.assignment_ids.clone_from(&self.next_assignment_ids);
        self.scenario = self.draw_scenario();
        self.setup = self
            .scenario
            .map(|i| self.config.scenarios[i].setup())
            .unwrap_or_default();
        self.weights = self.effective_reward();
        self.goals = 0;
        self.time_to_goal = None;
        let kind = self.setup.kind;
        let c = &self.config;
        self.match_ticks = if kind == Kind::Match {
            c.match_ticks()
        } else {
            (self.setup.params.seconds * sim::TICK_RATE as f64).ceil() as u64
        };
        self.kill_limit = match kind {
            Kind::Match => c.kill_limit,
            Kind::Chase | Kind::Dummy | Kind::Bot => self.setup.params.kills,
            _ => 0,
        };
        // Below 2^53 so the recording's JSON seed is exact in JavaScript too.
        self.world_seed = self.episode_seed(1) & ((1 << 53) - 1);
        let profile = if kind == Kind::Match {
            sim::MapProfile::from_name(&c.map.profile).expect("validated")
        } else {
            sim::MapProfile::Training
        };
        let (map_seed, band, miss) = if self.setup.room() {
            (0, None, false)
        } else {
            self.draw_map(profile)
        };
        self.requested_band = band;
        self.size_miss = miss;
        let side = match c.map.side.as_str() {
            "A" => Side::A,
            "B" => Side::B,
            _ if unit(self.episode_seed(3)) < 0.5 => Side::A,
            _ => Side::B,
        };
        self.map = if self.setup.room() {
            MapSpec::Arena
        } else {
            MapSpec::Generated {
                profile,
                pair_mode: sim::PairMode::from_name(&c.map.pair_mode).expect("validated"),
                map_seed,
                player_side: side,
            }
        };
        let mut tuning = Tuning::default();
        for (k, v) in &c.tuning {
            tuning.set(k, *v);
        }
        if c.jitter.fraction > 0.0 {
            for (i, name) in c.jitter.params.iter().enumerate() {
                let f =
                    1.0 + c.jitter.fraction * (2.0 * unit(self.episode_seed(100 + i as u64)) - 1.0);
                let v = tuning.get(name).expect("validated");
                tuning.set(name, v * f);
            }
        }
        self.world = World::try_new(WorldConfig {
            seed: self.world_seed,
            tuning,
            map: self.map,
            opponent: ControllerSpec::External,
            ..Default::default()
        })
        .unwrap_or_else(|e| panic!("map seed {map_seed:#x}: {e}"));
        self.world
            .configure_scenario(&self.setup)
            .expect("validated scenario");
        self.shortest_path = self.world.goal_distance();
        let n = self.world.pawns().len();
        let mut actors = c.actors.clone();
        match kind {
            Kind::Match => {}
            Kind::Bot => actors[1] = c.scenarios[self.scenario.unwrap()].bot(),
            _ => actors.truncate(1),
        }
        self.bots = actors
            .iter()
            .enumerate()
            .map(|(a, spec)| {
                let policy = spec.source().expect("validated");
                let temperature = spec.temperature;
                let mut bot = Bot::new(
                    self.world_seed,
                    a as u32,
                    BotConfig {
                        policy,
                        temperature,
                        reaction_delay: 0,
                        inertia: c.inertia,
                        perception_delay: c.perception_delay,
                        ..Default::default()
                    },
                );
                if let Some(mut knobs) = spec.scripted().expect("validated") {
                    if spec.jitter > 0.0 {
                        let sim::bot::PolicySource::Scripted(preset) = policy else {
                            unreachable!("scripted knobs need a scripted policy")
                        };
                        let mut rng = sim::rng::Rng::from_state(self.episode_seed(10 + a as u64));
                        knobs = knobs.jitter(preset, &mut rng, spec.jitter);
                    }
                    bot.set_scripted_knobs(knobs);
                }
                bot
            })
            .collect();
        for (i, p) in self.world.pawns().iter().enumerate() {
            self.low_health[i] = p.health;
        }
        self.visible.fill(false);
        self.visited.iter_mut().for_each(HashSet::clear);
        self.commands = vec![0.0; n * INPUT_FLOATS];
        self.pending_reward.iter_mut().for_each(|r| *r = 0.0);
        self.stats = vec![ActorStats::default(); 2];
        self.recording = self.record_next.take().map(|meta| Recorder {
            meta,
            commands: Vec::new(),
            markers: vec![],
            hashes: Vec::new(),
        });
    }

    fn reward_tick(&mut self) {
        let w = &self.weights;
        let n = self.stats.len();
        // Two-actor arrays below; config validation enforces two actors.
        assert_eq!(n, 2, "reward_tick assumes two actors");
        let mut r = [0.0; 2];
        let mut shaping = [0.0; 2];
        for (a, s) in self.stats.iter_mut().enumerate() {
            s.visible_ticks += self.visible[a] as u64;
            if self.visible[a] {
                s.mean_engagement_distance += (self.world.pawn(a as u32).position()
                    - self.world.pawn(1 - a as u32).position())
                .length();
            }
        }
        for e in self.world.events() {
            let a = e.actor as usize;
            if a >= n {
                continue;
            }
            let s = &mut self.stats[a];
            match e.kind {
                EventKind::Hit {
                    victim,
                    damage,
                    headshot,
                    killed,
                } if victim != e.actor => {
                    s.hits += 1;
                    s.time_to_first_hit
                        .get_or_insert(self.world.tick() as f64 * sim::DT);
                    s.damage_dealt += damage;
                    let credit = new_damage(
                        &mut self.low_health[victim as usize],
                        self.world.pawn(victim).health,
                        damage,
                    );
                    r[a] += w.hit + w.damage_dealt * credit;
                    if headshot {
                        s.headshots += 1;
                        r[a] += w.headshot;
                    }
                    if killed {
                        s.kills += 1;
                        r[a] += w.kill;
                    }
                }
                EventKind::Damaged { amount, .. } => {
                    s.damage_taken += amount;
                    r[a] += w.damage_taken * amount;
                }
                EventKind::Died { .. } => {
                    s.deaths += 1;
                    self.visible[a] = false;
                    r[a] += w.death;
                }
                EventKind::Jumped => s.jumps += 1,
                EventKind::Fired { .. } => {
                    s.shots += 1;
                    if !self.visible[a] {
                        s.no_target_shots += 1;
                        shaping[a] += w.no_target_shot;
                    }
                    r[a] += w.shot;
                }
                EventKind::Respawned => {
                    self.low_health[a] = self.world.pawn(e.actor).max_health;
                    self.visited[a].clear();
                    self.visible[a] = false;
                }
                EventKind::PickedUp { .. } => {
                    s.pickups += 1;
                    r[a] += w.pickup;
                }
                _ => {}
            }
        }
        if matches!(self.setup.kind, Kind::MoveGoal | Kind::NavigateGoal) {
            let count = self.world.goals_reached();
            r[0] += w.goal_reached * (count - self.goals) as f64;
            shaping[0] += w.goal_approach * self.world.goal_progress();
            if count > self.goals {
                self.time_to_goal
                    .get_or_insert(self.world.tick() as f64 * sim::DT);
            }
            self.goals = count;
        }
        for (a, ra) in r.iter_mut().enumerate().take(self.world.pawns().len()) {
            if !self.world.pawn(a as u32).dead {
                let pawn = self.world.pawn(a as u32);
                let p = pawn.position();
                let d = (p - pawn.prev_position).horizontal().length();
                let s = &mut self.stats[a];
                s.distance_moved += d;
                s.moving_share += (d > 0.1 * sim::DT) as u8 as f64;
                s.sprinting_share += pawn.is_sprinting as u8 as f64;
                s.crouching_share += (pawn.crouch_amount >= 0.5) as u8 as f64;
                s.sliding_share += pawn.is_sliding as u8 as f64;
                let d = self.config.explore_cell;
                let cell = (
                    (p.x / d).floor() as i32,
                    (p.z / d).floor() as i32,
                    (p.y / 1.5).floor() as i32,
                );
                if self.visited[a].insert(cell) {
                    self.stats[a].cells_explored += 1;
                    shaping[a] += w.explore;
                }
                self.stats[a].alive_ticks += 1;
                *ra += w.alive * sim::DT;
            }
            self.stats[a].base_return += *ra;
            self.stats[a].shaping_return += shaping[a];
            *ra += shaping[a];
            self.stats[a].reward += *ra;
            self.pending_reward[a] += *ra;
        }
    }

    /// Submit the logits of external actors that were waiting, run one
    /// decision period (three ticks), roll over to a new episode when the
    /// match ends, and capture. `logits`: `LOGITS_SIZE` floats per actor
    /// (rows of actors that are not waiting are ignored).
    pub fn step(&mut self, logits: &[f32], out: &mut [SlotOut]) {
        let n = self.actors();
        for (a, o) in out.iter_mut().enumerate().take(n) {
            *o.acted = 0;
            let Some(b) = self.bots.get_mut(a) else {
                continue;
            };
            if b.config.policy != PolicySource::External {
                continue;
            }
            if let Some(t) = b.awaiting() {
                if b.submit(t, &logits[a * LOGITS_SIZE..(a + 1) * LOGITS_SIZE]) {
                    let s = b.last_action().expect("accepted");
                    *o.acted = 1;
                    o.act_move[0] = s.move_raw[0] as f32;
                    o.act_move[1] = s.move_raw[1] as f32;
                    *o.act_marker = s.marker;
                    o.act_look[0] = s.look_bins[0] as i32;
                    o.act_look[1] = s.look_bins[1] as i32;
                    for (k, &p) in s.buttons.iter().enumerate() {
                        o.act_buttons[k] = p as u8;
                    }
                }
            }
        }
        let mut done = false;
        for k in 0..DECISION_EVERY {
            if k > 0 {
                for b in self.bots.iter_mut() {
                    b.capture(&self.world);
                }
            }
            if k == 0 {
                if let Some(r) = &mut self.recording {
                    r.markers.push(Value::Array(self.bots.iter().map(|b|json!({"points":b.marker_points(),"uncertainty":10.*b.state()[65],"checked":b.state()[63]>0.,"action":b.last_action().map(|a|a.marker)})).collect()));
                }
            }
            self.commands.fill(0.0);
            step_world(&mut self.world, &mut self.bots, &mut self.commands);
            self.reward_tick();
            if let Some(r) = &mut self.recording {
                if matches!(self.setup.kind, Kind::Dummy | Kind::Chase) {
                    self.commands[INPUT_FLOATS..]
                        .copy_from_slice(&self.world.applied_inputs()[1].to_array());
                }
                r.commands.push(self.commands.clone());
                r.hashes.push(format!("{:016x}", self.world.state_hash()));
            }
            if (self.match_ticks > 0 && self.world.tick() >= self.match_ticks)
                || self.goals >= self.setup.params.goals
                || (self.kill_limit > 0 && self.stats.iter().any(|s| s.kills >= self.kill_limit))
            {
                done = true;
                break;
            }
        }
        // Rewards left over at the end of a match are delivered with `done`.
        let final_rewards: Vec<f64> = if done {
            let winner = match self.stats[0].kills.cmp(&self.stats[1].kills) {
                std::cmp::Ordering::Equal => -1,
                std::cmp::Ordering::Greater => 0,
                std::cmp::Ordering::Less => 1,
            };
            if winner >= 0 {
                for (a, s) in self.stats.iter_mut().enumerate() {
                    let bonus = if a as i32 == winner {
                        self.weights.win
                    } else {
                        -self.weights.win
                    };
                    s.base_return += bonus;
                    s.reward += bonus;
                    self.pending_reward[a] += bonus;
                }
            }
            let r = self.pending_reward.clone();
            self.finish_episode(winner);
            r
        } else {
            vec![0.0; n]
        };
        self.capture(out, done, &final_rewards);
    }

    /// Capture every bot at the current (decision) tick and write the outputs.
    pub fn capture(&mut self, out: &mut [SlotOut], done: bool, final_rewards: &[f64]) {
        let n = self.actors();
        for a in 0..n {
            let o = &mut out[a];
            *o.done = done as u8;
            if a >= self.bots.len() {
                *o.valid = 0;
                *o.first = 0;
                *o.reward = if done { final_rewards[a] as f32 } else { 0. };
                o.diag.fill(0.);
                continue;
            }
            let captured = self.bots[a].capture(&self.world);
            let external = self.bots[a].config.policy == PolicySource::External;
            let valid = captured && external;
            *o.valid = valid as u8;
            let b = &self.bots[a];
            self.visible[a] = captured && b.opponent_on_screen();
            *o.first = (valid && b.first_of_life()) as u8;
            let mut reward = if done { final_rewards[a] } else { 0.0 };
            if valid {
                reward += self.pending_reward[a];
                self.pending_reward[a] = 0.0;
                o.vision.copy_from_slice(b.vision());
                o.state.copy_from_slice(b.state());
            }
            *o.reward = reward as f32;
            self.diag(a, o.diag);
        }
    }

    fn diag(&self, a: usize, out: &mut [f32]) {
        let me = self.world.pawn(a as u32);
        let eye = me.eye_position();
        let (right, fwd) = sim::bot::senses::yaw_axes(me.yaw);
        let mut best: Option<(f64, [f32; DIAG_SIZE])> = None;
        for p in self.world.pawns() {
            if p.id == a as u32 {
                continue;
            }
            let chest = p.position() + sim::Vec3::new(0.0, 0.68 * p.height(), 0.0);
            let d = chest - eye;
            let dist = d.length();
            if best.is_none_or(|(b, _)| dist < b) {
                best = Some((
                    dist,
                    [
                        d.dot(right) as f32,
                        d.y as f32,
                        d.dot(fwd) as f32,
                        (!p.dead) as u8 as f32,
                    ],
                ));
            }
        }
        out.copy_from_slice(&best.map_or([0.0; DIAG_SIZE], |b| b.1));
    }

    fn finish_episode(&mut self, winner: i32) {
        let level_id = self.world.level().id.clone();
        let side = match self.map {
            MapSpec::Generated { player_side, .. } => format!("{player_side:?}"),
            MapSpec::Arena => "room".into(),
        };
        for (s, b) in self.stats.iter_mut().zip(&self.bots) {
            s.decisions = b.decisions();
            s.policy = b.config.policy.name().into();
            s.knobs = effective_knobs(b);
        }
        if self.bots.len() == 1 {
            self.stats[1].policy = if self.setup.kind == Kind::Dummy {
                "dummy"
            } else if self.setup.kind == Kind::Chase {
                "route"
            } else {
                "inactive"
            }
            .into();
        }
        for s in &mut self.stats {
            let ticks = self.world.tick() as f64;
            s.accuracy = s.hits as f64 / s.shots.max(1) as f64;
            s.mean_engagement_distance /= s.visible_ticks.max(1) as f64;
            s.visible_seconds = s.visible_ticks as f64 * sim::DT;
            s.moving_share /= ticks;
            s.sprinting_share /= ticks;
            s.crouching_share /= ticks;
            s.sliding_share /= ticks;
        }
        self.finished.push(EpisodeSummary {
            scenario: self.scenario_id().into(),
            scenario_kind: self.setup.kind,
            goals_reached: self.goals,
            shortest_path: self.shortest_path,
            time_to_goal: self.time_to_goal,
            placement_miss: self.world.placement_miss(),
            dummy_kills: if self.setup.kind == Kind::Dummy {
                self.stats[0].kills
            } else {
                0
            },
            time_to_first_hit: self.stats[0].time_to_first_hit,
            success: match self.setup.kind {
                Kind::MoveGoal | Kind::NavigateGoal => self.goals >= self.setup.params.goals,
                Kind::Chase | Kind::Dummy | Kind::Bot => self.stats[0].kills >= self.kill_limit,
                Kind::Explore => true,
                Kind::Match => winner == 0,
            },
            episode_id: self.episode,
            assignment_id: self.assignment_id(),
            assignment_ids: self.assignment_ids.clone(),
            elapsed_ticks: self.world.tick(),
            winner,
            map: serde_json::from_str(&self.map.to_json()).unwrap(),
            requested_band: self.requested_band,
            size_miss: self.size_miss,
            world: self.index,
            episode: self.episode,
            world_seed: self.world_seed,
            level_id,
            side,
            ticks: self.world.tick(),
            policies: self
                .stats
                .iter()
                .enumerate()
                .map(|(i, s)| crate::config::ActorSpec {
                    knobs: s.knobs.clone(),
                    jitter: 0.0,
                    policy: s.policy.clone(),
                    temperature: self.bots.get(i).map_or(0., |b| b.config.temperature),
                })
                .collect(),
            actors: self.stats.clone(),
        });
        if let Some(r) = self.recording.take() {
            let text = self.recording_json(r, winner);
            self.recordings.push((self.index, self.episode, text));
        }
        self.episode += 1;
        self.begin_episode();
    }

    /// An `fps-recording-v1` file of the finished episode: every actor's
    /// command per tick, so the client and `replay verify` replay it with
    /// no policy. In-sim bots are listed under `bots` (verify re-runs them);
    /// `agents` lists every actor's policy source.
    fn recording_json(&self, r: Recorder, winner: i32) -> String {
        let ticks = r.commands.len();
        let agents: Vec<Value> = self.stats.iter().take(self.world.pawns().len()).enumerate()
            .map(|(a,s)| json!({"actor": a, "policy": s.policy, "inertia":self.config.inertia,"perception_delay":self.config.perception_delay,"temperature": self.bots.get(a).map_or(0.,|b|b.config.temperature)}))
            .collect();
        let bots: Vec<Value> = self
            .bots
            .iter()
            .filter(|b| b.config.policy != PolicySource::External)
            .map(|b| {
                json!({"actor": b.actor, "policy": b.config.policy.name(), "temperature": b.config.temperature, "reaction_ticks": b.config.reaction_delay,"inertia":b.config.inertia,"perception_delay":b.config.perception_delay,"knobs":effective_knobs(b)})
            })
            .collect();
        let v = json!({
            "format": "fps-recording-v1",
            "scenario": self.scenario_id(), "scenario_setup":self.setup,
            "sim_version": sim::SIM_VERSION,
            "mapgen_version": sim::MAPGEN_VERSION,
            "policy_contract": sim::bot::POLICY_CONTRACT,
            "level_id": self.world.level().id,
            "map": serde_json::from_str::<Value>(&self.map.to_json()).unwrap(),
            "opponent": ControllerSpec::External.name(),
            "bots": bots,
            "agents": agents,
            "seed": self.world_seed,
            "actors": self.world.pawns().len(),
            "tuning": serde_json::from_str::<Value>(&self.world.tuning().to_json()).unwrap(),
            "commands": r.commands,
            "assist": vec![[0.0f32; 2]; ticks],
            "markers":r.markers,"hashes": r.hashes,
            "episode": {
                "world": self.index, "episode": self.episode, "episode_id": self.episode,
                "assignment_id": self.assignment_id(), "assignment_ids": self.assignment_ids,
                "elapsed_ticks": ticks,
                "winner": winner, "stats": self.stats,"scenario":self.scenario_id()
            },
            "training": r.meta,
        });
        v.to_string()
    }
}

/// Sizes of one slot's outputs (floats or elements).
pub const SLOT_VISION: usize = VISION_SIZE;
pub const SLOT_STATE: usize = STATE_SIZE;

fn new_damage(low: &mut f64, health: f64, damage: f64) -> f64 {
    let credit = (*low - health).max(0.).min(damage);
    *low = low.min(health);
    credit
}
#[test]
fn restored_health_has_no_damage_credit() {
    let mut low = 40.;
    assert_eq!(new_damage(&mut low, 20., 20.), 20.);
    assert_eq!(new_damage(&mut low, 20., 20.), 0.);
    assert_eq!(new_damage(&mut low, 10., 20.), 10.);
    assert_eq!(new_damage(&mut low, 0., 40.), 10.);
}
