//! One bot actor: its sensor, senses, sampler and decision schedule.
//!
//! Per tick, with `t = world.tick()` the tick about to be simulated:
//!
//! 1. `capture(world)`: on ticks where `t % 3 == 0` and the pawn is alive,
//!    render the observation and build the state vector. Scripted and random
//!    policies decide immediately; a `PolicySource::External` bot waits for
//!    `submit(t, logits)` from its model.
//! 2. `command(t)`: the newest decision scheduled at or before `t`
//!    (scheduled for capture tick + 1 + reaction delay), held until a newer
//!    one; braking once it is `STALE_TICKS` past its start.
//! 3. `World::step` with that command, then `after_step(world)`: hearing and
//!    damage, and a full reset when the pawn respawns.
//!
//! [`step_world`] does 2–3 for every bot in a world.

use super::action::{sample, Sampled};
use super::brain::ScriptedBrain;
use super::features::{build_state, decode_vision, PrevObs};
use super::policy::random_logits;
use super::preset::TAG;
use super::senses::Senses;
use super::{motor::Motor, perception::History};
use super::{ScriptedKnobs, ScriptedPreset};
use super::{DECISION_EVERY, LOGITS_SIZE, STALE_TICKS, STATE_SIZE, VISION_SIZE};
use crate::input::INPUT_FLOATS;
use crate::math::{wrapf, PI};
use crate::rng::{Rng, StreamKind};
use crate::vision::VisionSensor;
use crate::world::{EventKind, World};

/// Where a bot's logits come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicySource {
    Scripted(ScriptedPreset),
    Random,
    /// A model outside the sim (trainer or ONNX runtime) answers each capture
    /// through `Bot::submit`.
    External,
}

impl PolicySource {
    pub fn name(self) -> &'static str {
        match self {
            PolicySource::Scripted(ScriptedPreset::Classic) => "scripted:classic",
            PolicySource::Scripted(ScriptedPreset::Hesitant) => "scripted:hesitant",
            PolicySource::Scripted(ScriptedPreset::Overcorrector) => "scripted:overcorrector",
            PolicySource::Scripted(ScriptedPreset::Tagger) => "scripted:tagger",
            PolicySource::Scripted(ScriptedPreset::Camper) => "scripted:camper",
            PolicySource::Scripted(ScriptedPreset::Parkour) => "scripted:parkour",
            PolicySource::Random => "random",
            PolicySource::External => "external",
        }
    }
    pub fn from_name(s: &str) -> Option<PolicySource> {
        Some(match s {
            "scripted" => PolicySource::Scripted(ScriptedPreset::Classic),
            "random" => PolicySource::Random,
            "external" => PolicySource::External,
            _ => {
                let label = s.strip_prefix("scripted:")?;
                PolicySource::Scripted(
                    ScriptedPreset::ALL
                        .into_iter()
                        .find(|p| p.label() == label)?,
                )
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BotConfig {
    pub policy: PolicySource,
    /// Sampling temperature; 0 = always the most likely action.
    pub temperature: f64,
    /// Extra ticks before a decision applies (a difficulty handicap, never
    /// used in training).
    pub reaction_delay: u64,
    pub inertia: bool,
    pub perception_delay: bool,
    /// Shortest and longest perception delay, in captures of 50 ms. At most 4.
    pub delay_captures: [u8; 2],
}

/// Default `BotConfig::delay_captures`: 100 to 200 ms. Used only when
/// `perception_delay` is on, which it isn't by default.
pub const DELAY_CAPTURES: [u8; 2] = [2, 4];

impl Default for BotConfig {
    fn default() -> Self {
        BotConfig {
            policy: PolicySource::Scripted(ScriptedPreset::Classic),
            temperature: 0.0,
            reaction_delay: 0,
            inertia: true,
            perception_delay: false,
            delay_captures: DELAY_CAPTURES,
        }
    }
}

/// Index of the fire button in a command.
const FIRE: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Decision {
    /// Capture tick it answers.
    capture: u64,
    /// First tick it applies on.
    start: u64,
    command: [f32; INPUT_FLOATS],
}

/// One bot-driven actor. Its world controller must be `External`.
#[derive(Clone)]
pub struct Bot {
    pub actor: u32,
    pub config: BotConfig,
    sensor: VisionSensor,
    markers: super::marker::Markers,
    history: History,
    motor: Motor,
    senses: Senses,
    sampler: Rng,
    random: Rng,
    brain: ScriptedBrain,
    overrides: Option<ScriptedKnobs>,
    prev_obs: Option<PrevObs>,
    /// Capture tick of the latest observation, if it has not been answered.
    awaiting: Option<u64>,
    /// The latest observation is the first of a life: a model resets memory.
    first_of_life: bool,
    pending: Vec<Decision>,
    held: Option<Decision>,
    vision: Vec<f32>,
    state: [f32; STATE_SIZE],
    logits: [f32; LOGITS_SIZE],
    /// The action sampled for the latest accepted decision.
    last_action: Option<Sampled>,
    decisions: u64,
    dropped: u64,
}

impl Bot {
    /// A bot for `actor` in a world with seed `world_seed`. Its sampler and
    /// random-policy streams derive from the seed and actor ID.
    pub fn new(world_seed: u64, actor: u32, config: BotConfig) -> Bot {
        Bot {
            actor,
            config,
            sensor: VisionSensor::new(),
            markers: Default::default(),
            history: History::new(world_seed, actor),
            motor: Motor::default(),
            senses: Senses::default(),
            sampler: Rng::stream(world_seed, StreamKind::Policy, actor),
            random: Rng::stream(world_seed, StreamKind::PolicyRandom, actor),
            brain: ScriptedBrain::new(world_seed, actor),
            overrides: None,
            prev_obs: None,
            awaiting: None,
            first_of_life: true,
            pending: Vec::new(),
            held: None,
            vision: vec![0.0; VISION_SIZE],
            state: [0.0; STATE_SIZE],
            logits: [0.0; LOGITS_SIZE],
            last_action: None,
            decisions: 0,
            dropped: 0,
        }
    }

    /// Forget everything about the current life: controls, history, flow,
    /// senses and pending decisions. A model must also zero its memory (the
    /// next capture reports `first_of_life`).
    pub fn reset(&mut self) {
        self.brain.reset();
        self.sensor.reset();
        self.history.reset();
        self.markers = Default::default();
        self.motor = Motor::default();
        self.last_action = None;
        self.state.fill(0.0);
        self.vision.fill(0.0);
        self.senses.reset();
        self.prev_obs = None;
        self.awaiting = None;
        self.first_of_life = true;
        self.pending.clear();
        self.held = None;
    }

    pub fn set_scripted_knobs(&mut self, knobs: ScriptedKnobs) {
        self.overrides = Some(knobs);
        self.reset();
    }

    pub fn scripted_knobs(&self) -> Option<ScriptedKnobs> {
        match self.config.policy {
            PolicySource::Scripted(p) => Some(self.overrides.unwrap_or_else(|| p.knobs())),
            _ => None,
        }
    }

    /// Change the policy source (a model change also resets memory).
    pub fn set_policy(&mut self, policy: PolicySource) {
        if policy != self.config.policy {
            self.config.policy = policy;
            self.overrides = None;
            self.reset();
        }
    }

    /// Observe and, for in-sim policies, decide. Call before stepping tick
    /// `world.tick()`. Returns true when a new observation was captured.
    pub fn capture(&mut self, world: &World) -> bool {
        let t = world.tick();
        if self.prev_obs.is_some_and(|q| q.tick == t)
            || !t.is_multiple_of(DECISION_EVERY)
            || world.pawn(self.actor).dead
        {
            return false;
        }
        self.first_of_life = self.prev_obs.is_none();
        self.sensor.observe(world, self.actor);
        let p = world.pawn(self.actor);
        self.motor.rate = world.tuning().max_turn_rate;
        self.motor.pitch = p.pitch;
        let pose = PrevObs {
            tick: t,
            yaw: p.yaw,
            pitch: p.pitch,
        };
        self.history.push(
            p.eye_position(),
            pose,
            p.weapon.ads_amount,
            &self.senses,
            self.sensor.planes(),
            self.config
                .perception_delay
                .then_some(self.config.delay_captures),
        );
        let frame = self.history.delivered();
        let silent = Senses::default();
        build_state(
            world,
            self.actor,
            frame.map_or(&silent, |f| &f.senses),
            self.prev_obs,
            &mut self.state,
        );
        self.state[52..56].copy_from_slice(&self.motor.state());
        if let Some(f) = frame {
            decode_vision(&f.planes, &mut self.vision);
            self.state[56..61].copy_from_slice(&[
                1.0,
                (t - f.pose.tick) as f32 / 12.0,
                (-wrapf(p.yaw - f.pose.yaw, -PI, PI) / PI) as f32,
                ((p.pitch - f.pose.pitch) / PI) as f32,
                f.ads as f32,
            ]);
        } else {
            self.vision.fill(0.0);
        }
        self.markers
            .observe(frame, t, p.eye_position(), p.yaw, &mut self.state[61..]);
        self.prev_obs = Some(pose);
        self.senses.damage_since_obs = 0.0;
        self.awaiting = Some(t);
        match self.config.policy {
            PolicySource::Scripted(_) => {
                self.brain.inertia = self.config.inertia;
                self.brain.decide(
                    self.scripted_knobs().unwrap(),
                    &self.vision,
                    &self.state,
                    &mut self.logits,
                );
                let l = self.logits;
                self.submit(t, &l);
            }
            PolicySource::Random => {
                random_logits(&mut self.random, &mut self.logits);
                let l = self.logits;
                self.submit(t, &l);
            }
            PolicySource::External => {}
        }
        true
    }

    /// Answer the capture made at `capture_tick` with logits. Returns false
    /// (and drops it) when it is stale, out of order or non-finite.
    pub fn submit(&mut self, capture_tick: u64, logits: &[f32]) -> bool {
        if self.awaiting != Some(capture_tick) {
            self.dropped += 1;
            return false;
        }
        self.awaiting = None;
        let Some(mut action) = sample(logits, self.config.temperature, &mut self.sampler) else {
            self.dropped += 1;
            return false;
        };
        // Even a negative logit can sample true at nonzero temperature.
        if let Some(k) = self.scripted_knobs() {
            if k.passive != 0 || (k.engage_mode == TAG && !self.brain.hunter()) {
                action.buttons[0] = false;
            }
            let center = super::action::LOOK_ZERO_BIN as u8;
            let limit = k.turn_bins.min(center as u32) as u8;
            for bin in &mut action.look_bins {
                *bin = (*bin).clamp(center - limit, center + limit);
            }
        }
        self.markers.choose(
            action.marker,
            capture_tick,
            self.prev_obs.map_or(0., |pose| pose.yaw),
        );
        let command = action.command();
        self.last_action = Some(action);
        self.decisions += 1;
        self.pending.push(Decision {
            capture: capture_tick,
            start: capture_tick + 1 + self.config.reaction_delay,
            command,
        });
        true
    }

    /// The command for tick `t`.
    pub fn command(&mut self, t: u64) -> [f32; INPUT_FLOATS] {
        if let Some((last, cmd)) = self.motor.last {
            if last == t {
                return cmd;
            }
        }
        // Promote every decision whose start has come; the newest capture wins.
        let mut i = 0;
        while i < self.pending.len() {
            let d = self.pending[i];
            if d.start <= t {
                if self.held.is_none_or(|h| d.capture > h.capture) {
                    self.held = Some(d);
                }
                self.pending.remove(i);
            } else {
                i += 1;
            }
        }
        let cmd = match self.held {
            Some(d) if t >= d.start && t - d.start < STALE_TICKS => d.command,
            _ => [0.0; INPUT_FLOATS],
        };
        self.motor.advance(t, cmd, self.config.inertia)
    }

    /// Update senses from the tick just stepped; reset on the pawn's respawn.
    /// In Tag mode any death ends the round: the brain forgets its tags and
    /// pending fire is dropped, but senses, hearing memory and the previous
    /// observation stay.
    pub fn after_step(&mut self, world: &World) {
        let pawn = world.pawn(self.actor);
        if pawn.dead {
            if self.prev_obs.is_some() || self.last_action.is_some() {
                self.reset();
            }
            return;
        }
        self.motor.pitch = pawn.pitch;
        self.motor.rate = world.tuning().max_turn_rate;
        if world
            .events()
            .iter()
            .any(|e| matches!(e.kind,EventKind::Died{killer:Some(k)} if k==self.actor))
            || world.goals_reached() != self.markers.goals
        {
            self.markers.clear(world.tick(), world.goals_reached());
        }
        let respawned = world
            .events()
            .iter()
            .any(|e| e.actor == self.actor && e.kind == EventKind::Respawned);
        let round_over = self.scripted_knobs().is_some_and(|k| k.engage_mode == TAG)
            && world
                .events()
                .iter()
                .any(|e| matches!(e.kind, EventKind::Died { .. }));
        if respawned {
            self.reset();
        } else if round_over {
            self.brain.reset_round();
            for d in self.pending.iter_mut().chain(self.held.as_mut()) {
                d.command[FIRE] = 0.0;
            }
        }
        self.senses.tick(world, self.actor);
    }

    /// Current screen visibility for arena statistics and rewards only.
    /// Policy inputs always use the delivered frame.
    pub fn opponent_on_screen(&self) -> bool {
        use crate::vision::PLANE_BYTES;
        self.sensor.planes()[PLANE_BYTES..2 * PLANE_BYTES]
            .chunks_exact(4)
            .any(|p| p[2] & crate::level::flags::OPPONENT != 0)
    }

    /// Packed observation planes of the delivered frame, or encoded silence.
    pub fn planes(&self) -> &[u8] {
        self.history
            .delivered()
            .map_or(&self.history.empty, |f| &f.planes)
    }
    /// Decoded `[10, 96, 96]` vision tensor of the delivered frame.
    pub fn vision(&self) -> &[f32] {
        &self.vision
    }
    /// Recording diagnostics only. Never append world coordinates to policy state.
    pub fn marker_points(&self) -> [Option<([f64; 3], u64)>; 2] {
        self.markers.points()
    }
    /// State vector of the latest capture.
    pub fn state(&self) -> &[f32; STATE_SIZE] {
        &self.state
    }
    /// Logits of the latest in-sim decision (scripted or random).
    pub fn logits(&self) -> &[f32; LOGITS_SIZE] {
        &self.logits
    }
    /// Capture tick still waiting for `submit`, if any.
    pub fn awaiting(&self) -> Option<u64> {
        self.awaiting
    }
    /// The latest capture is the first of a life (zero the model's memory).
    pub fn first_of_life(&self) -> bool {
        self.first_of_life
    }
    pub fn senses(&self) -> &Senses {
        &self.senses
    }
    /// The action sampled for the latest accepted decision (what a trainer
    /// scores; see `action::Sampled`).
    pub fn last_action(&self) -> Option<&Sampled> {
        self.last_action.as_ref()
    }
    /// Tags so far this round and whether the bot hunts (Tag mode only).
    pub fn tag_state(&self) -> (u32, bool) {
        (self.brain.tags(), self.brain.hunter())
    }
    /// Accepted decisions so far.
    pub fn decisions(&self) -> u64 {
        self.decisions
    }
    /// Dropped submissions (stale, out of order or non-finite).
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// Step `world` one tick with every bot's command written into its actor's
/// slot of `commands` (ten floats per actor; other slots are left as given),
/// then update the bots. Call `Bot::capture` (and `submit` for external
/// policies) first. Returns the tick simulated.
pub fn step_world(world: &mut World, bots: &mut [Bot], commands: &mut [f32]) -> u64 {
    let t = world.tick();
    for b in bots.iter_mut() {
        let a = b.actor as usize * INPUT_FLOATS;
        commands[a..a + INPUT_FLOATS].copy_from_slice(&b.command(t));
    }
    let tick = world.step(commands, &[]);
    for b in bots.iter_mut() {
        b.after_step(world);
    }
    tick
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::SENSOR_SIZE as N;

    fn observe(bot: &mut Bot, p: f32) {
        let centre = N * N / 2 + N / 2;
        bot.vision[centre] = p;
        bot.vision[6 * N * N + centre] = 1.0;
        bot.vision[8 * N * N + centre] = 1.0;
        bot.state[21] = 1.0;
        bot.brain.decide(
            bot.scripted_knobs().unwrap(),
            &bot.vision,
            &bot.state,
            &mut bot.logits,
        );
    }

    #[test]
    fn tagger_requires_five_separate_approaches_and_resets_on_either_death() {
        for victim in [0, 1] {
            let mut world = World::new(Default::default());
            let mut b = Bot::new(
                27,
                0,
                BotConfig {
                    policy: PolicySource::Scripted(ScriptedPreset::Tagger),
                    temperature: 100.0,
                    reaction_delay: 0,
                    inertia: true,
                    perception_delay: true,
                    delay_captures: DELAY_CAPTURES,
                },
            );
            let mut k = b.scripted_knobs().unwrap();
            k.flee_ms = 100;
            b.set_scripted_knobs(k);
            for tag in 1..=5 {
                observe(&mut b, 0.85);
                if tag == 5 {
                    break;
                }
                assert_eq!(b.logits[50], 6.0);
                for t in 0..10 {
                    observe(&mut b, 0.85);
                    assert!(!b.brain.hunter());
                    b.awaiting = Some(t);
                    let logits = b.logits;
                    b.submit(t, &logits);
                    assert!(!b.last_action().unwrap().buttons[0]);
                }
                observe(&mut b, 0.5);
            }
            assert!(b.brain.hunter());
            assert_eq!(b.logits[46], 6.0);
            assert!(world.apply_damage(victim, 1000.0, None));
            b.after_step(&world);
            assert!(!b.brain.hunter());
            assert!(b
                .pending
                .iter()
                .chain(b.held.as_ref())
                .all(|d| d.command[FIRE] == 0.0));
            assert_eq!(b.scripted_knobs(), Some(k));
            b.set_policy(PolicySource::Scripted(ScriptedPreset::Classic));
            assert_eq!(b.scripted_knobs(), Some(ScriptedPreset::Classic.knobs()));
        }
    }

    /// A dummy dying in the playground ends a Tag round for the tagger, but
    /// it keeps its senses and previous observation.
    #[test]
    fn tag_round_end_keeps_senses() {
        let mut world = World::new(Default::default());
        assert!(world.pawns().len() > 2);
        let mut b = Bot::new(
            5,
            0,
            BotConfig {
                policy: PolicySource::Scripted(ScriptedPreset::Tagger),
                ..Default::default()
            },
        );
        assert!(b.capture(&world));
        b.senses.damage_since_obs = 1.0;
        let before = b.prev_obs;
        assert!(before.is_some());
        assert!(world.apply_damage(2, 1000.0, None));
        b.after_step(&world);
        assert_eq!(b.prev_obs, before);
        assert!(b.senses.damage_since_obs > 0.0);
    }

    #[test]
    fn classic_centre_logits_are_bit_exact_and_overrides_take_effect() {
        let mut b = Bot::new(42, 1, Default::default());
        observe(&mut b, 0.5);
        let mut expected = [0.0f32; LOGITS_SIZE];
        expected[2..4].fill(-5.0);
        expected[16] = 8.0;
        expected[33] = 8.0;
        expected[52] = 7.0;
        expected[46..52].copy_from_slice(&[6.0, 6.0, -6.0, -6.0, -6.0, -6.0]);
        assert_eq!(b.logits.map(f32::to_bits), expected.map(f32::to_bits));
        let mut k = ScriptedPreset::Classic.knobs();
        k.fire_cone_deg = 0.1;
        b.set_scripted_knobs(k);
        observe(&mut b, 0.5);
        assert_eq!(b.logits[46], -6.0);
    }

    /// The search memory's dead-reckoned position tracks the real
    /// displacement from the spawn (bot::search).
    #[test]
    fn search_dead_reckoning_tracks_the_body() {
        use crate::mapgen::{MapProfile, PairMode};
        use crate::{ControllerSpec, MapSpec, Side, WorldConfig};
        let mut checked = 0;
        for map_seed in 0..6 {
            let mut w = World::new(WorldConfig {
                seed: 3,
                map: MapSpec::Generated {
                    map_seed,
                    player_side: Side::A,
                    profile: MapProfile::Training,
                    pair_mode: PairMode::Mirrored,
                },
                opponent: ControllerSpec::External,
                ..Default::default()
            });
            let cfg = || BotConfig {
                temperature: 0.5,
                ..BotConfig::default()
            };
            // The opponent stands idle, so only the bot's own walk matters.
            let mut bots = vec![Bot::new(3, 0, cfg())];
            let start = w.pawn(0).position();
            let mut cmd = vec![0f32; 2 * INPUT_FLOATS];
            for _ in 0..600 {
                for b in bots.iter_mut() {
                    b.capture(&w);
                }
                cmd.fill(0.0);
                step_world(&mut w, &mut bots, &mut cmd);
                if w.pawn(0).dead {
                    break;
                }
            }
            if w.pawn(0).dead {
                continue;
            }
            let real = (w.pawn(0).position() - start).horizontal().length();
            let [x, y] = bots[0].brain.search_position();
            let est = x.hypot(y);
            assert!(real > 5.0, "map {map_seed}: moved only {real:.1} m");
            assert!(
                (est - real).abs() < 0.15 * real + 1.0,
                "map {map_seed}: estimated {est:.1} m, real {real:.1} m"
            );
            checked += 1;
        }
        assert!(checked >= 5);
    }
}
