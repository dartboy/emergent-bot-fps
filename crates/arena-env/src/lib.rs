//! Headless, batched training environment (docs/archive/bot-plan.md, "The training
//! program"; contract in rebuild.md, "Training environment").
//!
//! A [`VecEnv`] runs `worlds` independent episodes side by side on a
//! thread pool. Every world has the same actor slots ([`EnvConfig::actors`]);
//! slot `s = world × actors + actor`. One [`VecEnv::step`] is one decision
//! period (three ticks, 20 Hz):
//!
//! 1. the logits of every slot that was `valid` after the previous step are
//!    submitted and sampled (the sampled action comes back in `act_*`);
//! 2. three ticks are simulated, rewards accumulate from the world's events;
//! 3. a world whose match is over reports `done`, logs its episode and starts
//!    the next one (new map, seed and jitter) at once;
//! 4. every bot captures: `valid` slots (external and alive) get vision and
//!    state and must be answered in the next step.
//!
//! `reward` is what the slot earned since its previous valid observation,
//! delivered with the next valid observation or with `done`. While an actor
//! is dead it has no observations; `first` marks the first observation of a
//! life (zero the model's memory).
//!
//! Everything is deterministic in the root seed, whatever the thread count.

pub mod arena;
pub mod config;
#[cfg(feature = "python")]
mod python;

pub use arena::{ActorStats, Arena, EpisodeSummary, SlotOut, DIAG_SIZE};
pub use config::{ActorSpec, EnvConfig, JitterConfig, MapConfig, RewardWeights, Scenario};

use rayon::prelude::*;
use sim::bot::action::BUTTON_COUNT;
use sim::bot::{LOGITS_SIZE, STATE_SIZE, VISION_SIZE};

/// Output buffers of a step, flat and slot-major. Sizes per slot: vision
/// `VISION_SIZE`, state `STATE_SIZE`, act_move 2, act_look 2, act_buttons
/// `BUTTON_COUNT`, diag `DIAG_SIZE`, the rest 1.
pub struct Outputs<'a> {
    pub vision: &'a mut [f32],
    pub state: &'a mut [f32],
    pub valid: &'a mut [u8],
    pub first: &'a mut [u8],
    pub reward: &'a mut [f32],
    pub done: &'a mut [u8],
    pub acted: &'a mut [u8],
    pub act_move: &'a mut [f32],
    pub act_look: &'a mut [i32],
    pub act_marker: &'a mut [u8],
    pub act_buttons: &'a mut [u8],
    pub diag: &'a mut [f32],
}

/// Owned output buffers (for Rust callers and tests).
#[derive(Clone, Default)]
pub struct OutputBuffers {
    pub vision: Vec<f32>,
    pub state: Vec<f32>,
    pub valid: Vec<u8>,
    pub first: Vec<u8>,
    pub reward: Vec<f32>,
    pub done: Vec<u8>,
    pub acted: Vec<u8>,
    pub act_move: Vec<f32>,
    pub act_look: Vec<i32>,
    pub act_marker: Vec<u8>,
    pub act_buttons: Vec<u8>,
    pub diag: Vec<f32>,
}

impl OutputBuffers {
    pub fn new(slots: usize) -> OutputBuffers {
        OutputBuffers {
            vision: vec![0.0; slots * VISION_SIZE],
            state: vec![0.0; slots * STATE_SIZE],
            valid: vec![0; slots],
            first: vec![0; slots],
            reward: vec![0.0; slots],
            done: vec![0; slots],
            acted: vec![0; slots],
            act_move: vec![0.0; slots * 2],
            act_look: vec![0; slots * 2],
            act_marker: vec![0; slots],
            act_buttons: vec![0; slots * BUTTON_COUNT],
            diag: vec![0.0; slots * DIAG_SIZE],
        }
    }
    pub fn outputs(&mut self) -> Outputs<'_> {
        Outputs {
            vision: &mut self.vision,
            state: &mut self.state,
            valid: &mut self.valid,
            first: &mut self.first,
            reward: &mut self.reward,
            done: &mut self.done,
            acted: &mut self.acted,
            act_move: &mut self.act_move,
            act_look: &mut self.act_look,
            act_marker: &mut self.act_marker,
            act_buttons: &mut self.act_buttons,
            diag: &mut self.diag,
        }
    }
}

pub struct VecEnv {
    config: EnvConfig,
    arenas: Vec<Arena>,
    pool: rayon::ThreadPool,
    steps: u64,
}

impl VecEnv {
    pub fn new(config: EnvConfig) -> Result<VecEnv, String> {
        config.validate()?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.threads)
            .thread_name(|i| format!("arena-env-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        let arenas = pool.install(|| {
            (0..config.worlds)
                .into_par_iter()
                .map(|i| Arena::new(i, &config))
                .collect()
        });
        Ok(VecEnv {
            config,
            arenas,
            pool,
            steps: 0,
        })
    }

    pub fn config(&self) -> &EnvConfig {
        &self.config
    }
    pub fn worlds(&self) -> usize {
        self.arenas.len()
    }
    pub fn actors(&self) -> usize {
        self.config.actors.len()
    }
    pub fn slots(&self) -> usize {
        self.worlds() * self.actors()
    }
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub fn arenas(&self) -> &[Arena] {
        &self.arenas
    }
    /// Steps since construction.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The first observations (worlds are built at tick 0; nothing is stepped).
    pub fn reset(&mut self, out: Outputs) {
        self.run(None, out);
    }

    /// One decision period in every world. `logits`: `LOGITS_SIZE` floats per
    /// slot.
    pub fn step(&mut self, logits: &[f32], out: Outputs) {
        assert_eq!(
            logits.len(),
            self.slots() * LOGITS_SIZE,
            "logits must hold slots × 64 floats"
        );
        self.run(Some(logits), out);
        self.steps += 1;
    }

    fn run(&mut self, logits: Option<&[f32]>, out: Outputs) {
        let s = self.slots();
        let n = self.actors();
        assert_eq!(out.vision.len(), s * VISION_SIZE);
        assert_eq!(out.state.len(), s * STATE_SIZE);
        assert!(out.valid.len() == s && out.first.len() == s && out.reward.len() == s);
        assert!(out.done.len() == s && out.acted.len() == s);
        assert!(out.act_move.len() == s * 2 && out.act_look.len() == s * 2);
        assert_eq!(out.act_marker.len(), s);
        assert_eq!(out.act_buttons.len(), s * BUTTON_COUNT);
        assert_eq!(out.diag.len(), s * DIAG_SIZE);
        // Split every buffer into per-world chunks and run worlds in parallel.
        let chunks = out
            .vision
            .chunks_mut(n * VISION_SIZE)
            .zip(out.state.chunks_mut(n * STATE_SIZE))
            .zip(out.valid.chunks_mut(n))
            .zip(out.first.chunks_mut(n))
            .zip(out.reward.chunks_mut(n))
            .zip(out.done.chunks_mut(n))
            .zip(out.acted.chunks_mut(n))
            .zip(out.act_move.chunks_mut(n * 2))
            .zip(out.act_look.chunks_mut(n * 2))
            .zip(out.act_buttons.chunks_mut(n * BUTTON_COUNT))
            .zip(
                out.diag
                    .chunks_mut(n * DIAG_SIZE)
                    .zip(out.act_marker.chunks_mut(n)),
            );
        let work: Vec<_> = self.arenas.iter_mut().zip(chunks).collect();
        self.pool.install(|| {
            work.into_par_iter().for_each(
                |(
                    arena,
                    (
                        (
                            (
                                (
                                    ((((((vision, state), valid), first), reward), done), acted),
                                    act_move,
                                ),
                                act_look,
                            ),
                            act_buttons,
                        ),
                        (diag, act_marker),
                    ),
                )| {
                    let mut slots: Vec<SlotOut> = vision
                        .chunks_mut(VISION_SIZE)
                        .zip(state.chunks_mut(STATE_SIZE))
                        .zip(valid.iter_mut())
                        .zip(first.iter_mut())
                        .zip(reward.iter_mut())
                        .zip(done.iter_mut())
                        .zip(acted.iter_mut())
                        .zip(act_move.chunks_mut(2))
                        .zip(act_look.chunks_mut(2))
                        .zip(act_buttons.chunks_mut(BUTTON_COUNT))
                        .zip(diag.chunks_mut(DIAG_SIZE).zip(act_marker.iter_mut()))
                        .map(
                            |(
                                (
                                    (
                                        (
                                            (
                                                (((((vision, state), valid), first), reward), done),
                                                acted,
                                            ),
                                            act_move,
                                        ),
                                        act_look,
                                    ),
                                    act_buttons,
                                ),
                                (diag, act_marker),
                            )| SlotOut {
                                vision,
                                state,
                                valid,
                                first,
                                reward,
                                done,
                                acted,
                                act_move,
                                act_look,
                                act_buttons,
                                act_marker,
                                diag,
                            },
                        )
                        .collect();
                    match logits {
                        Some(l) => {
                            let i = arena.index;
                            arena.step(
                                &l[i * n * LOGITS_SIZE..(i + 1) * n * LOGITS_SIZE],
                                &mut slots,
                            )
                        }
                        None => {
                            for s in slots.iter_mut() {
                                *s.acted = 0;
                            }
                            arena.capture(&mut slots, false, &[]);
                        }
                    }
                },
            )
        });
    }

    /// Record the next episode of world `world`; `meta` is stored under
    /// `training` in the file.
    pub fn record_next(&mut self, world: usize, meta: serde_json::Value) {
        self.arenas[world].record_next(meta);
    }

    /// Change one actor slot's policy in one world, from its next
    /// episode on (an opponent-pool switch).
    pub fn set_policy(
        &mut self,
        world: usize,
        actor: usize,
        policy: sim::bot::PolicySource,
        temperature: f64,
    ) {
        self.set_policy_with_assignment(world, actor, policy, temperature, None);
    }

    pub fn set_policy_with_assignment(
        &mut self,
        world: usize,
        actor: usize,
        policy: sim::bot::PolicySource,
        temperature: f64,
        assignment_id: Option<u64>,
    ) {
        let spec = ActorSpec {
            policy: policy.name().into(),
            temperature,
            knobs: None,
            jitter: 0.0,
        };
        self.arenas[world].queue(actor, spec, assignment_id);
    }

    pub fn queue_policy(
        &mut self,
        world: usize,
        actor: usize,
        spec: ActorSpec,
        assignment_id: Option<u64>,
    ) -> Result<(), String> {
        if world >= self.worlds() || actor >= self.actors() {
            return Err(format!("no slot ({world}, {actor})"));
        }
        spec.scripted()?;
        self.arenas[world].queue(actor, spec, assignment_id);
        Ok(())
    }

    /// Replace the distribution for future episodes. Omitted ids have zero
    /// weight. Validate before updating any world, including queued policies.
    pub fn set_scenario_weights(
        &mut self,
        weights: std::collections::BTreeMap<String, f64>,
    ) -> Result<(), String> {
        let mut next = self.config.clone();
        if weights
            .keys()
            .any(|id| !next.scenarios.iter().any(|s| s.id == *id))
            || next.scenarios.is_empty()
        {
            return Err("unknown or unconfigured scenario".into());
        }
        for s in &mut next.scenarios {
            s.weight = weights.get(&s.id).copied().unwrap_or(0.);
        }
        next.validate()?;
        self.config = next;
        for arena in &mut self.arenas {
            arena.set_scenarios(&self.config.scenarios);
        }
        Ok(())
    }

    pub fn set_reward_weights(&mut self, patch: serde_json::Value) -> Result<(), String> {
        let mut weights = serde_json::to_value(&self.config.reward).map_err(|e| e.to_string())?;
        let changes = patch
            .as_object()
            .ok_or("reward weights must be an object")?;
        weights.as_object_mut().unwrap().extend(changes.clone());
        let updated: RewardWeights = serde_json::from_value(weights).map_err(|e| e.to_string())?;
        if updated.win < 0.0 {
            return Err("reward.win must be nonnegative".into());
        }
        self.config.reward = updated;
        for arena in &mut self.arenas {
            arena.set_reward_weights(&self.config.reward);
        }
        Ok(())
    }

    /// Episodes finished since the last call, in world order.
    pub fn take_episodes(&mut self) -> Vec<EpisodeSummary> {
        self.arenas
            .iter_mut()
            .flat_map(|a| std::mem::take(&mut a.finished))
            .collect()
    }

    /// Recordings finished since the last call: (world, episode, JSON text).
    pub fn take_recordings(&mut self) -> Vec<(usize, u64, String)> {
        self.arenas
            .iter_mut()
            .flat_map(|a| std::mem::take(&mut a.recordings))
            .collect()
    }

    /// The environment's contract numbers, as JSON (for the trainer's run
    /// manifest).
    pub fn spec_json(&self) -> String {
        serde_json::json!({
            "sim_version": sim::SIM_VERSION,
            "mapgen_version": sim::MAPGEN_VERSION,
            "observation_format": sim::vision::OBSERVATION_FORMAT,
            "policy_contract": sim::bot::POLICY_CONTRACT,
            "state_layout": sim::bot::STATE_LAYOUT,
            "action_layout": sim::bot::ACTION_LAYOUT,
            "vision_shape": [sim::bot::VISION_CHANNELS, sim::vision::SENSOR_SIZE, sim::vision::SENSOR_SIZE],
            "state_size": STATE_SIZE,
            "logits_size": LOGITS_SIZE,
            "hidden_size": sim::bot::HIDDEN_SIZE,
            "diag_size": DIAG_SIZE,
            "buttons": BUTTON_COUNT,
            "marker_choices":sim::bot::action::MARKER_CHOICES,
            "bot_settings":{"inertia":self.config.inertia,"perception_delay":self.config.perception_delay},
            "state_features": sim::bot::features::STATE_FEATURES.iter().map(|f| {
                let divisor = match f.divisor {
                    sim::bot::features::Divisor::Const(d) => serde_json::json!(d),
                    sim::bot::features::Divisor::Tuning(t) => serde_json::json!({ "tuning": t }),
                    sim::bot::features::Divisor::MaxHealth => serde_json::json!("max_health"),
                };
                serde_json::json!({ "name": f.name, "unit": f.unit, "divisor": divisor, "clip": [f.lo, f.hi] })
            }).collect::<Vec<_>>(),
            "sensor": {
                "size": sim::vision::SENSOR_SIZE,
                "vfov_deg": sim::vision::SENSOR_VFOV_DEG,
                "ads_vfov_deg": sim::vision::SENSOR_ADS_VFOV_DEG,
                "near": sim::vision::SENSOR_NEAR,
                "far": sim::vision::SENSOR_FAR,
            },
            "look_bins": sim::bot::action::LOOK_BINS,
            "log_spread": [sim::bot::action::LOG_SPREAD_MIN, sim::bot::action::LOG_SPREAD_MAX],
            "decision_every": sim::bot::DECISION_EVERY,
            "tick_rate": sim::TICK_RATE,
            "match_ticks": self.config.match_ticks(),
            "worlds": self.worlds(),
            "actors": self.actors(),
            "slots": self.slots(),
            "threads": self.threads(),
            "config": self.config,
        })
        .to_string()
    }
}
