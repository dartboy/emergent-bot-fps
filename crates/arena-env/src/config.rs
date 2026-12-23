//! Run configuration of a [`crate::VecEnv`], read from JSON (the trainer's
//! run config holds it under `env`). Every field has a default.

use serde::{Deserialize, Serialize};
use sim::bot::PolicySource;

/// One actor slot of every world.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ActorSpec {
    #[serde(default)]
    pub knobs: Option<std::collections::BTreeMap<String, f64>>,
    #[serde(default)]
    pub jitter: f64,
    /// `external` (the trainer answers), `scripted` or `random` (in-sim).
    pub policy: String,
    /// Sampling temperature. Training uses 1 for the learner.
    #[serde(default = "one")]
    pub temperature: f64,
}

impl ActorSpec {
    pub(crate) fn scripted(&self) -> Result<Option<sim::bot::ScriptedKnobs>, String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and nonnegative".into());
        }
        if !(0.0..=1.0).contains(&self.jitter) {
            return Err("actor jitter must be in [0, 1]".into());
        }
        let PolicySource::Scripted(preset) = self.source()? else {
            if self.jitter != 0.0 || self.knobs.as_ref().is_some_and(|k| !k.is_empty()) {
                return Err("knobs and jitter require a scripted policy".into());
            }
            return Ok(None);
        };
        let mut knobs = preset.knobs();
        if let Some(values) = &self.knobs {
            let kv: Vec<_> = values.clone().into_iter().collect();
            knobs = knobs.with_overrides(&kv)?;
        }
        Ok(Some(knobs))
    }

    pub fn source(&self) -> Result<PolicySource, String> {
        PolicySource::from_name(&self.policy).ok_or_else(|| {
            format!(
                "unknown policy {:?} (external, scripted, random)",
                self.policy
            )
        })
    }
}

/// Which map an episode is played on.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MapConfig {
    #[serde(default = "standard")]
    pub profile: String,
    #[serde(default = "mirrored")]
    pub pair_mode: String,
    #[serde(default = "equal_weights")]
    pub size_weights: [f64; 3],
    /// Generated map seed; absent = a fresh random seed per episode.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Actor 0's side: `A`, `B` or `random` (per episode).
    #[serde(default = "random_side")]
    pub side: String,
}

fn standard() -> String {
    "standard".into()
}
fn mirrored() -> String {
    "mirrored".into()
}
fn equal_weights() -> [f64; 3] {
    [1.0; 3]
}
fn default_cell() -> f64 {
    2.0
}

impl Default for MapConfig {
    fn default() -> Self {
        MapConfig {
            profile: standard(),
            pair_mode: mirrored(),
            size_weights: equal_weights(),
            seed: None,
            side: random_side(),
        }
    }
}

/// Feel-tuning jitter: each listed parameter is scaled by a factor drawn
/// uniformly from `[1 - fraction, 1 + fraction]` per episode (then clamped
/// to its range).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JitterConfig {
    #[serde(default)]
    pub fraction: f64,
    #[serde(default = "feel_params")]
    pub params: Vec<String>,
}

impl Default for JitterConfig {
    fn default() -> Self {
        JitterConfig {
            fraction: 0.0,
            params: feel_params(),
        }
    }
}

/// "Small gameplay feel" values (docs/archive/bot-plan.md, "How tuning changes
/// affect a trained bot"). Values that change what an input means
/// (`max_turn_rate`, heights, `traversal_hold_time`) are deliberately absent.
pub fn feel_params() -> Vec<String> {
    [
        "walk_speed",
        "sprint_speed",
        "crouch_speed",
        "ground_accel",
        "jump_height",
        "slide_boost",
        "fire_rate_rpm",
        "damage",
        "reload_time",
        "hip_spread",
        "ads_spread",
        "bloom_per_shot",
        "recoil_pitch",
        "recoil_yaw",
    ]
    .map(String::from)
    .to_vec()
}

/// Reward weights. Each event adds `weight × amount` to the actor's reward.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct RewardWeights {
    pub goal_reached: f64,
    pub goal_approach: f64,
    pub no_target_shot: f64,
    pub explore: f64,
    pub win: f64,
    /// Per opponent killed.
    pub kill: f64,
    /// Per own death.
    pub death: f64,
    /// Per hit point of damage dealt to an opponent.
    pub damage_dealt: f64,
    /// Per hit point of damage taken.
    pub damage_taken: f64,
    /// Per shot that hit an opponent.
    pub hit: f64,
    /// Per headshot (on top of `hit`).
    pub headshot: f64,
    /// Per shot fired.
    pub shot: f64,
    /// Per second alive.
    pub alive: f64,
    /// Per pickup collected.
    pub pickup: f64,
}

impl RewardWeights {
    /// "fragger": +1 per kill, a little per damage dealt (docs/archive/bot-plan.md).
    pub fn fragger() -> RewardWeights {
        RewardWeights {
            kill: 1.0,
            damage_dealt: 0.005,
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub id: String,
    pub kind: sim::scenario::Kind,
    #[serde(default = "one")]
    pub weight: f64,
    #[serde(default)]
    pub params: sim::scenario::Params,
    #[serde(default)]
    pub reward: std::collections::BTreeMap<String, f64>,
}

impl Scenario {
    pub fn setup(&self) -> sim::scenario::Setup {
        sim::scenario::Setup {
            kind: self.kind,
            params: self.params.clone(),
        }
    }
    pub fn bot(&self) -> ActorSpec {
        let mut knobs = self.params.knobs.clone();
        let preset = match self.params.preset.as_str() {
            "passive" => {
                knobs.insert("passive".into(), 1.);
                "classic"
            }
            "weak" => {
                knobs.entry("turn_bins".into()).or_insert(6.);
                knobs.entry("aim_gain".into()).or_insert(0.23);
                knobs.entry("aim_noise_deg".into()).or_insert(9.);
                knobs.entry("fire_cone_deg".into()).or_insert(12.);
                "classic"
            }
            s => s.strip_prefix("scripted:").unwrap_or(s),
        };
        ActorSpec {
            policy: format!("scripted:{preset}"),
            knobs: Some(knobs),
            temperature: 0.,
            jitter: 0.,
        }
    }
    pub fn weights(&self, base: &RewardWeights) -> Result<RewardWeights, String> {
        let mut v = serde_json::to_value(base).map_err(|e| e.to_string())?;
        for (k, x) in &self.reward {
            v[k] = (*x).into();
        }
        let mut w: RewardWeights = serde_json::from_value(v).map_err(|e| e.to_string())?;
        if w.win < 0. {
            return Err("reward.win must be nonnegative".into());
        }
        if !matches!(
            self.kind,
            sim::scenario::Kind::MoveGoal | sim::scenario::Kind::NavigateGoal
        ) {
            w.goal_approach = 0.;
            w.goal_reached = 0.;
        }
        Ok(w)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EnvConfig {
    #[serde(default = "enabled")]
    pub inertia: bool,
    #[serde(default = "enabled")]
    pub perception_delay: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<Scenario>,
    #[serde(default)]
    pub kill_limit: u32,
    #[serde(default = "default_cell")]
    pub explore_cell: f64,
    /// Worlds run side by side.
    #[serde(default = "default_worlds")]
    pub worlds: usize,
    /// Root seed: every episode's world seed, map and jitter derive from it.
    #[serde(default = "one_u64")]
    pub seed: u64,
    /// Match length; an episode is a match of several lives.
    #[serde(default = "default_match_seconds")]
    pub match_seconds: f64,
    /// The actors of every world: today exactly two (1v1 on a generated map).
    #[serde(default = "default_actors")]
    pub actors: Vec<ActorSpec>,
    #[serde(default)]
    pub map: MapConfig,
    /// Tuning overrides applied to every episode before jitter.
    #[serde(default)]
    pub tuning: std::collections::BTreeMap<String, f64>,
    #[serde(default)]
    pub jitter: JitterConfig,
    #[serde(default = "RewardWeights::fragger")]
    pub reward: RewardWeights,
    /// Worker threads; 0 = one per logical CPU.
    #[serde(default)]
    pub threads: usize,
}

fn enabled() -> bool {
    true
}

impl Default for EnvConfig {
    fn default() -> Self {
        serde_json::from_str("{}").unwrap()
    }
}

impl EnvConfig {
    pub fn from_json(s: &str) -> Result<EnvConfig, String> {
        let c: EnvConfig = serde_json::from_str(s).map_err(|e| format!("env config: {e}"))?;
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut ids = std::collections::HashSet::new();
        for s in &self.scenarios {
            if s.id.trim().is_empty()
                || !ids.insert(&s.id)
                || !s.weight.is_finite()
                || s.weight < 0.
            {
                return Err(
                    "scenarios require unique nonempty ids and finite nonnegative weights".into(),
                );
            }
            s.params
                .validate()
                .map_err(|e| format!("scenario {}: {e}", s.id))?;
            if s.kind == sim::scenario::Kind::Bot {
                s.bot()
                    .scripted()
                    .map_err(|e| format!("scenario {}: {e}", s.id))?;
            }
            s.weights(&self.reward)
                .map_err(|e| format!("scenario {}: {e}", s.id))?;
        }
        if !self.scenarios.is_empty() && !self.scenarios.iter().any(|s| s.weight > 0.) {
            return Err("scenario weights must have positive sum".into());
        }
        sim::MapProfile::from_name(&self.map.profile).ok_or("invalid map.profile")?;
        sim::PairMode::from_name(&self.map.pair_mode).ok_or("invalid map.pair_mode")?;
        let weights = self.map.size_weights;
        if weights.iter().any(|v| !v.is_finite() || *v < 0.0) || weights.iter().sum::<f64>() <= 0.0
        {
            return Err("map.size_weights must be nonnegative with positive sum".into());
        }
        if self.worlds == 0 {
            return Err("env config: worlds must be at least 1".into());
        }
        if self.actors.len() != 2 {
            return Err(format!(
                "env config: {} actors, but worlds hold exactly 2 today (free-for-all needs more spawns; docs/archive/bot-plan.md)",
                self.actors.len()
            ));
        }
        for a in &self.actors {
            a.scripted()?;
        }
        if !self.explore_cell.is_finite() || self.explore_cell <= 0.0 {
            return Err("explore_cell must be finite and positive".into());
        }
        if self.reward.win < 0.0 {
            return Err("reward.win must be nonnegative".into());
        }
        if !matches!(self.map.side.as_str(), "A" | "B" | "random") {
            return Err(format!(
                "env config: side {:?} (A, B or random)",
                self.map.side
            ));
        }
        if !self.match_seconds.is_finite() || self.match_seconds < 0.0 {
            return Err("env config: match_seconds must be >= 0".into());
        }
        if !(0.0..1.0).contains(&self.jitter.fraction) {
            return Err("env config: jitter.fraction must be in [0, 1)".into());
        }
        for name in self.tuning.keys().chain(&self.jitter.params) {
            if sim::Tuning::meta(name).is_none() {
                return Err(format!("env config: unknown tuning parameter {name}"));
            }
        }
        Ok(())
    }

    /// Match length in ticks, rounded up to whole decision periods.
    pub fn match_ticks(&self) -> u64 {
        let t = (self.match_seconds * sim::TICK_RATE as f64).ceil() as u64;
        t.div_ceil(sim::bot::DECISION_EVERY)
            .saturating_mul(sim::bot::DECISION_EVERY)
    }
}

fn one() -> f64 {
    1.0
}
fn one_u64() -> u64 {
    1
}
fn random_side() -> String {
    "random".into()
}
fn default_worlds() -> usize {
    16
}
fn default_match_seconds() -> f64 {
    120.0
}
fn default_actors() -> Vec<ActorSpec> {
    vec![
        ActorSpec {
            knobs: None,
            jitter: 0.0,
            policy: "external".into(),
            temperature: 1.0,
        },
        ActorSpec {
            knobs: None,
            jitter: 0.0,
            policy: "scripted".into(),
            temperature: 0.0,
        },
    ]
}
