//! The bot: what it perceives and how its decisions become pawn inputs
//! (rebuild.md, "Policy contract v3"; reasoning in docs/archive/bot-plan.md).
//!
//! Every policy source (scripted, random, or a model outside the sim) reads
//! the same vision and state tensors and returns the same logits; this module
//! builds the tensors, samples the logits into an `InputState` and schedules
//! decisions, identically on every target. A bot drives an actor whose world
//! controller is `ControllerSpec::External`: its command is passed to
//! `World::step` like a human's, so recordings of the applied commands replay
//! exactly without running any policy.
//!
//! - [`senses`]: per-listener hearing sectors and damage direction.
//! - [`features`]: the state vector and the decoded vision tensor.
//! - [`action`]: logit layout, look bins and seeded sampling.
//! - [`policy`]: the scripted and random stand-in policies.
//! - [`Bot`]: one actor's sensor, senses, sampler and decision schedule.

pub mod action;
mod brain;
pub mod features;
pub mod policy;
mod preset;
pub mod senses;
pub use preset::{ScriptedKnobs, ScriptedPreset};
mod marker;
mod motor;
mod perception;
mod runtime;
mod search;

pub use runtime::{step_world, Bot, BotConfig, PolicySource, DELAY_CAPTURES};

/// Version of the state layout (`features::STATE_FEATURES`).
pub const STATE_LAYOUT: u32 = 2;
/// Version of the action layout (`action`).
pub const ACTION_LAYOUT: u32 = 2;
/// Version of the policy contract as a whole.
pub const POLICY_CONTRACT: u32 = 3;

/// Floats in the state vector.
pub const STATE_SIZE: usize = 76;
/// Floats in the logits vector.
pub const LOGITS_SIZE: usize = 64;
/// Channels of the decoded vision tensor.
pub const VISION_CHANNELS: usize = 10;
/// Floats in the decoded vision tensor, channel-major.
pub const VISION_SIZE: usize =
    VISION_CHANNELS * crate::vision::SENSOR_SIZE * crate::vision::SENSOR_SIZE;
/// GRU state size of a model (the model owns it; the bot only says when to reset).
pub const HIDDEN_SIZE: usize = 256;
/// A capture happens on every tick whose number is a multiple of this (20 Hz).
pub const DECISION_EVERY: u64 = 3;
/// Movement and buttons release and the motor brakes once the held decision is this many ticks past
/// its scheduled start without a fresh one (250 ms).
pub const STALE_TICKS: u64 = 15;
