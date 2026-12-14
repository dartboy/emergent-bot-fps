//! Encounter survey: do two scripted bots meet on generated maps within a
//! match length? Used by the encounter gate test and to pick the training
//! `match_seconds` (DECISIONS, "Encounter survey").
//!
//! Each (map seed, world seed) pair plays one classic-vs-classic match for
//! `match_seconds` with the opponent on an external slot driven by a bot,
//! exactly like `arena-env`, at the pool's sampling temperature
//! [`TEMPERATURE`] (temperature 0 is deterministic and unrepresentative).
//! The sim is deterministic and a time limit does
//! not change what happens before it, so one long match answers every
//! shorter length too: see [`MatchRecord::contact_within`].

use crate::bot::{step_world, Bot, BotConfig, PolicySource, ScriptedPreset};
use crate::mapgen::{MapProfile, PairMode};
use crate::{ControllerSpec, EventKind, MapSpec, Side, World, WorldConfig, TICK_RATE};

/// Scripted opponents' temperature in the training configs.
pub const TEMPERATURE: f64 = 0.5;

/// One match of the survey.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchRecord {
    pub map_seed: u64,
    pub world_seed: u64,
    /// Seconds to the first shot by either bot, if any.
    pub first_shot: Option<f64>,
    /// Seconds to the first hit by either bot, if any.
    pub first_hit: Option<f64>,
    /// Kill times in seconds.
    pub kills: Vec<f64>,
    pub shots: u32,
    /// Tags by actor 0 (Tag mode presets), counted as its tag count rises.
    pub tags: u32,
    /// Whether actor 0 reached five tags and started hunting.
    pub hunted: bool,
}

impl MatchRecord {
    /// Whether either bot fired within the first `seconds`.
    pub fn contact_within(&self, seconds: f64) -> bool {
        self.first_shot.is_some_and(|t| t <= seconds)
    }
    pub fn kills_within(&self, seconds: f64) -> usize {
        self.kills.iter().filter(|&&t| t <= seconds).count()
    }
}

/// Play one classic-vs-classic match on a generated map.
pub fn play_match(
    profile: MapProfile,
    map_seed: u64,
    world_seed: u64,
    match_seconds: f64,
) -> MatchRecord {
    play_presets(
        [ScriptedPreset::Classic, ScriptedPreset::Classic],
        profile,
        map_seed,
        world_seed,
        match_seconds,
    )
}

/// Play one match between two presets (actor 0 first).
pub fn play_presets(
    presets: [ScriptedPreset; 2],
    profile: MapProfile,
    map_seed: u64,
    world_seed: u64,
    match_seconds: f64,
) -> MatchRecord {
    let mut w = World::new(WorldConfig {
        seed: world_seed,
        map: MapSpec::Generated {
            map_seed,
            player_side: Side::A,
            profile,
            pair_mode: PairMode::Mirrored,
        },
        opponent: ControllerSpec::External,
        ..Default::default()
    });
    let cfg = |preset| BotConfig {
        policy: PolicySource::Scripted(preset),
        temperature: TEMPERATURE,
        ..BotConfig::default()
    };
    let mut bots = vec![
        Bot::new(world_seed, 0, cfg(presets[0])),
        Bot::new(world_seed, 1, cfg(presets[1])),
    ];
    let mut cmd = vec![0f32; w.pawns().len() * crate::INPUT_FLOATS];
    let mut rec = MatchRecord {
        map_seed,
        world_seed,
        first_shot: None,
        first_hit: None,
        kills: Vec::new(),
        shots: 0,
        tags: 0,
        hunted: false,
    };
    let mut last_tags = 0;
    let ticks = (match_seconds * TICK_RATE as f64).round() as u64;
    for tick in 0..ticks {
        for b in bots.iter_mut() {
            b.capture(&w);
        }
        cmd.fill(0.0);
        step_world(&mut w, &mut bots, &mut cmd);
        let (tags, hunter) = bots[0].tag_state();
        if tags > last_tags {
            rec.tags += tags - last_tags;
        }
        last_tags = tags;
        rec.hunted |= hunter;
        let t = (tick + 1) as f64 / TICK_RATE as f64;
        for e in w.events() {
            if e.actor > 1 {
                continue;
            }
            match e.kind {
                EventKind::Fired { .. } => {
                    rec.shots += 1;
                    rec.first_shot.get_or_insert(t);
                }
                EventKind::Hit { killed, .. } => {
                    rec.first_hit.get_or_insert(t);
                    if killed {
                        rec.kills.push(t);
                    }
                }
                _ => {}
            }
        }
    }
    rec
}

/// Play every (map seed, world seed) pair, in parallel across threads.
pub fn survey(
    profile: MapProfile,
    map_seeds: &[u64],
    world_seeds: &[u64],
    match_seconds: f64,
) -> Vec<MatchRecord> {
    let jobs: Vec<(u64, u64)> = map_seeds
        .iter()
        .flat_map(|&m| world_seeds.iter().map(move |&s| (m, s)))
        .collect();
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(jobs.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<MatchRecord>> = vec![None; jobs.len()];
    let results = std::sync::Mutex::new(&mut out);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(m, seed)) = jobs.get(i) else { break };
                let r = play_match(profile, m, seed, match_seconds);
                results.lock().unwrap()[i] = Some(r);
            });
        }
    });
    out.into_iter().map(Option::unwrap).collect()
}

/// Maps (out of `map_seeds`) where some match had a shot within `seconds`.
pub fn maps_with_contact(records: &[MatchRecord], seconds: f64) -> usize {
    let mut maps: Vec<u64> = records
        .iter()
        .filter(|r| r.contact_within(seconds))
        .map(|r| r.map_seed)
        .collect();
    maps.sort_unstable();
    maps.dedup();
    maps.len()
}
