//! Encounter survey (DECISIONS, "Encounter survey"): scripted classic bots
//! must find and shoot each other on generated maps within the training
//! match length.

use sim::mapgen::MapProfile;
use sim::survey;

const STANDARD_MAPS: std::ops::Range<u64> = 100..124;
/// The pool and league `match_seconds` (DECISIONS, "Encounter survey").
const MATCH_SECONDS: f64 = 60.0;

/// The gate: at the training match length, classic bots fire on at least
/// 20 of the 24 standard maps (one world seed each). Debug builds are too
/// slow; the release run is authoritative.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn scripted_bots_meet_on_most_maps() {
    let maps: Vec<u64> = STANDARD_MAPS.collect();
    let recs = survey::survey(MapProfile::Standard, &maps, &[7], MATCH_SECONDS);
    let contact = survey::maps_with_contact(&recs, MATCH_SECONDS);
    let missed: Vec<u64> = recs
        .iter()
        .filter(|r| r.first_shot.is_none())
        .map(|r| r.map_seed)
        .collect();
    assert!(
        contact >= 20,
        "{contact}/24 maps with a shot; no contact on {missed:?}"
    );
}

/// The table in DECISIONS: `cargo test --release -p sim --test encounter -- --ignored --nocapture`.
#[test]
#[ignore]
fn encounter_survey_table() {
    let maps: Vec<u64> = STANDARD_MAPS.collect();
    let seeds = [7, 8, 9];
    for profile in [MapProfile::Standard, MapProfile::Training] {
        let t = std::time::Instant::now();
        let recs = survey::survey(profile, &maps, &seeds, 180.0);
        eprintln!(
            "{} ({:.0} s to survey)",
            profile.name(),
            t.elapsed().as_secs_f64()
        );
        eprintln!("  seconds | maps with a shot (seed 7) | maps with a shot (any of 3) | matches with a shot | matches with a kill | mean kills");
        for secs in [60.0, 90.0, 120.0, 180.0] {
            let first: Vec<_> = recs.iter().filter(|r| r.world_seed == 7).cloned().collect();
            let shot = recs.iter().filter(|r| r.contact_within(secs)).count();
            let kill = recs.iter().filter(|r| r.kills_within(secs) > 0).count();
            let kills: usize = recs.iter().map(|r| r.kills_within(secs)).sum();
            eprintln!(
                "  {secs:>7} | {:>2}/{} | {:>2}/{} | {:>2}/{} | {:>2}/{} | {:.2}",
                survey::maps_with_contact(&first, secs),
                maps.len(),
                survey::maps_with_contact(&recs, secs),
                maps.len(),
                shot,
                recs.len(),
                kill,
                recs.len(),
                kills as f64 / recs.len() as f64
            );
        }
        let mut firsts: Vec<f64> = recs.iter().filter_map(|r| r.first_shot).collect();
        firsts.sort_by(f64::total_cmp);
        if !firsts.is_empty() {
            eprintln!(
                "  median time to first shot: {:.1} s",
                firsts[firsts.len() / 2]
            );
        }
    }
}

/// Tagger evidence (reporting only): tags per 60 s match, Tagger vs classic
/// on standard maps, and how often five tags (hunting) happen.
/// `cargo test --release -p sim --test encounter tagger -- --ignored --nocapture`
#[test]
#[ignore]
fn tagger_tags_in_natural_play() {
    use sim::bot::ScriptedPreset::{Classic, Tagger};
    let mut tags = Vec::new();
    let mut hunted = 0;
    for map_seed in STANDARD_MAPS {
        for seed in [7, 8] {
            let r = survey::play_presets(
                [Tagger, Classic],
                MapProfile::Standard,
                map_seed,
                seed,
                MATCH_SECONDS,
            );
            tags.push(r.tags);
            hunted += r.hunted as u32;
        }
    }
    tags.sort_unstable();
    let mean = tags.iter().sum::<u32>() as f64 / tags.len() as f64;
    eprintln!(
        "tagger vs classic, {} matches of {MATCH_SECONDS} s: mean {mean:.2} tags, median {}, max {}, five tags (hunting) in {hunted}",
        tags.len(),
        tags[tags.len() / 2],
        tags[tags.len() - 1]
    );
}
