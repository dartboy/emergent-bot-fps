//! Controlled probes only. Test geometry, target motion and hits are private
//! to the harness. An external policy gets the same tensors as in a match.
use super::*;
use crate::bot::{Bot, BotConfig};

#[derive(Default)]
pub struct Stats {
    pub shots: usize,
    pub hits: usize,
    pub misses: usize,
    pub silent: usize,
    pub attacker: usize,
    pub head: usize,
    pub body: usize,
    pub timeout: usize,
}

#[derive(Clone, Copy)]
pub enum Probe {
    Surprise(u64),
    Reversal,
    Doorway,
}

pub fn trial(
    seed: u64,
    config: BotConfig,
    probe: Probe,
    d: f64,
    stats: &mut Stats,
    answer: &mut impl FnMut(&mut Bot),
) {
    let mut w = World::new(WorldConfig {
        seed,
        populate: false,
        ..Default::default()
    });
    w.level.boxes.truncate(5); // floor and perimeter
    w.pickups.clear();
    let surprise = matches!(probe, Probe::Surprise(_));
    let z = if surprise { -10. } else { 10. };
    let target_z = if surprise { z + d } else { z - d };
    if matches!(probe, Probe::Doorway) {
        // Two walls leave a two-metre opening one metre before the crossing.
        for sign in [-1., 1.] {
            let mut wall = w.level.boxes[1];
            wall.id = w.level.boxes.len() as u32;
            wall.center = Vec3::new(sign * 6., 2., target_z + 1.);
            wall.half = Vec3::new(5., 2., 0.1);
            w.level.boxes.push(wall);
        }
    }
    w.add_pawn(
        PawnKind::Player,
        ControllerSpec::External,
        Vec3::new(0., 0.05, z),
        0.,
    );
    w.add_pawn(
        PawnKind::Dummy,
        ControllerSpec::External,
        Vec3::new(0., 0.05, target_z),
        0.,
    );
    if !surprise {
        w.pawns[1].health = 1e6;
    }
    let mut b = Bot::new(seed, 0, config);
    let mut cmd = [0.; 20];
    let mut shots = 0;
    let mut hits = 0;
    let sign = if seed % 2 == 0 { 1. } else { -1. };
    let reverse = 48 + seed % 6;
    let end = match probe {
        Probe::Reversal => reverse + 30,
        Probe::Doorway => 96,
        _ => 120,
    };
    for t in 0..end {
        // Target rail at 5 m/s. Vary the reversal relative to decision ticks.
        let x = match probe {
            Probe::Reversal => 2. - (reverse.abs_diff(t) as f64) / 12.,
            Probe::Doorway => (t as f64 - 48.) / 12.,
            _ => 0.,
        };
        w.pawns[1].body.position.x = sign * x;
        if b.capture(&w) && b.awaiting().is_some() {
            answer(&mut b);
        }
        cmd[..10].copy_from_slice(&b.command(t));
        if !surprise {
            // Hold the firing position without touching aim or the trigger.
            cmd[..2].fill(0.);
            cmd[6..9].fill(0.);
        }
        w.step(&cmd, &[]);
        if let Probe::Surprise(percent) = probe {
            // Fixed 600 rpm, one deliberate miss per five shots at 80%.
            // Rotate the miss through the burst. Resolve the defender first.
            if t % 6 == 0 && !w.pawn(1).dead {
                let at = w.pawn(1).eye_position();
                w.events.push(Event {
                    actor: 1,
                    kind: EventKind::Sound {
                        kind: SoundKind::Gunshot,
                        at,
                    },
                });
                if percent == 100 || (seed + t / 6) % 5 != 0 {
                    damage(
                        &mut w.pawns[0],
                        w.tuning.damage,
                        Some(1),
                        Some(at),
                        t,
                        &w.tuning,
                        &mut w.events,
                    );
                }
            }
        }
        b.after_step(&w);
        if matches!(probe, Probe::Reversal) && t < reverse {
            continue;
        }
        for e in w.events().iter().filter(|e| e.actor == 0) {
            match e.kind {
                EventKind::Fired { .. } => shots += 1,
                EventKind::Hit {
                    headshot, killed, ..
                } => {
                    hits += 1;
                    if killed {
                        if headshot {
                            stats.head += 1;
                        } else {
                            stats.body += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        if w.pawn(0).dead {
            stats.attacker += 1;
            break;
        }
        if w.pawn(1).dead {
            break;
        }
    }
    stats.timeout += usize::from(surprise && !w.pawn(0).dead && !w.pawn(1).dead);
    stats.shots += shots;
    stats.hits += hits;
    stats.silent += usize::from(shots == 0);
    stats.misses += usize::from(shots > hits);
}
