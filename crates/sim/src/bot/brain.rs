//! Private scripted memory. Only the runtime observes round boundaries.
use super::{
    action::intent_logits,
    features::HEARING_AT,
    policy::{scripted_logits_guided, wall_ahead},
    preset::{HOLD, TAG},
    search::{heading as search_heading, Search},
    ScriptedKnobs as Knobs, LOGITS_SIZE, STATE_SIZE,
};
use crate::{
    math::{atan, atan2, cos, deg_to_rad, ln, rad_to_deg, sin, tan, wrapf, TAU},
    rng::{Rng, StreamKind},
    vision::{SENSOR_ADS_VFOV_DEG, SENSOR_SIZE as N, SENSOR_VFOV_DEG},
};

const AREA: usize = N * N;
const TURN: f64 = 54.0;
const MS: u32 = 50;
/// Metres within which a bot with delayed sight doesn't aim down sights.
const HIP_RANGE: f64 = 8.0;
type State = [f32; STATE_SIZE];

#[derive(Clone, Copy)]
struct Target {
    x: f64,
    y: f64,
    distance: f64,
    age: f64,
}

fn target(v: &[f32], s: &State) -> Option<Target> {
    let mask = &v[6 * AREA..7 * AREA];
    let mut at = None;
    for ch in [8, 9] {
        let mut best = 0.3;
        for (i, &value) in v[ch * AREA..(ch + 1) * AREA].iter().enumerate() {
            if value > best {
                best = value;
                at = Some(i);
            }
        }
        if at.is_some_and(|i| mask[i] > 0.5) {
            break;
        }
    }
    // A clipped spot can fall behind cover. Never measure cover as the target.
    let i = at.filter(|&i| mask[i] > 0.5).or_else(|| {
        let centre = at.unwrap_or(AREA / 2 + N / 2);
        (0..AREA).filter(|&i| mask[i] > 0.5).min_by_key(|&i| {
            (i % N).abs_diff(centre % N).pow(2) + (i / N).abs_diff(centre / N).pow(2)
        })
    })?;
    let fov = SENSOR_VFOV_DEG + (SENSOR_ADS_VFOV_DEG - SENSOR_VFOV_DEG) * s[60] as f64;
    let angle = |pixel: usize| {
        rad_to_deg(atan(
            ((pixel as f64 + 0.5) * 2.0 / N as f64 - 1.0) * tan(deg_to_rad(fov) * 0.5),
        ))
    };

    Some(Target {
        x: angle(i % N) - 180. * s[58] as f64,
        y: -angle(i / N) - 180. * s[59] as f64,
        age: 4. * s[57] as f64,
        distance: 5.0 / v[i] as f64 - 5.0,
    })
}

// Three proximity samples below the horizon include low cover and ramp faces.
fn lanes(v: &[f32]) -> [f32; 3] {
    [12, 48, 84].map(|x| {
        let mut sum = 0.0;
        for y in 46..62 {
            for i in x - 4..x + 4 {
                sum += v[y * N + i];
            }
        }
        sum / 128.0
    })
}

#[derive(Clone, Default)]
enum Mode {
    #[default]
    Search,
    Engage,
    Flee {
        left: u32,
        heading: f64,
    },
    Hold {
        left: u32,
        anchor: f64,
    },
}

#[derive(Clone, Default)]
struct Memory {
    mode: Mode,
    tags: u32,
    needs_distance: bool,
    return_heading: Option<f64>,
    hunter: bool,
    previous: Option<Target>,
    velocity: [f64; 2],
    reversal: u32,
    tracking_ms: u32,
    delay: u32,
    ads: bool,
    relocate: u32,
    jump: u32,
    strafe: f64,
    stuck: u32,
}

#[derive(Clone)]
pub(super) struct ScriptedBrain {
    rng: Rng,
    m: Memory,
    search: Search,
    /// Whether turns coast to a stop (`BotConfig::inertia`).
    pub inertia: bool,
}

impl ScriptedBrain {
    pub fn new(seed: u64, actor: u32) -> Self {
        let stream = Rng::stream(seed, StreamKind::PolicyRandom, actor);
        Self {
            rng: Rng::from_state(stream.state() ^ 0x4252_4149_4e5f_7633),
            m: Memory::default(),
            // Its own stream, so search draws never shift the brain's.
            search: Search::new(Rng::from_state(stream.state() ^ 0x5345_4152_4348_5f31)),
            inertia: true,
        }
    }
    pub fn reset(&mut self) {
        self.m = Memory::default();
        self.search.reset();
    }
    /// A Tag round ended while this bot lives: forget tags and modes, keep
    /// the search memory (the bot has not moved).
    pub fn reset_round(&mut self) {
        self.m = Memory::default();
    }
    #[cfg(test)]
    pub fn search_position(&self) -> [f64; 2] {
        self.search.position()
    }
    /// Tags so far this round (Tag mode).
    pub fn tags(&self) -> u32 {
        self.m.tags
    }
    pub fn hunter(&self) -> bool {
        self.m.hunter
    }

    pub fn decide(&mut self, k: Knobs, v: &[f32], s: &State, out: &mut [f32; LOGITS_SIZE]) {
        let hint = self.search.update(s, wall_ahead(v));
        let seen = target(v, s);
        let k = if self.m.hunter { Knobs::default() } else { k };
        if k == Knobs::default() && seen.is_none() {
            self.m.previous = None;
            return scripted_logits_guided(v, s, Some(hint), self.inertia, out);
        }
        let m = &mut self.m;
        let heading = search_heading(s);
        let [left, front, right] = lanes(v);
        let open = if left.min(right) >= front {
            0.0
        } else if left < right {
            -32.0
        } else {
            32.0
        };
        let (sector, &volume) = s[HEARING_AT..HEARING_AT + 8]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let tag = k.engage_mode == TAG;
        if tag {
            if let Some(t) = seen {
                if !matches!(m.mode, Mode::Flee { .. }) {
                    m.return_heading = None;
                }
                if t.distance > k.tag_range_m + 0.5 {
                    m.needs_distance = false;
                }
                if !matches!(m.mode, Mode::Flee { .. })
                    && !m.needs_distance
                    && t.distance <= k.tag_range_m
                {
                    m.tags += 1;
                    m.needs_distance = true;
                    if m.tags >= k.tags_to_hunt {
                        m.hunter = true;
                        return scripted_logits_guided(v, s, Some(hint), self.inertia, out);
                    }
                    m.mode = Mode::Flee {
                        left: k.flee_ms,
                        heading: heading + t.x + 180.0,
                    };
                }
            }
        }
        if k.engage_mode == HOLD {
            if s[31] > 0.0 || volume > 0.6 || matches!(m.mode, Mode::Hold { left: 0, .. }) {
                m.mode = Mode::Search;
                m.relocate = 1200;
            } else if m.relocate == 0
                && !matches!(m.mode, Mode::Hold { .. })
                && left.max(right) > 0.66
            {
                m.mode = Mode::Hold {
                    left: k.hold_relocate_ms,
                    anchor: heading + open,
                };
            }
        }
        let mut mv = [0.0, 0.0];
        let mut look = [0.0, -90.0 * s[3] as f64];
        let mut buttons = [false; 6];
        buttons[5] = s[23] > 0.0 && (s[21] == 0.0 || (seen.is_none() && s[20] < 0.5));
        let mut running = false;
        let mut track = seen;
        match &mut m.mode {
            Mode::Flee {
                left,
                heading: away,
            } => {
                track = None;
                let turn = wrapf(*away - heading, -180.0, 180.0);
                look[0] = if turn.abs() > 35.0 { turn } else { open * 0.4 };
                if turn.abs() <= 35.0 {
                    *away = heading + look[0];
                }
                running = true;
                *left = left.saturating_sub(MS);
                if *left == 0 {
                    // Turn back toward the approach after sprinting out of sight.
                    m.return_heading = Some(*away + 180.0);
                    m.mode = Mode::Search;
                }
            }
            Mode::Hold { left, anchor } => {
                buttons[3] = true;
                let phase = TAU * (k.hold_relocate_ms - *left) as f64 / 3500.0;
                look[0] = wrapf(
                    *anchor - heading + k.hold_scan_deg * 0.5 * sin(phase),
                    -180.0,
                    180.0,
                );
                *left = left.saturating_sub(MS);
            }
            _ if seen.is_some() && m.relocate == 0 => {
                m.mode = Mode::Engage;
                running = tag || k.move_traverse_bias > 0.0;
            }
            _ => {
                m.mode = Mode::Search;
                track = None;
                running = true;
                let cue = if let Some(bearing) = m.return_heading {
                    let error = wrapf(bearing - heading, -180.0, 180.0);
                    if error.abs() <= 10.0 {
                        m.return_heading = None;
                    }
                    error
                } else if m.relocate > 0 {
                    m.relocate = m.relocate.saturating_sub(MS);
                    open * 0.35
                } else if s[32] * s[32] + s[33] * s[33] > 0.01 {
                    rad_to_deg(atan2(s[32] as f64, s[33] as f64))
                } else if volume > 0.05 {
                    wrapf(sector as f64 * 45.0, -180.0, 180.0)
                } else {
                    // The search waypoint; gentle so wall steering still works.
                    hint.clamp(-30.0, 30.0)
                };
                look[0] = if cue.abs() > 10.0 {
                    cue
                } else if m.stuck < 6
                    && k.move_traverse_bias > 0.0
                    && self.rng.randf() < k.move_traverse_bias
                {
                    if front > 0.56 || left.max(right) < 0.5 {
                        0.0
                    } else if left > right {
                        -12.0
                    } else {
                        12.0
                    }
                } else if front > 0.55 {
                    if open < 0.0 {
                        -10.0
                    } else {
                        10.0
                    }
                } else {
                    0.0
                };
            }
        }
        if let Some(t) = track {
            let aim = m.aim(&mut self.rng, k, t, s);
            look = aim;
            if !tag {
                buttons[0] = s[21] > 0.0
                    && (t.x + t.age * m.velocity[0]).abs().max(t.y.abs()) < k.fire_cone_deg
                    && m.trigger(k);
                // Sights narrow the view. Up close, a delayed bot would lose
                // a target that changes direction, so it fires from the hip.
                buttons[1] = m.ads && (s[57] == 0.0 || t.distance > HIP_RANGE);
                if buttons[0] {
                    mv[0] = m.strafe * k.strafe_while_firing;
                }
            }
        } else {
            m.previous = None;
        }
        if running {
            // Back off if a pursuit resumes before we actually separated.
            mv[1] = if tag && m.needs_distance && track.is_some() {
                -0.95
            } else {
                0.95
            };
            buttons[4] = !buttons[0] && !buttons[1];
            m.movement(&mut self.rng, k, s, front, &mut mv, &mut buttons);
        }
        let mut request = look.map(|a| a / TURN);
        super::policy::brake(&mut request, s, self.inertia);
        intent_logits(mv, request, buttons, out);
    }
}

impl Memory {
    fn aim(&mut self, rng: &mut Rng, k: Knobs, t: Target, s: &State) -> [f64; 2] {
        if let Some(last) = self.previous {
            // Compensate camera motion before smoothing the last two intervals.
            let dx = t.x - last.x + TURN * s[6] as f64;
            let dy = t.y - last.y + TURN * s[7] as f64;
            if dx * self.velocity[0] < -0.15 {
                self.reversal = 3;
            }
            // Repeated frames provide no new speed measurement. Skips span two periods.
            let periods = 1. + last.age - t.age;
            if periods > 0. {
                for (v, d) in self.velocity.iter_mut().zip([dx, dy]) {
                    *v = 0.5 * (*v + (d / periods).clamp(-6., 6.));
                }
            }
            self.tracking_ms = self.tracking_ms.saturating_add(MS);
        } else {
            self.velocity = [0.0; 2];
            self.reversal = 0;
            self.tracking_ms = 0;
            self.delay = rng
                .randf_range(k.fire_delay_min_ms as f64, k.fire_delay_max_ms as f64)
                .round() as u32;
            self.ads = rng.randf() < k.ads_chance;
            self.strafe = if rng.randf() < 0.5 { -1.0 } else { 1.0 };
        }
        self.previous = Some(t);
        let extra = if self.reversal > 0 {
            self.reversal -= 1;
            k.overshoot
        } else {
            0.0
        };
        let r = k.aim_noise_deg * (-2.0 * ln(1.0 - rng.randf())).sqrt();
        let a = TAU * rng.randf();
        [
            t.x * (k.aim_gain + extra) + (t.age + k.aim_lead + 1.) * self.velocity[0] + r * cos(a),
            t.y * k.aim_gain + k.aim_lead * self.velocity[1] + r * sin(a),
        ]
    }

    fn trigger(&self, k: Knobs) -> bool {
        self.tracking_ms >= self.delay
            && (k.burst_ms == 0
                || (self.tracking_ms - self.delay) % (k.burst_ms + k.burst_pause_ms) < k.burst_ms)
    }

    fn movement(
        &mut self,
        rng: &mut Rng,
        k: Knobs,
        s: &State,
        front: f32,
        mv: &mut [f64; 2],
        buttons: &mut [bool; 6],
    ) {
        let colliding = s[12] > 0.5;
        self.stuck = if colliding {
            self.stuck.saturating_add(1)
        } else {
            0
        };
        let traverse = front > 0.68 && rng.randf() < k.move_traverse_bias;
        let slide = s[11] > 0.5;
        if self.jump == 0
            && (colliding || traverse || ((s[8] > 0.5 || slide) && rng.randf() < k.move_jump_rate))
        {
            // Hold beyond the 200 ms traversal threshold and release for a fresh edge.
            self.jump = 7;
            self.strafe = if rng.randf() < 0.5 { -1.0 } else { 1.0 };
        }
        if self.jump > 0 {
            buttons[2] = self.jump > 1;
            self.jump -= 1;
            if k.move_jump_rate > 0.0 && !colliding {
                mv[0] = 0.45 * self.strafe;
            }
        } else if slide
            || ((s[10] > 0.5 || s[18] > 0.5) && s[29] == 0.0 && rng.randf() < k.move_slide_rate)
        {
            buttons[3] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::{ScriptedPreset, VISION_SIZE};

    #[test]
    fn hesitant_delays_bursts_and_restarts_after_losing_sight() {
        let mut brain = ScriptedBrain::new(7, 0);
        let mut k = ScriptedPreset::Hesitant.knobs();
        k.fire_delay_max_ms = 300;
        let mut v = vec![0.0; VISION_SIZE];
        let at = AREA / 2 + N / 2;
        v[6 * AREA + at] = 1.0;
        v[8 * AREA + at] = 1.0;
        let mut s = [0.0; STATE_SIZE];
        s[21] = 1.0;
        let mut out = [0.0; LOGITS_SIZE];
        for tick in 0..=20 {
            if tick == 19 {
                v[6 * AREA + at] = 0.0;
            }
            if tick == 20 {
                v[6 * AREA + at] = 1.0;
            }
            brain.decide(k, &v, &s, &mut out);
            assert_eq!(
                out[46] > 0.0,
                (6..11).contains(&tick) || tick == 18,
                "decision {tick}"
            );
        }
    }

    #[test]
    fn camper_leaves_cover_on_damage_or_sound() {
        for signal in [31, HEARING_AT] {
            let mut brain = ScriptedBrain::new(7, 0);
            let k = ScriptedPreset::Camper.knobs();
            let mut v = vec![0.0; VISION_SIZE];
            for row in 46..62 {
                v[row * N..row * N + 20].fill(0.8);
            }
            let mut s = [0.0; STATE_SIZE];
            let mut out = [0.0; LOGITS_SIZE];
            brain.decide(k, &v, &s, &mut out);
            assert!(out[49] > 0.0 && out[1] == 0.0);
            s[signal] = 1.0;
            brain.decide(k, &v, &s, &mut out);
            assert!(out[49] < 0.0 && out[1] > 0.0);
        }
    }

    #[test]
    fn parkour_holds_jump_at_a_face_then_releases() {
        let mut brain = ScriptedBrain::new(7, 0);
        let mut k = ScriptedPreset::Parkour.knobs();
        k.move_traverse_bias = 1.0;
        let mut v = vec![0.0; VISION_SIZE];
        v[..AREA].fill(0.8);
        let mut out = [0.0; LOGITS_SIZE];
        for i in 0..7 {
            brain.decide(k, &v, &[0.0; STATE_SIZE], &mut out);
            assert_eq!(out[48] > 0.0, i < 6);
        }
    }
}
