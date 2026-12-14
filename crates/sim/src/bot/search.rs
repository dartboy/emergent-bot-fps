//! Search memory for the scripted bots: where to go when nothing is seen,
//! heard or felt.
//!
//! Human-plausible: the bot dead-reckons its own position from its own
//! velocity and heading features (a player knows where they have walked),
//! remembers which 4 m cells it has covered since spawning, and heads first
//! along its spawn facing (toward the opponent's side, as a player knows the
//! map), then toward the least-covered nearby area. It never reads the
//! opponent's position or the map. A waypoint it can't reach (blocked or too
//! slow) is marked so the bot stops pulling toward walls.
//!
//! Without this the stateless classic policy loops through one part of the
//! map, and on a symmetric map both bots can loop without ever meeting
//! (DECISIONS, "Encounter survey").

use super::STATE_SIZE;
use crate::math::{atan2, cos, deg_to_rad, rad_to_deg, sin, wrapf, TAU};
use crate::rng::Rng;

/// Cell size of the coverage grid, metres.
const CELL: f64 = 4.0;
/// Grid side in cells, centred on the spawn (192 m).
const SIDE: usize = 48;
/// First waypoint distance along the spawn facing.
const FIRST_LEG: f64 = 30.0;
/// New waypoints are sampled at these distances.
const LEG: (f64, f64) = (10.0, 28.0);
const CANDIDATES: usize = 12;
/// A waypoint is reached within this distance.
const REACHED: f64 = 3.0;
/// Give up on a waypoint after this many decisions (12 s at 20 Hz).
const PATIENCE: u32 = 240;
/// Give up after this many consecutive blocked decisions (1 s).
const BLOCKED: u32 = 20;
/// Coverage penalty added to a cell whose waypoint was abandoned.
const UNREACHABLE: u16 = 60;

#[derive(Clone)]
pub(super) struct Search {
    rng: Rng,
    /// Dead-reckoned position from the spawn, metres, in a frame where
    /// heading `h` faces `(cos h, sin h)`.
    pos: [f64; 2],
    spawn_heading: Option<f64>,
    coverage: Vec<u16>,
    waypoint: Option<[f64; 2]>,
    age: u32,
    blocked: u32,
}

/// Heading in degrees from the state features; increases turning right,
/// like positive look.
pub(super) fn heading(s: &[f32; STATE_SIZE]) -> f64 {
    -rad_to_deg(atan2(s[4] as f64, s[5] as f64))
}

impl Search {
    pub fn new(rng: Rng) -> Self {
        Search {
            rng,
            pos: [0.0; 2],
            spawn_heading: None,
            coverage: vec![0; SIDE * SIDE],
            waypoint: None,
            age: 0,
            blocked: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pos = [0.0; 2];
        self.spawn_heading = None;
        self.coverage.fill(0);
        self.waypoint = None;
        self.age = 0;
        self.blocked = 0;
    }

    #[cfg(test)]
    pub fn position(&self) -> [f64; 2] {
        self.pos
    }

    fn cell(&self, p: [f64; 2]) -> Option<usize> {
        let half = SIDE as f64 * 0.5;
        let (i, j) = ((p[0] / CELL + half).floor(), (p[1] / CELL + half).floor());
        (i >= 0.0 && j >= 0.0 && i < SIDE as f64 && j < SIDE as f64)
            .then(|| j as usize * SIDE + i as usize)
    }

    /// Coverage around `p` (3 x 3 cells); outside the grid counts as covered.
    fn covered(&self, p: [f64; 2]) -> u32 {
        let mut sum = 0;
        for dj in -1..=1 {
            for di in -1..=1 {
                let q = [p[0] + di as f64 * CELL, p[1] + dj as f64 * CELL];
                sum += self
                    .cell(q)
                    .map_or(u16::MAX as u32, |c| self.coverage[c] as u32);
            }
        }
        sum
    }

    fn pick(&mut self, h: f64) {
        let mut best = (u32::MAX, f64::MAX, self.pos);
        for _ in 0..CANDIDATES {
            let a = self.rng.randf() * TAU;
            let d = self.rng.randf_range(LEG.0, LEG.1);
            let p = [self.pos[0] + d * cos(a), self.pos[1] + d * sin(a)];
            // Ties: prefer the spawn facing (the opponent's side).
            let away = 1.0 - cos(a - deg_to_rad(self.spawn_heading.unwrap_or(h)));
            let key = (self.covered(p), away);
            if (key.0, key.1) < (best.0, best.1) {
                best = (key.0, key.1, p);
            }
        }
        self.waypoint = Some(best.2);
        self.age = 0;
        self.blocked = 0;
    }

    fn abandon(&mut self, h: f64) {
        if let Some(c) = self.waypoint.and_then(|w| self.cell(w)) {
            self.coverage[c] = self.coverage[c].saturating_add(UNREACHABLE);
        }
        self.pick(h);
    }

    /// Integrate one decision and return the turn (degrees, positive =
    /// right) toward the current waypoint. `wall_ahead` counts as blocked.
    pub fn update(&mut self, s: &[f32; STATE_SIZE], wall_ahead: bool) -> f64 {
        let h = heading(s);
        let r = deg_to_rad(h);
        let dt = s[30] as f64 * 0.05;
        let (vr, vf) = (s[0] as f64 * 10.0, s[2] as f64 * 10.0);
        // Right of heading h is heading h + 90°: (-sin h, cos h).
        self.pos[0] += (vf * cos(r) - vr * sin(r)) * dt;
        self.pos[1] += (vf * sin(r) + vr * cos(r)) * dt;
        if let Some(c) = self.cell(self.pos) {
            self.coverage[c] = self.coverage[c].saturating_add(1);
        }
        if self.spawn_heading.is_none() {
            self.spawn_heading = Some(h);
            self.waypoint = Some([
                self.pos[0] + FIRST_LEG * cos(r),
                self.pos[1] + FIRST_LEG * sin(r),
            ]);
        }
        let colliding = s[12] > 0.5;
        self.blocked = if colliding || wall_ahead {
            self.blocked + 1
        } else {
            0
        };
        self.age += 1;
        let w = self.waypoint.expect("set above");
        let (dx, dy) = (w[0] - self.pos[0], w[1] - self.pos[1]);
        if dx.hypot(dy) < REACHED {
            self.pick(h);
        } else if self.age > PATIENCE || self.blocked > BLOCKED {
            self.abandon(h);
        }
        let w = self.waypoint.expect("set above");
        let bearing = rad_to_deg(atan2(w[1] - self.pos[1], w[0] - self.pos[0]));
        wrapf(bearing - h, -180.0, 180.0)
    }
}
