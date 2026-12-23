//! Degrees per second, positive right/up.
use crate::{input::INPUT_FLOATS, math::rad_to_deg, pawn::pitch_limit, world::DT};

#[derive(Clone, Default)]
pub(super) struct Motor {
    request: [f64; 2],
    speed: [f64; 2],
    pub pitch: f64,
    pub rate: f64,
    pub last: Option<(u64, [f32; INPUT_FLOATS])>,
}

fn limit([x, y]: [f64; 2], cap: f64) -> [f64; 2] {
    let length = (x * x + y * y).sqrt();
    if length > cap {
        [x * cap / length, y * cap / length]
    } else {
        [x, y]
    }
}

impl Motor {
    pub fn state(&self) -> [f32; 4] {
        let [x, y] = self.request;
        let [u, v] = self.speed;
        [x, y, u, v].map(|a| {
            if self.rate > 0.0 {
                (a / self.rate) as f32
            } else {
                0.0
            }
        })
    }

    pub fn advance(
        &mut self,
        tick: u64,
        mut cmd: [f32; INPUT_FLOATS],
        inertia: bool,
    ) -> [f32; INPUT_FLOATS] {
        let rate = self.rate.max(0.0);
        self.request = limit([cmd[2] as f64, cmd[3] as f64], 1.0).map(|a| a * rate);
        let old = self.speed;
        let delta = limit([self.request[0] - old[0], self.request[1] - old[1]], 180.0);
        self.speed = if inertia {
            limit([old[0] + delta[0], old[1] + delta[1]], rate)
        } else {
            self.request
        };
        for i in 0..2 {
            let mut v = if inertia {
                (old[i] + self.speed[i]) * 0.5
            } else {
                self.speed[i]
            };
            if i == 1 {
                let lo = rad_to_deg(-pitch_limit() - self.pitch) / DT;
                let hi = rad_to_deg(pitch_limit() - self.pitch) / DT;
                v = v.clamp(lo, hi);
                if (v >= hi && self.speed[i] > 0.0) || (v <= lo && self.speed[i] < 0.0) {
                    self.speed[i] = 0.0;
                }
            }
            cmd[2 + i] = if rate > 0.0 { (v / rate) as f32 } else { 0.0 };
        }
        self.last = Some((tick, cmd));
        cmd
    }
}

#[test]
fn partial_request_and_reversal() {
    let mut m = Motor {
        rate: 1080.,
        ..Default::default()
    };
    let mut cmd = [0.; INPUT_FLOATS];
    cmd[2] = 0.05;
    assert_eq!(m.advance(0, cmd, true)[2], 0.025);
    cmd[2] = -1.;
    m.advance(1, cmd, true);
    assert!((m.speed[0] + 126.).abs() < 1e-4);
}
