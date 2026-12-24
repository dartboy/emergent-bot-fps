//! Evidence is restricted to the delivered pixels and the camera that made them.
use super::{perception::Frame, senses::yaw_axes};
use crate::{
    level::{flags, object_class},
    math::{atan2, Vec3},
    vision::{sensor_vfov_deg, SensorCamera, PLANE_BYTES, SENSOR_SIZE as N},
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    pos: Vec3,
    tick: u64,
}
#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct Markers {
    seen: Option<Point>,
    guess: Option<Point>,
    center: Option<Vec3>,
    opponent: bool,
    checked: bool,
    error: f64,
    last_frame: Option<u64>,
    since: u64,
    pub goals: u32,
}

fn distance(b: u8) -> f64 {
    5. * (255. / b as f64 - 1.)
}
fn relative(p: Point, t: u64, eye: Vec3, yaw: f64) -> [f32; 5] {
    let v = (p.pos - eye).rotated_y(-yaw);
    let h = v.horizontal();
    let d = h.normalized();
    [
        (t - p.tick) as f64 / 3600.,
        d.x,
        -d.z,
        atan2(v.y, h.length()) / std::f64::consts::FRAC_PI_2,
        (v.length() / 100.).min(1.),
    ]
    .map(|x| x as f32)
}
impl Markers {
    pub fn points(&self) -> [Option<([f64; 3], u64)>; 2] {
        [self.seen, self.guess].map(|p| p.map(|p| (p.pos.to_array(), p.tick)))
    }

    pub fn clear(&mut self, since: u64, goals: u32) {
        *self = Self {
            since,
            goals,
            ..Default::default()
        }
    }
    pub fn observe(&mut self, frame: Option<&Frame>, t: u64, eye: Vec3, yaw: f64, out: &mut [f32]) {
        self.seen = self.seen.filter(|p| t - p.tick < 3600);
        self.guess = self.guess.filter(|p| t - p.tick < 3600);
        if let Some(f) =
            frame.filter(|f| f.pose.tick >= self.since && Some(f.pose.tick) != self.last_frame)
        {
            self.last_frame = Some(f.pose.tick);
            self.read(f);
        }
        out.fill(0.);
        if let Some(p) = self.seen {
            out[0] = 1.;
            out[1] = self.opponent as u8 as f32;
            out[2] = self.checked as u8 as f32;
            let r = relative(p, t, eye, yaw);
            out[3] = r[0];
            out[4] = ((self.error
                + if self.opponent {
                    (t - p.tick) as f64 / 12.
                } else {
                    0.
                })
                / 10.)
                .min(1.) as f32;
            out[5..9].copy_from_slice(&r[1..]);
        }
        if let Some(p) = self.guess {
            out[9] = 1.;
            out[10..].copy_from_slice(&relative(p, t, eye, yaw));
        }
    }
    fn read(&mut self, f: &Frame) {
        let cam = SensorCamera {
            eye: f.eye,
            yaw: f.pose.yaw,
            pitch: f.pose.pitch,
            vfov_deg: sensor_vfov_deg(f.ads),
        };
        let surface = |i: usize| {
            let b = f.planes[4 * i];
            (b != 0).then(|| cam.eye + cam.ray(i % N, i / N, cam.th()) * distance(b))
        };
        self.center = surface(N / 2 * N + N / 2);
        let pixels = &f.planes[PLANE_BYTES..2 * PLANE_BYTES];
        let kind = |i: usize| {
            if pixels[4 * i + 2] & flags::OPPONENT != 0 {
                2
            } else if pixels[4 * i + 3] == object_class::OBJECTIVE {
                1
            } else {
                0
            }
        };
        let (mut k, mut x, mut y, mut count) = (0, 0, 0, 0);
        for i in 0..N * N {
            let v = kind(i);
            if v == 0 || v < k {
                continue;
            }
            if v > k {
                (k, x, y, count) = (v, 0, 0, 0);
            }
            x += i % N;
            y += i / N;
            count += 1;
        }
        if count > 0 {
            let i = (0..N * N)
                .filter(|&i| kind(i) == k)
                .min_by_key(|&i| {
                    let dx = (i % N * count).abs_diff(x) as u64;
                    let dy = (i / N * count).abs_diff(y) as u64;
                    dx * dx + dy * dy
                })
                .unwrap();
            if let Some(pos) = surface(i) {
                let d = (pos - cam.eye).length();
                self.error = (d + 5.).powi(2) / 2550. + d * cam.th() * 1.415 / N as f64;
                self.opponent = k == 2;
                self.checked = false;
                self.seen = Some(Point {
                    pos,
                    tick: f.pose.tick,
                });
                self.guess = self.seen;
            }
        } else if let Some(p) = self.seen {
            if let Some((x, y)) = cam.project(p.pos) {
                if x >= 0. && y >= 0. && x < N as f64 && y < N as f64 {
                    let b = f.planes[4 * (y as usize * N + x as usize)];
                    self.checked |= b == 0 || distance(b) > (p.pos - cam.eye).length() + self.error;
                }
            }
        }
    }
    pub fn choose(&mut self, action: u8, tick: u64, yaw: f64) {
        let (right, forward) = yaw_axes(yaw);
        let pos = match action {
            1..=8 => self.guess.map(|p| {
                p.pos
                    + [forward, -forward, -right, right][(action as usize - 1) % 4]
                        * if action > 4 { 4. } else { 1. }
            }),
            9 => self.center,
            10 => self.seen.map(|p| p.pos),
            11 => {
                self.guess = None;
                None
            }
            _ => None,
        };
        if let Some(pos) = pos {
            self.guess = Some(Point { pos, tick });
        }
    }
}

#[test]
fn stored_surface_and_choices() {
    use super::{features::PrevObs, perception::History, senses::Senses};
    for delay in [0, 3] {
        for (d, ads, yaw) in [(10., 0., 0.), (20., 1., 1.), (40., 0.5, -2.)] {
            let mut hist = History::new(4, 0);
            let mut m = Markers::default();
            let mut out = [0.; 15];
            let i = N / 2 * N + N / 2;
            let mut pixels = vec![0; crate::vision::OBSERVATION_BYTES];
            let eye = Vec3::UP;
            let cam = SensorCamera {
                eye,
                yaw,
                pitch: 0.2,
                vfov_deg: sensor_vfov_deg(ads),
            };
            let expected = eye + cam.ray(N / 2, N / 2, cam.th()) * d;
            for j in 0..=delay {
                pixels[i * 4] = crate::vision::encode_proximity(d + j as f64);
                pixels[PLANE_BYTES + i * 4 + 2] = flags::OPPONENT;
                let tick = j as u64 * 3;
                let at = eye + Vec3::X * j as f64;
                hist.push(
                    at,
                    PrevObs {
                        tick,
                        yaw: yaw + j as f64,
                        pitch: 0.2,
                    },
                    ads,
                    &Senses::default(),
                    &pixels,
                    Some([delay, delay]),
                );
                m.observe(hist.delivered(), tick, at, yaw, &mut out);
                if j < delay {
                    assert_eq!(out, [0.; 15]);
                }
            }
            let p = m.seen.unwrap();
            assert!((p.pos - expected).length() < (d + 5.).powi(2) / 2500.);
            m.observe(None, 20, Vec3::ZERO, 1., &mut out);
            assert_eq!(m.guess, Some(p));
            for action in 1..=8 {
                m.choose(10, 21, 0.);
                m.choose(action, 22, 0.);
                let delta = m.guess.unwrap().pos - p.pos;
                assert!((delta.length() - if action > 4 { 4. } else { 1. }).abs() < 1e-6);
                assert_eq!(m.seen, Some(p));
            }
            m.choose(11, 23, 0.);
            m.choose(1, 24, 0.);
            assert!(m.guess.is_none());
            m.choose(9, 25, 0.);
            assert_eq!(m.guess.unwrap().pos, p.pos);
            m.observe(None, 3625, eye, yaw, &mut out);
            assert_eq!(out, [0.; 15]);
        }
    }
}

#[test]
fn occlusion_empty_sky_and_reset_are_distinct() {
    use super::{features::PrevObs, perception::History, senses::Senses};
    let i = N / 2 * N + N / 2;
    for delay in [0, 3] {
        let mut h = History::new(7, 0);
        let mut m = Markers::default();
        let mut out = [0.; 15];
        for j in 0..=delay + 3 {
            let mut pixels = vec![0; crate::vision::OBSERVATION_BYTES];
            pixels[4 * i] = [85, 170, 0, 0][usize::from(j.min(3))];
            if j == 0 {
                pixels[PLANE_BYTES + 4 * i + 3] = object_class::OBJECTIVE;
            }
            let tick = u64::from(j) * 3;
            h.push(
                Vec3::ZERO,
                PrevObs {
                    tick,
                    yaw: 0.,
                    pitch: 0.,
                },
                0.,
                &Senses::default(),
                &pixels,
                Some([delay, delay]),
            );
            m.observe(h.delivered(), tick, Vec3::ZERO, 0., &mut out);
            if j < delay {
                assert_eq!(out, [0.; 15]);
                continue;
            }
            match j - delay {
                0 => {
                    assert_eq!(&out[..3], &[1., 0., 0.]);
                }
                1 => {
                    assert!(!m.checked);
                    m.choose(9, tick, 0.);
                    assert!((m.guess.unwrap().pos.length() - 2.5).abs() < 1e-6);
                    m.choose(5, tick, 0.);
                    assert!(m.guess.unwrap().pos.z < -6.);
                }
                2 => {
                    assert!(m.checked);
                    let old = m.guess;
                    m.choose(9, tick, 0.);
                    assert_eq!(m.guess, old);
                    m.choose(10, tick, 0.);
                    assert_eq!(m.guess.unwrap().pos, m.seen.unwrap().pos);
                    m.clear(tick + 1, 1);
                }
                _ => assert_eq!(out, [0.; 15]),
            }
        }
    }
}
