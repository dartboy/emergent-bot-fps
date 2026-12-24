//! Five packed captures suffice even at the longest delay.
use super::{features::PrevObs, senses::Senses};
use crate::{
    rng::{Rng, StreamKind},
    vision::{OBSERVATION_BYTES, PLANE_BYTES},
};
use std::collections::VecDeque;

#[derive(Clone)]
pub(super) struct Frame {
    pub eye: crate::math::Vec3,
    pub pose: PrevObs,
    pub ads: f64,
    pub senses: Senses,
    pub planes: Vec<u8>,
    /// Damage since the previous capture, until a delivery reports it.
    unreported: f64,
}

#[derive(Clone)]
pub(super) struct History {
    frames: VecDeque<Frame>,
    rng: Rng,
    delay: usize,
    next: u64,
    pub empty: Vec<u8>,
}

impl History {
    pub fn new(seed: u64, actor: u32) -> Self {
        // Packed zero for each signed normal and flow component is 128.
        let mut empty = vec![0; OBSERVATION_BYTES];
        for p in empty[..PLANE_BYTES].chunks_exact_mut(4) {
            p[1..].fill(128);
        }
        for p in empty[PLANE_BYTES..2 * PLANE_BYTES].chunks_exact_mut(4) {
            p[..2].fill(128);
        }
        Self {
            frames: VecDeque::with_capacity(5),
            rng: Rng::stream(seed, StreamKind::Perception, actor),
            delay: 0,
            next: 0,
            empty,
        }
    }
    pub fn reset(&mut self) {
        self.frames.clear();
        self.next = 0;
    }
    pub fn push(
        &mut self,
        eye: crate::math::Vec3,
        pose: PrevObs,
        ads: f64,
        senses: &Senses,
        planes: &[u8],
        delay: Option<[u8; 2]>,
    ) {
        let [min, max] = delay.unwrap_or_default().map(u64::from);
        if delay.is_none() {
            self.delay = 0;
        } else if pose.tick >= self.next {
            let target = (min + self.rng.next_u64() % (max - min + 1)) as usize;
            self.delay = if self.frames.is_empty() {
                target
            } else {
                target.clamp(self.delay.saturating_sub(1), self.delay + 1)
            };
            self.next = pose.tick + 3 * (20 + self.rng.next_u64() % 41);
        }
        let mut buf = if self.frames.len() == 5 {
            self.frames.pop_front().unwrap().planes
        } else {
            Vec::with_capacity(planes.len())
        };
        buf.clear();
        buf.extend_from_slice(planes);
        self.frames.push_back(Frame {
            eye,
            pose,
            ads,
            senses: senses.clone(),
            planes: buf,
            unreported: senses.damage_since_obs,
        });
        // Report each hit once: a skipped frame's damage joins the next
        // delivery, and a repeated frame has none left.
        if let Some(at) = self.frames.len().checked_sub(self.delay + 1) {
            let damage = self
                .frames
                .iter_mut()
                .take(at + 1)
                .map(|f| std::mem::take(&mut f.unreported))
                .sum();
            self.frames[at].senses.damage_since_obs = damage;
        }
    }
    pub fn delivered(&self) -> Option<&Frame> {
        self.frames.iter().rev().nth(self.delay)
    }
}

#[test]
fn damage_is_delivered_exactly_once() {
    let (mut skipped, mut repeated) = (0, 0);
    for seed in 0..8 {
        let mut h = History::new(seed, 0);
        let mut hits = Vec::new();
        let (mut last, mut sum) = (None, 0.0);
        for i in 0..1200usize {
            let mut senses = Senses::default();
            senses.damage_since_obs = (i % 7) as f64;
            hits.push(senses.damage_since_obs);
            let pose = PrevObs {
                tick: 3 * i as u64,
                yaw: 0.0,
                pitch: 0.0,
            };
            h.push(
                crate::math::Vec3::ZERO,
                pose,
                0.0,
                &senses,
                &[],
                Some([2, 4]),
            );
            let Some(f) = h.delivered() else { continue };
            let source = (f.pose.tick / 3) as usize;
            let damage = f.senses.damage_since_obs;
            if let Some(last) = last {
                skipped += usize::from(source > last + 1);
                if source == last {
                    repeated += 1;
                    assert_eq!(damage, 0.0);
                }
            }
            sum += damage;
            assert_eq!(sum, hits[..=source].iter().sum::<f64>());
            last = Some(source);
        }
    }
    assert!(skipped > 0 && repeated > 0);
}
