//! Five packed captures suffice even at the longest delay.
use super::{features::PrevObs, senses::Senses};
use crate::{
    rng::{Rng, StreamKind},
    vision::{OBSERVATION_BYTES, PLANE_BYTES},
};
use std::collections::VecDeque;

#[derive(Clone)]
pub(super) struct Frame {
    pub pose: PrevObs,
    pub ads: f64,
    pub senses: Senses,
    pub planes: Vec<u8>,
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
    pub fn push(&mut self, pose: PrevObs, ads: f64, senses: &Senses, planes: &[u8], delayed: bool) {
        if !delayed {
            self.delay = 0;
        } else if pose.tick >= self.next {
            let target = 2 + (self.rng.next_u64() % 3) as usize;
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
            pose,
            ads,
            senses: senses.clone(),
            planes: buf,
        });
    }
    pub fn delivered(&self) -> Option<&Frame> {
        self.frames.iter().rev().nth(self.delay)
    }
}
