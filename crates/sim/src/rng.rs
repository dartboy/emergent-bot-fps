//! Seeded random streams. Each actor owns independent streams derived from the
//! world seed, a stream kind and the actor ID, so adding a draw in one system
//! never shifts another system's sequence.

/// Version of the stream algorithm and derivation, recorded in manifests.
pub const RNG_STREAM_VERSION: &str = "splitmix64-v1";
// The map generator's version (`gen_v2`) lives with it: `crate::MAPGEN_VERSION`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum StreamKind {
    /// Scripted-controller timing.
    Script = 1,
    /// Gameplay randomness: weapon spread and recoil.
    Weapon = 2,
    /// Map generation (`mapgen`); keyed by the map seed, actor 0.
    MapGen = 3,
    /// Bot action sampling (`bot::action`), per actor.
    Policy = 4,
    /// Logits of the random stand-in policy (`bot::policy`), per actor.
    PolicyRandom = 5,
    /// Spawn and respawn choices on generated maps (`World`), actor 0, keyed
    /// by tick.
    Spawn = 6,
    Perception = 7,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_state(state: u64) -> Self {
        Rng { state }
    }

    /// Stream for (world seed, kind, actor).
    pub fn stream(seed: u64, kind: StreamKind, actor: u32) -> Self {
        let mut s = seed;
        let a = splitmix64(&mut s);
        let mut t = a
            ^ (kind as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (actor as u64).wrapping_mul(0xABC9_8388_FB8F_AC03);
        let state = splitmix64(&mut t);
        Rng { state }
    }

    pub fn state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    /// Uniform in [0, 1).
    #[inline]
    pub fn randf(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in [a, b).
    #[inline]
    pub fn randf_range(&mut self, a: f64, b: f64) -> f64 {
        a + self.randf() * (b - a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_independent_and_reproducible() {
        let mut a = Rng::stream(7, StreamKind::Script, 1);
        let mut b = Rng::stream(7, StreamKind::Weapon, 1);
        let mut c = Rng::stream(7, StreamKind::Script, 1);
        let va: Vec<u64> = (0..4).map(|_| a.next_u64()).collect();
        let vb: Vec<u64> = (0..4).map(|_| b.next_u64()).collect();
        let vc: Vec<u64> = (0..4).map(|_| c.next_u64()).collect();
        assert_ne!(va, vb);
        assert_eq!(va, vc);
        let x = a.randf();
        assert!((0.0..1.0).contains(&x));
    }
}
