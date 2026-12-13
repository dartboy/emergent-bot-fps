//! Per-tick control state, ported from `scripts/input/input_state.gd`.
//!
//! Layout of the ten floats (stable, shared with recordings and the policy):
//! `[move.x, move.y, look.x, look.y, fire, ads, jump, crouch, sprint, reload]`
//!
//! - move: x = strafe right (+), y = forward (+), length <= 1.
//! - look: signed fraction of `max_turn_rate` (1080°/s, 18° per tick).
//!   x = turn right (+), y = look up (+). Pitch is positive up, as in Godot.
//! - buttons: held levels, not edges; the pawn derives edges itself.
//!
//! `look_assist` (gamepad aim assist) is stored separately from intent and is
//! not one of the ten floats.

pub const INPUT_FLOATS: usize = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputState {
    pub move_x: f64,
    pub move_y: f64,
    pub look_x: f64,
    pub look_y: f64,
    pub assist_x: f64,
    pub assist_y: f64,
    pub fire: bool,
    pub ads: bool,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub reload: bool,
}

/// Non-finite becomes zero, and -0 becomes +0: JSON writes -0 as 0, so a
/// recorded command would otherwise replay with different state-hash bits.
#[inline]
fn finite(v: f32) -> f64 {
    if v.is_finite() {
        v as f64 + 0.0
    } else {
        0.0
    }
}

#[inline]
fn clamp1(v: f64) -> f64 {
    v.clamp(-1.0, 1.0)
}

impl InputState {
    /// Validate ten floats: non-finite values become zero, move is limited to
    /// the unit disk, look is clamped to [-1, 1], buttons are `> 0.5`.
    pub fn from_array(a: &[f32]) -> InputState {
        assert!(a.len() >= INPUT_FLOATS);
        let (mut mx, mut my) = (finite(a[0]), finite(a[1]));
        let len = (mx * mx + my * my).sqrt();
        if len > 1.0 {
            mx /= len;
            my /= len;
        }
        InputState {
            move_x: mx,
            move_y: my,
            look_x: clamp1(finite(a[2])),
            look_y: clamp1(finite(a[3])),
            assist_x: 0.0,
            assist_y: 0.0,
            fire: finite(a[4]) > 0.5,
            ads: finite(a[5]) > 0.5,
            jump: finite(a[6]) > 0.5,
            crouch: finite(a[7]) > 0.5,
            sprint: finite(a[8]) > 0.5,
            reload: finite(a[9]) > 0.5,
        }
    }

    pub fn with_assist(mut self, x: f32, y: f32) -> InputState {
        self.assist_x = clamp1(finite(x));
        self.assist_y = clamp1(finite(y));
        self
    }

    pub fn to_array(&self) -> [f32; INPUT_FLOATS] {
        let b = |v: bool| if v { 1.0 } else { 0.0 };
        [
            self.move_x as f32,
            self.move_y as f32,
            self.look_x as f32,
            self.look_y as f32,
            b(self.fire),
            b(self.ads),
            b(self.jump),
            b(self.crouch),
            b(self.sprint),
            b(self.reload),
        ]
    }

    /// Intent plus assist, clamped per axis.
    pub fn total_look(&self) -> (f64, f64) {
        (
            clamp1(self.look_x + self.assist_x),
            clamp1(self.look_y + self.assist_y),
        )
    }

    /// Only the look part of this input (what a dead pawn still applies).
    pub fn look_only(&self) -> InputState {
        InputState {
            look_x: self.look_x,
            look_y: self.look_y,
            assist_x: self.assist_x,
            assist_y: self.assist_y,
            ..Default::default()
        }
    }

    pub fn buttons_bits(&self) -> u8 {
        (self.fire as u8)
            | (self.ads as u8) << 1
            | (self.jump as u8) << 2
            | (self.crouch as u8) << 3
            | (self.sprint as u8) << 4
            | (self.reload as u8) << 5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation() {
        let s = InputState::from_array(&[3.0, 4.0, 2.0, f32::NAN, 0.6, 0.5, 1.0, 0.0, 0.0, 1.0]);
        assert!((s.move_x - 0.6).abs() < 1e-7 && (s.move_y - 0.8).abs() < 1e-7);
        assert_eq!((s.look_x, s.look_y), (1.0, 0.0));
        assert!(s.fire && !s.ads && s.jump && s.reload);
        let r = InputState::from_array(&s.to_array());
        assert_eq!(r.buttons_bits(), s.buttons_bits());
        let z = InputState::from_array(&[-0.0; 10]).with_assist(-0.0, -0.0);
        assert!([z.move_x, z.move_y, z.look_x, z.look_y, z.assist_x, z.assist_y]
            .iter()
            .all(|v| v.to_bits() == 0));
    }
}
