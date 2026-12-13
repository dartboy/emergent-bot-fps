//! Vector math. All state is f64; transcendental functions go through `libm` so
//! native and wasm32 builds produce identical bits. Rust never fuses multiply-add
//! implicitly, and `sqrt` is correctly rounded on every target.

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub const PI: f64 = core::f64::consts::PI;
pub const TAU: f64 = core::f64::consts::TAU;
/// Tolerance for approximate comparisons.
pub const CMP_EPSILON: f64 = 0.00001;

#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}
#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}
#[inline]
pub fn tan(x: f64) -> f64 {
    libm::tan(x)
}
#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}
#[inline]
pub fn tanh(x: f64) -> f64 {
    libm::tanh(x)
}
/// Natural logarithm.
#[inline]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}
#[inline]
pub fn atan(x: f64) -> f64 {
    libm::atan(x)
}
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}
#[inline]
pub fn floor(x: f64) -> f64 {
    libm::floor(x)
}
/// `acos` with its argument clamped to [-1, 1].
#[inline]
pub fn acos(x: f64) -> f64 {
    if x < -1.0 {
        PI
    } else if x > 1.0 {
        0.0
    } else {
        libm::acos(x)
    }
}
#[inline]
pub fn deg_to_rad(d: f64) -> f64 {
    d * (PI / 180.0)
}
#[inline]
pub fn rad_to_deg(r: f64) -> f64 {
    r * (180.0 / PI)
}
#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
/// Step `from` toward `to` by at most `delta`.
#[inline]
pub fn move_toward(from: f64, to: f64, delta: f64) -> f64 {
    if (to - from).abs() <= delta {
        to
    } else {
        from + (to - from).signum() * delta
    }
}
/// Wrap `value` into [min, max).
#[inline]
pub fn wrapf(value: f64, min: f64, max: f64) -> f64 {
    let range = max - min;
    if range == 0.0 {
        return min;
    }
    value - range * floor((value - min) / range)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const UP: Vec3 = Vec3 {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const X: Vec3 = Vec3 {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Z: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }
    #[inline]
    pub fn dot(self, o: Vec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }
    /// A zero vector stays zero.
    #[inline]
    pub fn normalized(self) -> Vec3 {
        let l = self.length();
        if l == 0.0 {
            Vec3::ZERO
        } else {
            self / l
        }
    }
    /// Remove the component along unit normal `n`.
    #[inline]
    pub fn slide(self, n: Vec3) -> Vec3 {
        self - n * self.dot(n)
    }
    #[inline]
    pub fn horizontal(self) -> Vec3 {
        Vec3::new(self.x, 0.0, self.z)
    }
    pub fn move_toward(self, to: Vec3, delta: f64) -> Vec3 {
        let vd = to - self;
        let len = vd.length();
        if len <= delta || len < CMP_EPSILON {
            to
        } else {
            self + vd / len * delta
        }
    }
    #[inline]
    pub fn lerp(self, to: Vec3, t: f64) -> Vec3 {
        self + (to - self) * t
    }
    pub fn is_zero_approx(self) -> bool {
        self.x.abs() < CMP_EPSILON && self.y.abs() < CMP_EPSILON && self.z.abs() < CMP_EPSILON
    }
    pub fn is_equal_approx(self, o: Vec3) -> bool {
        fn eq(a: f64, b: f64) -> bool {
            if a == b {
                return true;
            }
            let tol = (CMP_EPSILON * a.abs()).max(CMP_EPSILON);
            (a - b).abs() < tol
        }
        eq(self.x, o.x) && eq(self.y, o.y) && eq(self.z, o.z)
    }
    /// Rotation about +Y by `angle`.
    #[inline]
    pub fn rotated_y(self, angle: f64) -> Vec3 {
        let (s, c) = (sin(angle), cos(angle));
        Vec3::new(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }
    /// Rotation about +X by `angle`.
    #[inline]
    pub fn rotated_x(self, angle: f64) -> Vec3 {
        let (s, c) = (sin(angle), cos(angle));
        Vec3::new(self.x, self.y * c - self.z * s, self.y * s + self.z * c)
    }
    /// Rodrigues rotation about a unit axis.
    pub fn rotated(self, axis: Vec3, angle: f64) -> Vec3 {
        let (s, c) = (sin(angle), cos(angle));
        self * c + axis.cross(self) * s + axis * (axis.dot(self) * (1.0 - c))
    }
    /// Spherical interpolation, falling back to `lerp` for degenerate inputs.
    pub fn slerp(self, to: Vec3, weight: f64) -> Vec3 {
        let start_sq = self.length_squared();
        let end_sq = to.length_squared();
        if start_sq == 0.0 || end_sq == 0.0 {
            return self.lerp(to, weight);
        }
        let axis = self.cross(to);
        let axis_sq = axis.length_squared();
        if axis_sq == 0.0 {
            return self.lerp(to, weight);
        }
        let axis = axis / axis_sq.sqrt();
        let start_len = start_sq.sqrt();
        let result_len = lerp(start_len, end_sq.sqrt(), weight);
        let angle = atan2(self.cross(to).length(), self.dot(to));
        self.rotated(axis, angle * weight) * (result_len / start_len)
    }
    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, s: f64) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Div<f64> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn div(self, s: f64) -> Vec3 {
        Vec3::new(self.x / s, self.y / s, self.z / s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    #[inline]
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Vec3) {
        *self = *self - o;
    }
}

/// Orthonormal rotation stored as its three world-space column axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Basis {
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}

impl Basis {
    pub const IDENTITY: Basis = Basis {
        x: Vec3::X,
        y: Vec3::UP,
        z: Vec3::Z,
    };

    /// Rotation by Euler angles in degrees, YXZ order.
    pub fn from_euler_deg(rx: f64, ry: f64, rz: f64) -> Basis {
        let (ax, ay, az) = (deg_to_rad(rx), deg_to_rad(ry), deg_to_rad(rz));
        let rot = |v: Vec3| v.rotated(Vec3::Z, az).rotated_x(ax).rotated_y(ay);
        Basis {
            x: rot(Vec3::X),
            y: rot(Vec3::UP),
            z: rot(Vec3::Z),
        }
    }
    #[inline]
    pub fn to_local(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.dot(self.x), v.dot(self.y), v.dot(self.z))
    }
    #[inline]
    pub fn to_world(&self, v: Vec3) -> Vec3 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_left_is_positive() {
        let fwd = Vec3::new(0.0, 0.0, -1.0).rotated_y(PI / 2.0);
        assert!((fwd.x + 1.0).abs() < 1e-12 && fwd.z.abs() < 1e-12);
    }

    #[test]
    fn ramp_basis_from_pitch() {
        let b = Basis::from_euler_deg(10.0, 0.0, 0.0);
        assert!((b.y.y - 0.98480775).abs() < 1e-7);
        assert!((b.y.z - 0.17364818).abs() < 1e-7);
    }

    #[test]
    fn wrapf_wraps_past_pi() {
        assert!((wrapf(4.0, -PI, PI) - (4.0 - TAU)).abs() < 1e-12);
        assert!((wrapf(-4.0, -PI, PI) - (-4.0 + TAU)).abs() < 1e-12);
    }
}
