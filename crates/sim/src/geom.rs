//! Exact distance and ray queries for capsules, oriented boxes and spheres.

use crate::level::Obb;
use crate::math::Vec3;

/// Signed separation between two shapes. `normal` points from the other shape
/// toward the query shape; `distance` is negative when they overlap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Separation {
    pub distance: f64,
    pub normal: Vec3,
    /// Closest point on the other shape.
    pub point: Vec3,
}

#[inline]
fn axis(v: Vec3, i: usize) -> f64 {
    match i {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[inline]
fn excess(x: f64, h: f64) -> f64 {
    if x > h {
        x - h
    } else if x < -h {
        x + h
    } else {
        0.0
    }
}

fn sq_dist_point_aabb(p: Vec3, h: Vec3) -> f64 {
    let (a, b, c) = (excess(p.x, h.x), excess(p.y, h.y), excess(p.z, h.z));
    a * a + b * b + c * c
}

/// Squared distance from segment `a + s d` (s in [0, 1]) to the box
/// [-h, h], and the minimising parameter. The objective is a convex piecewise
/// quadratic, minimised exactly on each piece between breakpoints.
pub fn segment_aabb(a: Vec3, d: Vec3, h: Vec3) -> (f64, f64) {
    let mut bps = [0.0f64; 8];
    let mut n = 0;
    bps[n] = 0.0;
    n += 1;
    bps[n] = 1.0;
    n += 1;
    for i in 0..3 {
        let (ai, di, hi) = (axis(a, i), axis(d, i), axis(h, i));
        if di != 0.0 {
            for b in [-hi, hi] {
                let s = (b - ai) / di;
                if s > 0.0 && s < 1.0 {
                    bps[n] = s;
                    n += 1;
                }
            }
        }
    }
    // Insertion sort keeps this allocation-free and deterministic.
    for i in 1..n {
        let mut j = i;
        while j > 0 && bps[j - 1] > bps[j] {
            bps.swap(j - 1, j);
            j -= 1;
        }
    }
    let f = |s: f64| sq_dist_point_aabb(a + d * s, h);
    let mut best_s = 0.0;
    let mut best = f(0.0);
    let consider = |s: f64, best: &mut f64, best_s: &mut f64| {
        let v = f(s);
        if v < *best {
            *best = v;
            *best_s = s;
        }
    };
    for k in 0..n - 1 {
        let (s0, s1) = (bps[k], bps[k + 1]);
        consider(s1, &mut best, &mut best_s);
        if s1 <= s0 {
            continue;
        }
        let mid = 0.5 * (s0 + s1);
        let (mut qa, mut qb) = (0.0, 0.0);
        for i in 0..3 {
            let (ai, di, hi) = (axis(a, i), axis(d, i), axis(h, i));
            let x = ai + mid * di;
            let c = if x > hi {
                ai - hi
            } else if x < -hi {
                ai + hi
            } else {
                continue;
            };
            qa += di * di;
            qb += 2.0 * c * di;
        }
        if qa > 0.0 {
            let s = (-qb / (2.0 * qa)).clamp(s0, s1);
            consider(s, &mut best, &mut best_s);
        }
    }
    (best, best_s)
}

#[inline]
fn clamp_to_box(p: Vec3, h: Vec3) -> Vec3 {
    Vec3::new(
        p.x.clamp(-h.x, h.x),
        p.y.clamp(-h.y, h.y),
        p.z.clamp(-h.z, h.z),
    )
}

/// Separation of a capsule (segment `p0`-`p1`, radius `r`) from an oriented
/// box with rounded edges (the box shrunk by `convex_radius`, then inflated
/// by it again).
pub fn capsule_obb(p0: Vec3, p1: Vec3, r: f64, b: &Obb) -> Separation {
    let rc = b.convex_radius;
    let half = b.half - Vec3::new(rc, rc, rc);
    let a = b.to_local(p0);
    let d = b.basis.to_local(p1 - p0);
    let (d2, s) = segment_aabb(a, d, half);
    if d2 > 1e-24 {
        let p = a + d * s;
        let q = clamp_to_box(p, half);
        let len = d2.sqrt();
        let n = (p - q) / len;
        return Separation {
            distance: len - r - rc,
            normal: b.basis.to_world(n),
            point: b.center + b.basis.to_world(q + n * rc),
        };
    }
    let r = r + rc;
    let b = &Obb { half, ..*b };
    // Segment touches or enters the box: push out along the cheapest face axis.
    let mut best = (f64::INFINITY, Vec3::ZERO);
    for i in 0..3 {
        let (lo, hi) = {
            let (x0, x1) = (axis(a, i), axis(a + d, i));
            (x0.min(x1), x0.max(x1))
        };
        let h = axis(b.half, i);
        let e = match i {
            0 => Vec3::X,
            1 => Vec3::UP,
            _ => Vec3::Z,
        };
        let plus = h - lo;
        let minus = hi + h;
        if plus < best.0 {
            best = (plus, e);
        }
        if minus < best.0 {
            best = (minus, -e);
        }
    }
    let mid = a + d * 0.5;
    Separation {
        distance: -best.0 - r,
        normal: b.basis.to_world(best.1),
        point: b.center + b.basis.to_world(clamp_to_box(mid, b.half)),
    }
}

/// Closest points between segments `p1`-`q1` and `p2`-`q2` (Ericson 5.1.9).
pub fn closest_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    const EPS: f64 = 1e-12;
    let (s, t);
    if a <= EPS && e <= EPS {
        return (p1, p2);
    }
    if a <= EPS {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= EPS {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s0 = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t0 = 0.0;
                s0 = (-c / a).clamp(0.0, 1.0);
            } else if t0 > 1.0 {
                t0 = 1.0;
                s0 = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = s0;
            t = t0;
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Separation of capsule A from capsule B; normal points from B toward A.
pub fn capsule_capsule(a0: Vec3, a1: Vec3, ra: f64, b0: Vec3, b1: Vec3, rb: f64) -> Separation {
    let (pa, pb) = closest_segments(a0, a1, b0, b1);
    let diff = pa - pb;
    let len = diff.length();
    let normal = if len > 1e-12 { diff / len } else { Vec3::Z };
    Separation {
        distance: len - ra - rb,
        normal,
        point: pb + normal * rb,
    }
}

/// Ray hit: distance along the unit direction and surface normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub t: f64,
    pub normal: Vec3,
}

/// Ray against an oriented box (slab test). Rays starting inside report no hit.
pub fn ray_obb(o: Vec3, dir: Vec3, max_t: f64, b: &Obb) -> Option<RayHit> {
    let lo = b.to_local(o);
    let ld = b.basis.to_local(dir);
    let mut t_enter = f64::NEG_INFINITY;
    let mut t_exit = f64::INFINITY;
    let mut enter_axis = Vec3::ZERO;
    for i in 0..3 {
        let (oi, di, hi) = (axis(lo, i), axis(ld, i), axis(b.half, i));
        let e = match i {
            0 => Vec3::X,
            1 => Vec3::UP,
            _ => Vec3::Z,
        };
        if di.abs() < 1e-15 {
            if oi < -hi || oi > hi {
                return None;
            }
            continue;
        }
        let mut t0 = (-hi - oi) / di;
        let mut t1 = (hi - oi) / di;
        let mut n = -e;
        if t0 > t1 {
            core::mem::swap(&mut t0, &mut t1);
            n = e;
        }
        if t0 > t_enter {
            t_enter = t0;
            enter_axis = n;
        }
        t_exit = t_exit.min(t1);
        if t_enter > t_exit {
            return None;
        }
    }
    if t_enter < 0.0 || t_enter > max_t {
        return None;
    }
    Some(RayHit {
        t: t_enter,
        normal: b.basis.to_world(enter_axis),
    })
}

pub fn ray_sphere(o: Vec3, dir: Vec3, max_t: f64, c: Vec3, r: f64) -> Option<RayHit> {
    let oc = o - c;
    let b = oc.dot(dir);
    let cc = oc.dot(oc) - r * r;
    let h = b * b - cc;
    if h < 0.0 {
        return None;
    }
    let t = -b - h.sqrt();
    if t < 0.0 || t > max_t {
        return None;
    }
    Some(RayHit {
        t,
        normal: (oc + dir * t) / r,
    })
}

/// Ray against a capsule with segment `a`-`b` and radius `r`.
pub fn ray_capsule(o: Vec3, dir: Vec3, max_t: f64, a: Vec3, b: Vec3, r: f64) -> Option<RayHit> {
    let ba = b - a;
    let oa = o - a;
    let baba = ba.dot(ba);
    let bard = ba.dot(dir);
    let baoa = ba.dot(oa);
    let rdoa = dir.dot(oa);
    let oaoa = oa.dot(oa);
    let qa = baba - bard * bard;
    let qb = baba * rdoa - baoa * bard;
    let qc = baba * oaoa - baoa * baoa - r * r * baba;
    let mut best: Option<RayHit> = None;
    if qa.abs() > 1e-15 {
        let h = qb * qb - qa * qc;
        if h >= 0.0 {
            let t = (-qb - h.sqrt()) / qa;
            let y = baoa + t * bard;
            if y > 0.0 && y < baba && t >= 0.0 && t <= max_t {
                let n = (oa + dir * t - ba * (y / baba)) / r;
                best = Some(RayHit { t, normal: n });
            }
        }
    }
    for c in [a, b] {
        if let Some(h) = ray_sphere(o, dir, max_t, c, r) {
            if best.is_none_or(|b| h.t < b.t) {
                best = Some(h);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::SurfaceKind;
    use crate::math::Basis;

    fn unit_box() -> Obb {
        Obb {
            id: 0,
            center: Vec3::ZERO,
            half: Vec3::new(1.0, 1.0, 1.0),
            basis: Basis::IDENTITY,
            convex_radius: 0.0,
            kind: SurfaceKind::Cover,
            flags: 0,
            no_mantle: false,
        }
    }

    #[test]
    fn segment_above_box() {
        let b = unit_box();
        let s = capsule_obb(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 3.0, 0.0), 0.5, &b);
        assert!((s.distance - 0.5).abs() < 1e-12);
        assert!((s.normal - Vec3::UP).length() < 1e-12);
    }

    #[test]
    fn segment_past_edge_gives_rounded_normal() {
        let b = unit_box();
        let s = capsule_obb(Vec3::new(1.3, 1.4, 0.0), Vec3::new(1.3, 3.0, 0.0), 0.5, &b);
        let n = Vec3::new(0.3, 0.4, 0.0).normalized();
        assert!((s.normal - n).length() < 1e-12);
        assert!((s.distance - 0.0).abs() < 1e-12);
    }

    #[test]
    fn diagonal_segment_matches_brute_force() {
        let b = Obb {
            basis: Basis::from_euler_deg(10.0, 25.0, 5.0),
            ..unit_box()
        };
        let (p0, p1) = (Vec3::new(-2.0, 0.3, 1.7), Vec3::new(2.5, 1.9, 1.2));
        let s = capsule_obb(p0, p1, 0.0, &b);
        let mut brute = f64::INFINITY;
        for i in 0..=20000 {
            let p = p0 + (p1 - p0) * (i as f64 / 20000.0);
            let l = b.to_local(p);
            brute = brute.min(sq_dist_point_aabb(l, b.half).sqrt());
        }
        assert!(
            (s.distance - brute).abs() < 1e-6,
            "{} vs {}",
            s.distance,
            brute
        );
    }

    #[test]
    fn penetrating_segment_pushes_out_shortest_axis() {
        let b = unit_box();
        let s = capsule_obb(Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.0, 2.0, 0.0), 0.25, &b);
        assert!((s.normal - Vec3::UP).length() < 1e-12);
        assert!((s.distance + 0.1 + 0.25).abs() < 1e-12);
    }

    #[test]
    fn rays() {
        let b = unit_box();
        let h = ray_obb(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0,
            &b,
        )
        .unwrap();
        assert!((h.t - 4.0).abs() < 1e-12 && (h.normal - Vec3::Z).length() < 1e-12);
        let c = ray_capsule(
            Vec3::new(5.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            100.0,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
            0.4,
        )
        .unwrap();
        assert!((c.t - 4.6).abs() < 1e-12);
        let top = ray_capsule(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            100.0,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
            0.4,
        )
        .unwrap();
        assert!((top.t - 3.1).abs() < 1e-12);
    }
}
