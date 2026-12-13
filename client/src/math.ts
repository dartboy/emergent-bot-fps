// Small column-major mat4 / vec3 helpers (no dependencies).

export type Vec3 = [number, number, number];
export type Mat4 = Float32Array;

export const DEG = Math.PI / 180;

export const clamp = (x: number, lo: number, hi: number) => (x < lo ? lo : x > hi ? hi : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const moveToward = (a: number, b: number, d: number) => (Math.abs(b - a) <= d ? b : a + Math.sign(b - a) * d);
export const wrapAngle = (a: number) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
export const lerpAngle = (a: number, b: number, t: number) => a + wrapAngle(b - a) * t;
export const smoothstep01 = (t: number) => t * t * (3 - 2 * t);

export function mat4(): Mat4 {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

export function multiply(out: Mat4, a: Mat4, b: Mat4): Mat4 {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

/** Perspective with vertical FOV in radians (WebGL clip space). */
export function perspective(out: Mat4, fovy: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan(fovy / 2);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

/** Rotate v about +Y by a (Godot Basis(UP, a)). */
export function rotY(v: Vec3, a: number): Vec3 {
  const s = Math.sin(a), c = Math.cos(a);
  return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
}
/** Rotate v about +X by a. */
export function rotX(v: Vec3, a: number): Vec3 {
  const s = Math.sin(a), c = Math.cos(a);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}
/** Rotate v about +Z by a. */
export function rotZ(v: Vec3, a: number): Vec3 {
  const s = Math.sin(a), c = Math.cos(a);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

/** Basis columns for yaw (about Y) then pitch (about X), like the pawn aim basis. */
export function yawPitchBasis(yaw: number, pitch: number): [Vec3, Vec3, Vec3] {
  const f = (v: Vec3) => rotY(rotX(v, pitch), yaw);
  return [f([1, 0, 0]), f([0, 1, 0]), f([0, 0, 1])];
}

/** Model matrix from basis columns, per-axis scale and translation. */
export function compose(out: Mat4, x: Vec3, y: Vec3, z: Vec3, s: Vec3, t: Vec3): Mat4 {
  out[0] = x[0] * s[0]; out[1] = x[1] * s[0]; out[2] = x[2] * s[0]; out[3] = 0;
  out[4] = y[0] * s[1]; out[5] = y[1] * s[1]; out[6] = y[2] * s[1]; out[7] = 0;
  out[8] = z[0] * s[2]; out[9] = z[1] * s[2]; out[10] = z[2] * s[2]; out[11] = 0;
  out[12] = t[0]; out[13] = t[1]; out[14] = t[2]; out[15] = 1;
  return out;
}

/** World-to-view matrix for a camera at `eye` with orthonormal basis columns. */
export function viewFromBasis(out: Mat4, x: Vec3, y: Vec3, z: Vec3, eye: Vec3): Mat4 {
  out[0] = x[0]; out[4] = x[1]; out[8] = x[2];
  out[1] = y[0]; out[5] = y[1]; out[9] = y[2];
  out[2] = z[0]; out[6] = z[1]; out[10] = z[2];
  out[3] = 0; out[7] = 0; out[11] = 0;
  out[12] = -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]);
  out[13] = -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]);
  out[14] = -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]);
  out[15] = 1;
  return out;
}

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => {
  const l = length(a);
  return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0];
};
/** Apply basis (columns) to a local vector. */
export const applyBasis = (b: [Vec3, Vec3, Vec3], v: Vec3): Vec3 => [
  b[0][0] * v[0] + b[1][0] * v[1] + b[2][0] * v[2],
  b[0][1] * v[0] + b[1][1] * v[1] + b[2][1] * v[2],
  b[0][2] * v[0] + b[1][2] * v[1] + b[2][2] * v[2],
];
