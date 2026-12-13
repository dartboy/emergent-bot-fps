// Placeholder box gun: hip/ADS
// blend, look sway, move bob, fire kick, muzzle flash, sprint tilt, slide cant,
// reload dip. Purely cosmetic and drawn in camera space.

import { Mat4, Vec3, clamp, compose, lerp, mat4, moveToward, multiply, rotX, rotY, rotZ, smoothstep01, wrapAngle } from "./math";

const HIP: Vec3 = [0.22, -0.23, -0.5];
const ADS: Vec3 = [0.0, -0.135, -0.44];
/** Muzzle in gun space. */
export const MUZZLE: Vec3 = [0, 0.04, -0.3];

export interface GunPart {
  model: Mat4;
  color: readonly number[];
  emissive: number;
}

export interface ViewmodelInput {
  yaw: number;
  pitch: number;
  ads: number;
  hspeed: number;
  onFloor: boolean;
  sliding: boolean;
  sprinting: boolean;
  reloading: boolean;
  reloadProgress: number;
  /** Vault, mantle or climb: the weapon is lowered. */
  traversing: boolean;
}

// Boxes in gun space: [center, size, colour]. Sight sits on the ADS line.
const PARTS: [Vec3, Vec3, number[]][] = [
  [[0, 0, -0.07], [0.05, 0.065, 0.26], [0.24, 0.26, 0.3]], // receiver
  [[0, 0.025, -0.25], [0.024, 0.024, 0.1], [0.14, 0.15, 0.17]], // barrel, ends at the muzzle
  [[0, -0.07, 0.02], [0.038, 0.09, 0.045], [0.19, 0.2, 0.23]], // grip
  [[0, -0.065, -0.11], [0.034, 0.08, 0.04], [0.36, 0.37, 0.4]], // magazine
  [[0, 0.042, 0.03], [0.016, 0.02, 0.03], [0.95, 0.55, 0.2]], // rear sight
];

export class Viewmodel {
  private pos: Vec3 = [...HIP];
  private rot: Vec3 = [0, 0, 0];
  private kick = 0;
  private sway = [0, 0];
  private lastYaw = 0;
  private lastPitch = 0;
  private bobT = 0;
  private flashT = 0;
  private flashRot = 0;
  private flashScale = 1;
  /** Gun-space to camera-space transform for this frame. */
  readonly gunToCamera = mat4();

  fired() {
    this.kick = 1;
    this.flashT = 0.045;
    this.flashRot = Math.random() * Math.PI * 2;
    this.flashScale = 0.7 + Math.random() * 0.5;
  }

  update(dt: number, v: ViewmodelInput) {
    const adsS = smoothstep01(v.ads);
    const dyaw = wrapAngle(v.yaw - this.lastYaw);
    const dpitch = v.pitch - this.lastPitch;
    this.lastYaw = v.yaw;
    this.lastPitch = v.pitch;
    let sx = dyaw * 1.6 * (1 - adsS * 0.85);
    let sy = -dpitch * 1.6 * (1 - adsS * 0.85);
    const sl = Math.hypot(sx, sy);
    if (sl > 0.08) {
      sx *= 0.08 / sl;
      sy *= 0.08 / sl;
    }
    const ks = 1 - Math.exp(-14 * dt);
    this.sway = [lerp(this.sway[0], sx, ks), lerp(this.sway[1], sy, ks)];

    if (v.onFloor && !v.sliding) this.bobT += dt * v.hspeed * 1.6;
    const bobAmt = clamp(v.hspeed / 7, 0, 1.2) * (1 - adsS * 0.9) * 0.012;
    this.kick = moveToward(this.kick, 0, dt * 14);
    const kickScale = lerp(1, 0.45, adsS);
    const pos: Vec3 = [
      lerp(HIP[0], ADS[0], adsS) + Math.sin(this.bobT) * bobAmt + this.sway[0] * 0.5,
      lerp(HIP[1], ADS[1], adsS) - Math.abs(Math.cos(this.bobT)) * bobAmt + this.sway[1] * 0.5,
      lerp(HIP[2], ADS[2], adsS) + this.kick * 0.045 * kickScale,
    ];
    const rot: Vec3 = [this.kick * 0.06 * kickScale + this.sway[1] * 1.2, this.sway[0] * 1.5, this.sway[0] * 0.8];
    if (v.sprinting) {
      rot[0] -= 0.35;
      rot[1] += 0.45;
    }
    if (v.sliding) rot[2] += 0.35;
    if (v.traversing) {
      pos[1] -= 0.16;
      rot[0] -= 0.7;
      rot[2] += 0.25;
    }
    if (v.reloading) {
      const r = Math.sin(v.reloadProgress * Math.PI);
      pos[1] -= 0.12 * r;
      rot[0] -= 0.6 * r;
      rot[2] += 0.5 * r;
    }
    const kp = 1 - Math.exp(-22 * dt);
    const kr = 1 - Math.exp(-16 * dt);
    for (let i = 0; i < 3; i++) {
      this.pos[i] = lerp(this.pos[i], pos[i], kp);
      this.rot[i] = lerp(this.rot[i], rot[i], kr);
    }
    this.flashT -= dt;
    // Euler YXZ order.
    const r = (u: Vec3) => rotY(rotX(rotZ(u, this.rot[2]), this.rot[0]), this.rot[1]);
    compose(this.gunToCamera, r([1, 0, 0]), r([0, 1, 0]), r([0, 0, 1]), [1, 1, 1], this.pos);
  }

  /** Parts to draw with the camera-space projection. */
  parts(): GunPart[] {
    const out: GunPart[] = [];
    for (const [c, s, col] of PARTS) {
      const m = compose(mat4(), [1, 0, 0], [0, 1, 0], [0, 0, 1], s, c);
      out.push({ model: multiply(mat4(), this.gunToCamera, m), color: col, emissive: 0 });
    }
    if (this.flashT > 0) {
      const s = 0.1 * this.flashScale;
      const m = compose(mat4(), rotZ([1, 0, 0], this.flashRot), rotZ([0, 1, 0], this.flashRot), [0, 0, 1], [s, s, s * 1.6], [MUZZLE[0], MUZZLE[1], MUZZLE[2] - 0.05]);
      out.push({ model: multiply(mat4(), this.gunToCamera, m), color: [1, 0.8, 0.35, 0.95], emissive: 1 });
    }
    return out;
  }

  /** Muzzle position in camera space. */
  muzzleCamera(): Vec3 {
    const m = this.gunToCamera;
    const [x, y, z] = MUZZLE;
    return [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
  }

  get flashing() {
    return this.flashT > 0;
  }
}
