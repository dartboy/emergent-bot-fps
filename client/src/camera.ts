// First-person camera effects: eye-height smoothing, spring-damped landing dip, head bob, Hor+ FOV with
// sprint/slide additions, ADS zoom and a dip-and-nod at the start of a vault, mantle or climb.

import { DEG, Vec3, applyBasis, clamp, lerp, smoothstep01, yawPitchBasis } from "./math";

export interface CameraInput {
  /** Interpolated feet position. */
  origin: Vec3;
  height: number;
  yaw: number;
  pitch: number;
  recoilX: number;
  recoilY: number;
  onFloor: boolean;
  sliding: boolean;
  sprinting: boolean;
  hspeed: number;
  ads: number;
  dead: boolean;
}

export interface CameraTuning {
  head_bob_amount: number;
  head_bob_freq: number;
  sprint_fov_add: number;
  slide_fov_add: number;
  ads_fov_mult: number;
  fov_lerp_speed: number;
  land_dip_scale: number;
  traversal_cam_scale: number;
}

const EYE_FROM_TOP = 0.16;
const PITCH_LIMIT = 89 * DEG;

export class CameraRig {
  eye: Vec3 = [0, 1.64, 0];
  basis = yawPitchBasis(0, 0);
  fovY = 70 * DEG;
  private eyeH = 1.64;
  private landDip = 0;
  private landVel = 0;
  private bobT = 0;
  private fovExtra = 0;
  /** Visual pitch offset in radians (the sim's aim is untouched). */
  private nod = 0;
  private nodVel = 0;

  /** Hard landings kick the spring. */
  landed(impact: number, t: CameraTuning) {
    if (impact > 3) this.landVel -= impact * t.land_dip_scale * 12;
  }

  /** Traversal start (kind 0 vault, 1 mantle, 2 climb): a light dip and a downward nod. */
  traversal(kind: number, t: CameraTuning) {
    const [dip, nod] = kind === 0 ? [0.6, 1.2] : kind === 1 ? [0.9, 1.6] : [1.1, 2.0];
    this.landVel -= dip * t.traversal_cam_scale;
    this.nodVel -= nod * t.traversal_cam_scale;
  }

  reset() {
    this.nod = 0;
    this.nodVel = 0;
    this.landDip = 0;
    this.landVel = 0;
    this.bobT = 0;
    this.fovExtra = 0;
  }

  update(dt: number, c: CameraInput, t: CameraTuning, hfovDeg: number) {
    const targetEye = c.height - EYE_FROM_TOP;
    this.eyeH = lerp(this.eyeH, targetEye, 1 - Math.exp(-25 * dt));

    // Critically damped spring back to zero.
    const k = 160;
    const damp = 2 * Math.sqrt(k);
    this.landVel += (-k * this.landDip - damp * this.landVel) * dt;
    this.landDip += this.landVel * dt;
    // The nod uses a softer spring so it reads as a pull-up, not a jolt.
    const kn = 60;
    this.nodVel += (-kn * this.nod - 2 * Math.sqrt(kn) * this.nodVel) * dt;
    this.nod += this.nodVel * dt;

    let bob: Vec3 = [0, 0, 0];
    const amt = t.head_bob_amount * (1 - c.ads);
    if (c.onFloor && !c.sliding && c.hspeed > 0.3 && amt > 0 && !c.dead) {
      this.bobT += dt * c.hspeed * t.head_bob_freq;
      bob = [Math.cos(this.bobT * 0.5) * amt * 0.5, Math.abs(Math.sin(this.bobT * 0.5)) * amt, 0];
    } else {
      this.bobT = 0;
    }

    const yaw = c.yaw - c.recoilX * DEG;
    const pitch = clamp(c.pitch + c.recoilY * DEG + this.nod, -PITCH_LIMIT, PITCH_LIMIT);
    this.basis = yawPitchBasis(yaw, pitch);
    const off = applyBasis(this.basis, bob);
    this.eye = [c.origin[0] + off[0], c.origin[1] + this.eyeH + this.landDip + off[1], c.origin[2] + off[2]];

    // Settings FOV is horizontal at 16:9; keep the vertical FOV (Hor+).
    const hfov = hfovDeg * DEG;
    const vfov = (2 * Math.atan(Math.tan(hfov / 2) / (16 / 9))) / DEG;
    let extra = 0;
    if (c.sprinting) extra = t.sprint_fov_add;
    if (c.sliding) extra = t.slide_fov_add;
    this.fovExtra = lerp(this.fovExtra, extra, 1 - Math.exp(-t.fov_lerp_speed * dt));
    const ads = smoothstep01(c.ads);
    this.fovY = (vfov + this.fovExtra * 0.6) * lerp(1, t.ads_fov_mult, ads) * DEG;
  }
}
