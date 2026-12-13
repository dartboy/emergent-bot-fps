// Shot effects, ported from scripts/fx/shot_fx.gd: thin tracers that fade in
// 0.06 s and impact marks that hold 3 s, then fade over 1 s. Purely visual.

import { Mat4, Vec3, compose, cross, length, mat4, normalize, sub } from "./math";
import { Renderer } from "./renderer";

interface Tracer {
  from: Vec3;
  to: Vec3;
  age: number;
}
interface Mark {
  model: Mat4;
  age: number;
}

const TRACER_LIFE = 0.06;
const TRACER_WIDTH = 0.025;
const MARK_SIZE = 0.08;
const MARK_HOLD = 3;
const MARK_FADE = 1;
const MAX_MARKS = 64;

function basisFrom(dir: Vec3): [Vec3, Vec3, Vec3] {
  const z = normalize(dir);
  const up: Vec3 = Math.abs(z[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
  const x = normalize(cross(up, z));
  return [x, cross(z, x), z];
}

export class ShotFx {
  private tracers: Tracer[] = [];
  private marks: Mark[] = [];

  /** `from` is the displayed muzzle (world), `to` the sim hit point. */
  shot(from: Vec3, to: Vec3, normal: Vec3, hitWorld: boolean) {
    this.tracers.push({ from, to, age: 0 });
    if (hitWorld) {
      const [x, y, z] = basisFrom(normal);
      const p: Vec3 = [to[0] + normal[0] * 0.005, to[1] + normal[1] * 0.005, to[2] + normal[2] * 0.005];
      this.marks.push({ model: compose(mat4(), x, y, z, [MARK_SIZE, MARK_SIZE, 0.004], p), age: 0 });
      if (this.marks.length > MAX_MARKS) this.marks.shift();
    }
  }

  clear() {
    this.tracers = [];
    this.marks = [];
  }

  update(dt: number) {
    for (const t of this.tracers) t.age += dt;
    for (const m of this.marks) m.age += dt;
    this.tracers = this.tracers.filter((t) => t.age < TRACER_LIFE);
    this.marks = this.marks.filter((m) => m.age < MARK_HOLD + MARK_FADE);
  }

  draw(r: Renderer) {
    const m = mat4();
    for (const mk of this.marks) {
      const a = mk.age < MARK_HOLD ? 1 : 1 - (mk.age - MARK_HOLD) / MARK_FADE;
      r.draw(r.cube, mk.model, [0.08, 0.08, 0.09, 0.9 * a]);
    }
    for (const t of this.tracers) {
      const d = sub(t.to, t.from);
      const len = length(d);
      if (len < 0.01) continue;
      const [x, y, z] = basisFrom(d);
      const mid: Vec3 = [(t.from[0] + t.to[0]) / 2, (t.from[1] + t.to[1]) / 2, (t.from[2] + t.to[2]) / 2];
      compose(m, x, y, z, [TRACER_WIDTH, TRACER_WIDTH, len], mid);
      r.draw(r.cube, m, [1, 0.85, 0.5, 0.85 * (1 - t.age / TRACER_LIFE)], 1);
    }
  }
}
