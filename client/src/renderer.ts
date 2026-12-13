// Minimal WebGL 2 renderer: flat colours, one directional light, ambient fill,
// a faint world-space grid on level surfaces, distance fog. No textures.

import { DEG, Mat4, Vec3, mat4, multiply, normalize, rotX, rotY } from "./math";

export interface Mesh {
  vao: WebGLVertexArrayObject;
  count: number;
}

const VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vNormal;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vWorld = w.xyz;
  vNormal = normalize(transpose(inverse(mat3(uModel))) * aNormal);
  gl_Position = uViewProj * w;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vWorld;
in vec3 vNormal;
uniform vec4 uColor;
uniform float uEmissive;
uniform float uGrid;
uniform float uFog;
uniform vec3 uSunDir;
uniform vec3 uSky;
uniform vec3 uEye;
out vec4 outColor;
void main() {
  vec3 n = normalize(vNormal);
  float sun = max(dot(n, uSunDir), 0.0);
  float hemi = 0.5 + 0.5 * n.y;
  vec3 light = vec3(0.34, 0.37, 0.42) + vec3(0.30, 0.31, 0.33) * hemi + vec3(0.62, 0.58, 0.52) * sun;
  vec3 c = uColor.rgb * mix(light, vec3(1.0), uEmissive);
  if (uGrid > 0.0) {
    // 1 m lines, ignoring the axis along the face normal.
    vec3 p = vWorld;
    vec3 g = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec3(1e-4));
    vec3 w = 1.0 - abs(n);
    float line = 0.0;
    line = max(line, (1.0 - min(g.x, 1.0)) * step(0.5, w.x));
    line = max(line, (1.0 - min(g.y, 1.0)) * step(0.5, w.y));
    line = max(line, (1.0 - min(g.z, 1.0)) * step(0.5, w.z));
    c *= 1.0 - 0.18 * line * uGrid;
  }
  float d = length(vWorld - uEye);
  float fog = (1.0 - exp(-d * 0.012)) * uFog;
  outColor = vec4(mix(c, uSky, fog), uColor.a);
}`;

export const SKY: Vec3 = [0.55, 0.68, 0.82];

function compile(gl: WebGL2RenderingContext, type: number, src: string) {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
  return s;
}

export class Renderer {
  readonly gl: WebGL2RenderingContext;
  private prog: WebGLProgram;
  private u: Record<string, WebGLUniformLocation | null> = {};
  readonly cube: Mesh;
  readonly capsule: Mesh;
  private viewProj = mat4();
  private sunDir: Vec3;
  width = 1;
  height = 1;

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL 2 is not available in this browser");
    this.gl = gl;
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
    this.prog = p;
    for (const n of ["uModel", "uViewProj", "uColor", "uEmissive", "uGrid", "uFog", "uSunDir", "uSky", "uEye"]) {
      this.u[n] = gl.getUniformLocation(p, n);
    }
    this.cube = this.upload(...cubeGeometry());
    this.capsule = this.upload(...capsuleGeometry(0.4, 1.8, 24, 6));
    // Sun from Godot: rotation (-55°, 35°, 0); light travels along its -Z.
    const fwd = rotY(rotX([0, 0, -1], -55 * DEG), 35 * DEG);
    this.sunDir = normalize([-fwd[0], -fwd[1], -fwd[2]]);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  }

  private upload(pos: Float32Array, nrm: Float32Array, idx: Uint16Array): Mesh {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vb = (data: Float32Array, loc: number) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    };
    vb(pos, 0);
    vb(nrm, 1);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: idx.length };
  }

  /** Match the drawing buffer to the CSS size (device pixels). Returns aspect. */
  resize(): number {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.width = w;
    this.height = h;
    return w / h;
  }

  beginFrame() {
    const gl = this.gl;
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(SKY[0], SKY[1], SKY[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.uniform3fv(this.u.uSunDir, this.sunDir);
    gl.uniform3fv(this.u.uSky, SKY);
  }

  /** Set the camera for the following draws. */
  setCamera(view: Mat4, proj: Mat4, eye: Vec3, fog: boolean) {
    multiply(this.viewProj, proj, view);
    this.gl.uniformMatrix4fv(this.u.uViewProj, false, this.viewProj);
    this.gl.uniform3fv(this.u.uEye, eye);
    this.gl.uniform1f(this.u.uFog, fog ? 1 : 0);
  }

  clearDepth() {
    this.gl.clear(this.gl.DEPTH_BUFFER_BIT);
  }

  setBlend(on: boolean) {
    const gl = this.gl;
    if (on) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
    } else {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }
  }

  draw(mesh: Mesh, model: Mat4, color: readonly number[], emissive = 0, grid = 0) {
    const gl = this.gl;
    gl.uniformMatrix4fv(this.u.uModel, false, model);
    gl.uniform4f(this.u.uColor, color[0], color[1], color[2], color[3] ?? 1);
    gl.uniform1f(this.u.uEmissive, emissive);
    gl.uniform1f(this.u.uGrid, grid);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
  }
}

function cubeGeometry(): [Float32Array, Float32Array, Uint16Array] {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const faces: [Vec3, Vec3, Vec3][] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [n, u, v] of faces) {
    const base = pos.length / 3;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      pos.push(0.5 * (n[0] + a * u[0] + b * v[0]), 0.5 * (n[1] + a * u[1] + b * v[1]), 0.5 * (n[2] + a * u[2] + b * v[2]));
      nrm.push(...n);
    }
    // Counter-clockwise seen from outside: u x v == n for these frames.
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return [new Float32Array(pos), new Float32Array(nrm), new Uint16Array(idx)];
}

/** Upright capsule centred at the origin (total height `h`). */
function capsuleGeometry(r: number, h: number, seg: number, rings: number): [Float32Array, Float32Array, Uint16Array] {
  const pos: number[] = [];
  const nrm: number[] = [];
  const idx: number[] = [];
  const half = h / 2 - r;
  // Latitude rows: top hemisphere, then bottom hemisphere.
  const rows: { y: number; ny: number; rr: number }[] = [];
  for (let i = 0; i <= rings; i++) {
    const a = (Math.PI / 2) * (1 - i / rings);
    rows.push({ y: half + Math.sin(a) * r, ny: Math.sin(a), rr: Math.cos(a) });
  }
  for (let i = 0; i <= rings; i++) {
    const a = (-Math.PI / 2) * (i / rings);
    rows.push({ y: -half + Math.sin(a) * r, ny: Math.sin(a), rr: Math.cos(a) });
  }
  for (const row of rows) {
    for (let j = 0; j <= seg; j++) {
      const t = (j / seg) * Math.PI * 2;
      const cx = Math.cos(t), cz = Math.sin(t);
      pos.push(cx * row.rr * r, row.y, cz * row.rr * r);
      nrm.push(cx * row.rr, row.ny, cz * row.rr);
    }
  }
  const w = seg + 1;
  for (let i = 0; i < rows.length - 1; i++) {
    for (let j = 0; j < seg; j++) {
      const a = i * w + j, b = a + w;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  return [new Float32Array(pos), new Float32Array(nrm), new Uint16Array(idx)];
}
