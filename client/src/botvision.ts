// Developer view of the bot vision sensor (observation format v5), rendered
// from the player's eye by the Rust sensor at 20 Hz. Five tiles at 2x with
// sharp pixels: proximity, normals, motion, flags and presence spots.

const FLAG_OPPONENT = 1 << 0;
const FLAG_INTERACTABLE = 1 << 1;
const FLAG_WALKABLE = 1 << 2;
const FLAG_MOVING = 1 << 5;
/** Cover traversal may use (not `no_mantle`); format v3. */
const FLAG_CLIMBABLE = 1 << 7;
/** Object-class bits in plane B alpha (format v2). */
const CLASS_AMMO = 1 << 0;
/** Motion is small in encoded units; amplify so it's visible. */
const FLOW_GAIN = 4;

type Decode = (a: Uint8Array, b: Uint8Array, c: Uint8Array, o: number, out: Uint8ClampedArray) => void;

const TILES: [string, string, Decode][] = [
  ["proximity", "5 / (5 + metres); black = sky", (a, _b, _c, o, out) => {
    out[o] = out[o + 1] = out[o + 2] = a[o];
  }],
  ["normals", "R right · G up · B back (bot yaw)", (a, _b, _c, o, out) => {
    const sky = a[o] === 0;
    out[o] = sky ? 0 : a[o + 1];
    out[o + 1] = sky ? 0 : a[o + 2];
    out[o + 2] = sky ? 0 : a[o + 3];
  }],
  ["motion", `R x · G y since last obs (×${FLOW_GAIN})`, (_a, b, _c, o, out) => {
    out[o] = 128 + (b[o] - 128) * FLOW_GAIN;
    out[o + 1] = 128 + (b[o + 1] - 128) * FLOW_GAIN;
    out[o + 2] = 128;
  }],
  ["flags", "red opponent · yellow moving · cyan interactable · orange ammo · green walkable · violet climbable side (light violet: top)", (a, b, _c, o, out) => {
    const f = b[o + 2];
    let c: [number, number, number] = a[o] === 0 ? [0, 0, 0] : [36, 38, 44];
    if (f & FLAG_CLIMBABLE) c = [96, 64, 128];
    if (f & FLAG_WALKABLE) c = f & FLAG_CLIMBABLE ? [150, 120, 200] : [40, 96, 48];
    if (f & FLAG_INTERACTABLE) c = b[o + 3] & CLASS_AMMO ? [255, 140, 30] : [60, 220, 230];
    if (f & FLAG_OPPONENT) c = f & FLAG_MOVING ? [255, 210, 40] : [240, 60, 60];
    out[o] = c[0];
    out[o + 1] = c[1];
    out[o + 2] = c[2];
  }],
  ["presence", "R body spot · G head spot (visible, on-screen opponents) over dim proximity", (a, _b, c, o, out) => {
    const g = a[o] >> 2;
    out[o] = Math.max(g, c[o]);
    out[o + 1] = Math.max(g, c[o + 1]);
    out[o + 2] = g;
  }],
];

export class BotVisionView {
  private root = document.getElementById("bot-vision")!;
  private ctx: CanvasRenderingContext2D[] = [];
  private images: ImageData[] = [];
  private info: HTMLElement;

  constructor(private size: number) {
    for (const [name, hint] of TILES) {
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const fig = document.createElement("figure");
      const cap = document.createElement("figcaption");
      cap.textContent = name;
      fig.title = hint;
      fig.append(c, cap);
      this.root.append(fig);
      const ctx = c.getContext("2d")!;
      this.ctx.push(ctx);
      this.images.push(ctx.createImageData(size, size));
    }
    this.info = document.createElement("div");
    this.info.className = "bv-info";
    this.root.append(this.info);
  }

  get visible() {
    return this.root.style.display === "grid";
  }
  set visible(v: boolean) {
    this.root.style.display = v ? "grid" : "none";
  }

  /** Draw from the sensor buffer (planes A, B, C); `ms` is the sensor time,
   *  `vfov` the sensor's vertical FOV in degrees (it zooms with ADS). */
  draw(planes: Uint8Array, ms: number, vfov: number) {
    const n = this.size * this.size * 4;
    const a = planes.subarray(0, n), b = planes.subarray(n, 2 * n), c = planes.subarray(2 * n, 3 * n);
    TILES.forEach(([, , decode], t) => {
      const out = this.images[t].data;
      for (let o = 0; o < n; o += 4) {
        decode(a, b, c, o, out);
        out[o + 3] = 255;
      }
      this.ctx[t].putImageData(this.images[t], 0, 0);
    });
    this.info.textContent = `bot vision ${this.size}×${this.size} · ${vfov.toFixed(0)}° v · 20 Hz · ${ms.toFixed(1)} ms`;
  }
}
