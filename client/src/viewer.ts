// Episode viewer: plays a saved fps-recording-v1 file (a training episode or a
// recording made in the game) by stepping the same sim with the recorded
// inputs. Nothing is re-decided: bots are not re-run, their recorded commands
// are applied, so what you see is exactly what happened. The state hash is
// checked after every tick.
//
// The viewer owns playback (play, pause, speed, seek, single ticks), the
// camera choice (an actor's eyes, a chase camera behind it, or a free camera),
// the panel and the name tags. main.ts renders from `view()`.

import { DEG, Vec3, add, clamp, scale, yawPitchBasis } from "./math";
import { ARENA_MAP, EV, Layout, MapSpec, SimHost } from "./sim";

const DT = 1 / 60;
const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16];
/** Most time per frame spent stepping (playback at high speed, seeking). */
const BUDGET_MS = 24;

export interface EpisodeFile {
  format: "fps-recording-v1";
  sim_version: string;
  mapgen_version?: string;
  policy_contract?: number;
  level_id: string;
  map?: MapSpec;
  scenario?: string;
  scenario_setup?: { kind: string; params: Record<string, unknown> };
  seed: number;
  actors: number;
  tuning: Record<string, number>;
  opponent?: string;
  bots?: { actor: number; policy: string; temperature: number; reaction_ticks: number; inertia?: boolean; perception_delay?: boolean; delay_captures?: [number, number]; knobs?: Record<string, number> | null }[];
  /** Every actor's policy source (training episodes). */
  agents?: { actor: number; policy: string; temperature: number; model_id?: string }[];
  commands: number[][];
  assist: number[][];
  markers?: {points: ([Vec3, number] | null)[]; action: number; uncertainty: number; checked: boolean}[][];
  hashes: string[];
  episode?: { world: number; episode: number; stats: Record<string, number>[] };
  meta?: Record<string, unknown>;
  training?: Record<string, unknown>;
}

/** Parse and check a file; throws an Error whose message is shown to the user. */
export function parseEpisode(text: string, layout: Layout): EpisodeFile {
  let rec: EpisodeFile;
  try {
    rec = JSON.parse(text);
  } catch {
    throw new Error("Not a recording: the file is not JSON");
  }
  if (rec?.format !== "fps-recording-v1") throw new Error(`Not a recording (format ${JSON.stringify(rec?.format)})`);
  if (rec.sim_version !== layout.sim_version)
    throw new Error(`Made with ${rec.sim_version}, this game runs ${layout.sim_version}: it would not replay the same match`);
  const map = rec.map ?? ARENA_MAP;
  if (map.kind === "generated") {
    map.profile ??= "standard";
    map.pair_mode ??= "mirrored";
    const gen = rec.mapgen_version ?? rec.level_id.split(":")[0];
    if (gen !== layout.mapgen_version)
      throw new Error(`Map generator ${gen}, this game has ${layout.mapgen_version}: the map would differ`);
  }
  const n = rec.commands?.length ?? 0;
  if (!n || rec.hashes?.length !== n || rec.assist?.length !== n) throw new Error("Recording is empty or truncated");
  const w = rec.commands[0].length;
  if (w !== layout.input_floats && w !== layout.input_floats * rec.actors)
    throw new Error(`Commands hold ${w} floats per tick; expected ${layout.input_floats} or ${layout.input_floats * rec.actors}`);
  return rec;
}

export type CameraMode = "chase" | "eyes" | "free";

export interface ViewerHooks {
  /** The world was rebuilt (start, or a seek backwards). */
  rebuilt(): void;
  /** One tick of normal playback was stepped (run per-tick effects). */
  ticked(): void;
  /** A seek finished (refresh without per-tick effects). */
  seeked(): void;
  exit(): void;
  /** True while the viewer has the screen (no menu open). */
  active(): boolean;
  /** The camera now in use, to start the free camera from it. */
  currentView(): { eye: Vec3; yaw: number; pitch: number };
}

export interface ActorPose {
  feet: Vec3;
  height: number;
  yaw: number;
}

function $<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  Object.assign(e, props);
  e.append(...kids);
  return e;
}

const clock = (ticks: number) => {
  const s = ticks * DT;
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
};

export class EpisodeViewer {
  readonly ticks: number;
  /** Ticks applied so far: the world shows the state after tick `tick`. */
  tick = 0;
  playing = true;
  speed = 1;
  camera: CameraMode = "chase";
  actor = 0;
  /** First tick whose state hash differs from the file, if any. */
  diverged: number | null = null;
  kills: number[];
  deaths: number[];
  free = { eye: [0, 10, 0] as Vec3, yaw: 0, pitch: -0.4 };
  /** Chase camera orbit around the followed actor (drag to turn), and distance (wheel). */
  chase = { yaw: 0, pitch: -0.32, dist: 4.5 };

  private acc = 0;
  private seekTarget: number | null = null;
  private cmd: Float32Array;
  private assist: Float32Array;
  private keys = new Set<string>();
  private drag: { x: number; y: number } | null = null;
  private ui: {
    root: HTMLElement;
    play: HTMLButtonElement;
    timeline: HTMLInputElement;
    time: HTMLElement;
    speed: HTMLSelectElement;
    camera: HTMLSelectElement;
    actor: HTMLSelectElement;
    status: HTMLElement;
    score: HTMLElement;
    tags: HTMLElement[];
    pins: HTMLElement[];
  };
  private off: (() => void)[] = [];

  constructor(
    private host: SimHost,
    readonly rec: EpisodeFile,
    readonly name: string,
    private hooks: ViewerHooks,
  ) {
    this.ticks = rec.commands.length;
    this.cmd = new Float32Array(rec.actors * 10);
    this.assist = new Float32Array(rec.actors * 2);
    this.kills = new Array(rec.actors).fill(0);
    this.deaths = new Array(rec.actors).fill(0);
    this.ui = this.buildUi();
    this.listen();
  }

  /** Who drives actor `a`, in a few words. */
  agentName(a: number) {
    const ag = this.rec.agents?.find((x) => x.actor === a);
    const bot = this.rec.bots?.find((x) => x.actor === a);
    if (ag?.policy === "external") return this.rec.training ? "learner" : ag.model_id ? `model ${ag.model_id}` : "model";
    if (ag?.policy === "player") return "player";
    if (ag?.policy === "dummy") return "dummy";
    if (ag) return `${ag.policy}@${ag.temperature}`;
    if (bot) return `${bot.policy}@${bot.temperature}`;
    if (a === 0) return "player";
    return this.rec.opponent === "external" ? "bot" : "dummy";
  }

  describe() {
    const t = this.rec.training as { run?: string; requested_at_iteration?: number } | undefined;
    const who = Array.from({ length: this.rec.actors }, (_, a) => this.agentName(a)).join(" vs ");
    const run = t?.run ? ` · ${t.run}, iteration ${t.requested_at_iteration ?? "?"}` : "";
    return `${this.name}${this.rec.scenario ? ` · ${this.rec.scenario}` : ""}${run} · ${who}`;
  }

  /** Build the recorded world and check it is the recorded level. */
  start() {
    const r = this.rec;
    this.host.reset(BigInt(r.seed), JSON.stringify(r.tuning), r.map ?? ARENA_MAP, r.opponent ?? null);
    if (r.scenario_setup) this.host.sim.configure_scenario(JSON.stringify(r.scenario_setup));
    const level = this.host.levelInfo().level_id;
    if (level !== r.level_id) throw new Error(`Built level ${level}, the file was recorded on ${r.level_id}`);
    if (this.host.actors !== r.actors) throw new Error(`World has ${this.host.actors} actors, the file ${r.actors}`);
    this.tick = 0;
    this.acc = 0;
    this.kills.fill(0);
    this.deaths.fill(0);
    this.hooks.rebuilt();
    this.refreshUi();
  }

  private stepTick() {
    const r = this.rec;
    this.cmd.fill(0);
    this.assist.fill(0);
    this.cmd.set(r.commands[this.tick]);
    this.assist.set(r.assist[this.tick].slice(0, this.assist.length));
    this.host.sim.step(this.cmd, this.assist);
    if (this.diverged === null && this.host.sim.state_hash() !== r.hashes[this.tick]) this.diverged = this.tick + 1;
    const ev = this.host.events();
    const es = this.host.layout.event.stride;
    for (let i = 0; i + es <= ev.length; i += es) {
      if (ev[i] !== EV.died) continue;
      const victim = ev[i + 1], killer = ev[i + 2];
      this.deaths[victim]++;
      if (killer >= 0 && killer !== victim && killer < this.kills.length) this.kills[killer]++;
    }
    this.tick++;
  }

  /** Jump to tick `t` (rebuilds the world when going back; runs over several frames). */
  seek(t: number) {
    t = clamp(Math.round(t), 0, this.ticks);
    if (t < this.tick) this.start();
    this.seekTarget = t;
    this.acc = 0;
  }

  get seeking() {
    return this.seekTarget !== null;
  }

  /** Render interpolation between the previous and current tick. */
  get alpha() {
    return this.playing && !this.seeking ? clamp(this.acc / DT, 0, 1) : 1;
  }

  /** Advance by a frame of `dt` seconds. */
  advance(dt: number) {
    const t0 = performance.now();
    if (this.seekTarget !== null) {
      while (this.tick < this.seekTarget && performance.now() - t0 < BUDGET_MS) this.stepTick();
      if (this.tick >= this.seekTarget) {
        this.seekTarget = null;
        this.hooks.seeked();
      }
    } else if (this.playing) {
      this.acc += dt * this.speed;
      while (this.acc >= DT && this.tick < this.ticks) {
        this.stepTick();
        this.hooks.ticked();
        this.acc -= DT;
        if (performance.now() - t0 > BUDGET_MS) {
          this.acc = Math.min(this.acc, DT); // too slow for this speed: drop the backlog
          break;
        }
      }
      if (this.tick >= this.ticks) {
        this.playing = false;
        this.acc = 0;
      }
    }
    this.moveFree(dt);
    this.refreshUi();
  }

  private stepOne(dir: 1 | -1) {
    this.playing = false;
    if (dir > 0 && this.tick < this.ticks) {
      this.stepTick();
      this.hooks.ticked();
    } else if (dir < 0) this.seek(this.tick - 1);
  }

  setCamera(mode: CameraMode) {
    if (mode === "free" && this.camera !== "free") {
      const v = this.hooks.currentView();
      this.free = { eye: [...v.eye] as Vec3, yaw: v.yaw, pitch: v.pitch };
    }
    this.camera = mode;
    this.ui.camera.value = mode;
  }

  setActor(a: number) {
    this.actor = clamp(a, 0, this.rec.actors - 1);
    this.ui.actor.value = String(this.actor);
  }

  /** Chase or free camera (the eyes camera is main.ts's first-person rig). */
  view(p: ActorPose): { eye: Vec3; yaw: number; pitch: number } {
    if (this.camera === "free") return this.free;
    const yaw = p.yaw + this.chase.yaw;
    const basis = yawPitchBasis(yaw, this.chase.pitch);
    const target: Vec3 = [p.feet[0], p.feet[1] + p.height * 0.85, p.feet[2]];
    // basis[2] points backward: behind and above the target.
    return { eye: add(target, scale(basis[2], this.chase.dist)), yaw, pitch: this.chase.pitch };
  }

  private moveFree(dt: number) {
    if (this.camera !== "free" || !this.hooks.active()) return;
    const k = (c: string) => (this.keys.has(c) ? 1 : 0);
    const fwd = k("KeyW") - k("KeyS"), right = k("KeyD") - k("KeyA"), up = k("KeyE") - k("KeyQ");
    if (!fwd && !right && !up) return;
    const speed = (this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 30 : 9) * dt;
    const b = yawPitchBasis(this.free.yaw, this.free.pitch);
    const move = add(add(scale(b[2], -fwd * speed), scale(b[0], right * speed)), [0, up * speed, 0]);
    this.free.eye = add(this.free.eye, move);
  }

  /** Name tags over the living actors; `project` maps a world point to CSS pixels or null. */
  updateTags(poses: (ActorPose & { dead: boolean })[], project: (p: Vec3) => [number, number] | null) {
    const frame = this.rec.markers?.[Math.floor(Math.max(0, this.tick - 1) / 3)]?.[this.actor];
    this.ui.pins.forEach((pin, i) => {
      const p = frame?.points[i];
      const at = p ? project(p[0]) : null;
      pin.style.display = at ? "block" : "none";
      if (!frame || !p || !at) return;
      const choice = ["keep", "forward 1", "back 1", "left 1", "right 1", "forward 4", "back 4", "left 4", "right 4", "place", "reset", "clear"][frame.action];
      const label = i ? "◇ Guess · " + choice : "● Seen ±" + frame.uncertainty.toFixed(1) + "m" + (frame.checked ? " · checked" : "");
      pin.textContent = label + " · " + ((this.tick - p[1]) / 60).toFixed(1) + "s";
      pin.style.transform = 'translate(' + at[0] + 'px,' + at[1] + 'px) translate(-50%,' + (i ? "10%" : "-110%") + ')';
    });
    poses.forEach((p, a) => {
      const tag = this.ui.tags[a];
      if (!tag) return;
      const hidden = p.dead || (this.camera === "eyes" && a === this.actor);
      const at = hidden ? null : project([p.feet[0], p.feet[1] + p.height + 0.35, p.feet[2]]);
      tag.style.display = at ? "block" : "none";
      if (at) tag.style.transform = `translate(${at[0]}px, ${at[1]}px) translate(-50%, -100%)`;
    });
  }

  // ---- panel ------------------------------------------------------------

  private buildUi() {
    const play = $("button", { className: "vplay", title: "Play / pause (Space)" });
    const timeline = $("input", { type: "range", min: "0", max: String(this.ticks), step: "1", value: "0", className: "vtimeline" });
    const time = $("span", { className: "vtime" });
    const speed = $("select", { title: "Playback speed ([ and ])" });
    for (const s of SPEEDS) speed.append($("option", { value: String(s), textContent: `${s}×` }));
    speed.value = "1";
    const camera = $("select", { title: "Camera (C)" });
    for (const [v, t] of [["chase", "Chase"], ["eyes", "Eyes"], ["free", "Free"]]) camera.append($("option", { value: v, textContent: t }));
    const actor = $("select", { title: "Followed actor (Tab)" });
    for (let a = 0; a < this.rec.actors; a++) actor.append($("option", { value: String(a), textContent: `${a} · ${this.agentName(a)}` }));
    const status = $("span", { className: "vstatus" });
    const exit = $("button", { textContent: "Exit", title: "Back to the game" });
    const score = $("div", { className: "vscore" });
    const help = $("div", {
      className: "vhelp",
      textContent:
        "Space play/pause · ←/→ 5 s · , . one tick · [ ] speed · C camera · Tab actor · drag to turn the camera · wheel zoom · free camera: WASD, Q/E, Shift · Esc menu",
    });
    const root = $(
      "div",
      { id: "viewer" },
      $("div", { className: "vtitle", textContent: this.describe() }),
      $("div", { className: "vrow" }, play, timeline, time, speed, camera, actor, status, exit),
      score,
      ...(this.rec.meta ? [$("details", {},
        $("summary", { textContent: "Recording metadata" }),
        $("pre", { textContent: JSON.stringify(this.rec.meta, null, 2) }))] : []),
      help,
    );
    const tags = Array.from({ length: this.rec.actors }, (_, a) => $("div", { className: "vtag", textContent: `${a} · ${this.agentName(a)}` }));
    const pins = ["#61e8ff", "#ffc363"].map(color => {
      const pin = $("div", { className: "vtag" });
      pin.style.color = color;
      return pin;
    });
    document.body.append(root, ...tags, ...pins);

    play.addEventListener("click", () => this.togglePlay());
    timeline.addEventListener("change", () => this.seek(Number(timeline.value)));
    speed.addEventListener("change", () => (this.speed = Number(speed.value)));
    camera.addEventListener("change", () => this.setCamera(camera.value as CameraMode));
    actor.addEventListener("change", () => this.setActor(Number(actor.value)));
    exit.addEventListener("click", () => this.hooks.exit());
    // Controls keep focus otherwise, and Space would press the focused button.
    for (const c of [play, timeline, speed, camera, actor, exit]) c.addEventListener("change", () => c.blur());
    for (const c of [play, exit]) c.addEventListener("click", () => c.blur());
    return { root, play, timeline, time, speed, camera, actor, status, score, tags, pins };
  }

  private togglePlay() {
    if (this.tick >= this.ticks) this.seek(0);
    this.playing = !this.playing;
    this.acc = 0;
  }

  private refreshUi() {
    const u = this.ui;
    u.play.textContent = this.playing ? "❚❚" : "▶";
    if (document.activeElement !== u.timeline) u.timeline.value = String(this.seeking ? this.seekTarget : this.tick);
    u.time.textContent = `${clock(this.tick)} / ${clock(this.ticks)}`;
    if (this.seeking) u.status.textContent = "seeking…";
    else if (this.diverged !== null) u.status.textContent = `✗ differs from the file at tick ${this.diverged}`;
    else u.status.textContent = this.tick ? `✓ ${this.tick} ticks match` : "";
    u.status.classList.toggle("bad", this.diverged !== null);
    u.score.textContent = this.kills.map((k, a) => `${a} · ${this.agentName(a)}: ${k} kills, ${this.deaths[a]} deaths`).join("   |   ");
  }

  // ---- input ------------------------------------------------------------

  private listen() {
    const on = <E extends Event>(t: EventTarget, type: string, f: (e: E) => void, opts?: AddEventListenerOptions) => {
      t.addEventListener(type, f as EventListener, opts);
      this.off.push(() => t.removeEventListener(type, f as EventListener, opts));
    };
    on(window, "keydown", (e: KeyboardEvent) => {
      if (!this.hooks.active() || (e.target as HTMLElement)?.tagName === "INPUT") return;
      this.keys.add(e.code);
      const fiveSec = 5 / DT;
      switch (e.code) {
        case "Space":
          this.togglePlay();
          break;
        case "ArrowRight":
          this.seek(this.tick + fiveSec);
          break;
        case "ArrowLeft":
          this.seek(this.tick - fiveSec);
          break;
        case "Period":
          this.stepOne(1);
          break;
        case "Comma":
          this.stepOne(-1);
          break;
        case "BracketRight":
        case "BracketLeft": {
          const i = SPEEDS.indexOf(this.speed) + (e.code === "BracketRight" ? 1 : -1);
          this.speed = SPEEDS[clamp(i, 0, SPEEDS.length - 1)];
          this.ui.speed.value = String(this.speed);
          break;
        }
        case "KeyC": {
          const modes: CameraMode[] = ["chase", "eyes", "free"];
          this.setCamera(modes[(modes.indexOf(this.camera) + 1) % modes.length]);
          break;
        }
        case "Tab":
          this.setActor((this.actor + 1) % this.rec.actors);
          break;
        default:
          return;
      }
      e.preventDefault();
    });
    on(window, "keyup", (e: KeyboardEvent) => this.keys.delete(e.code));
    on(window, "blur", () => this.keys.clear());
    const canvas = document.getElementById("view")!;
    on(canvas, "mousedown", (e: MouseEvent) => {
      if (this.hooks.active()) this.drag = { x: e.clientX, y: e.clientY };
    });
    on(window, "mouseup", () => (this.drag = null));
    on(window, "mousemove", (e: MouseEvent) => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      this.drag = { x: e.clientX, y: e.clientY };
      const k = 0.005;
      const t = this.camera === "free" ? this.free : this.chase;
      t.yaw -= dx * k;
      t.pitch = clamp(t.pitch - dy * k, -85 * DEG, 85 * DEG);
    });
    on(
      canvas,
      "wheel",
      (e: WheelEvent) => {
        if (!this.hooks.active() || this.camera !== "chase") return;
        this.chase.dist = clamp(this.chase.dist * Math.exp(e.deltaY * 0.001), 1.5, 40);
        e.preventDefault();
      },
      { passive: false },
    );
  }

  destroy() {
    this.off.forEach((f) => f());
    this.ui.root.remove();
    [...this.ui.tags, ...this.ui.pins].forEach((t) => t.remove());
  }
}

