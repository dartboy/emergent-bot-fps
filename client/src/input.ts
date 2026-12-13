// Keyboard/mouse and Gamepad API -> per-tick commands, ported from
// human_input_source.gd and game_input.gd.
//
// Look is previewed every frame and accumulated; each tick commits the total
// as a normalised turn rate, clamped to max_turn_rate (18° per tick), and
// resets the accumulator, so preview rotation is never applied twice.
// Excess look beyond the clamp is discarded, so a human can't exceed what a bot
// can output. Aim assist is accumulated separately from intent.

import { BindAction, LIVE_ACTIONS, actionsFor, capture, codeOf, codesFor, isBound, mouseCode } from "./bindings";
import { clamp } from "./math";
import { MOUSE_YAW, settings } from "./settings";

export type Device = "kbm" | "pad";
export type UiAction = "back" | "pause" | "dev" | "debug" | "record" | "self_damage";

export interface AssistResult {
  slowdown: number;
  cx: number;
  cy: number;
}

export interface LookTuning {
  max_turn_rate: number;
  stick_look_rate: number;
  stick_pitch_ratio: number;
  sprint_forward_threshold: number;
}

/** Keys whose browser default (help, find, reload, scroll, focus move) we always block. */
const BLOCKED_KEYS = new Set([
  "F1", "F3", "F5", "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Backquote", "Tab",
]);
/** Actions fired once per press (not held levels). */
const PRESS_ACTIONS: Partial<Record<BindAction, UiAction>> = {
  pause: "pause", dev: "dev", debug: "debug", record: "record", self_damage: "self_damage",
};
/** Hold-to-repeat timing for mouse-bound live adjust (keys use OS repeat). */
const REPEAT_DELAY_MS = 350;
const REPEAT_MS = 50;

// Standard Gamepad mapping indices.
const PAD = { A: 0, B: 1, X: 2, Y: 3, LT: 6, RT: 7, BACK: 8, START: 9, L3: 10, R3: 11 } as const;

function isTextTarget(t: EventTarget | null) {
  return t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement;
}

export class Input {
  device: Device = "kbm";
  /** False while a menu is open: no game input is produced. */
  enabled = true;
  locked = false;
  /** Fallback when pointer capture is refused: look by dragging with the left button. */
  dragLook = false;
  onAction: (a: UiAction) => void = () => {};
  onDeviceChange: (d: Device) => void = () => {};
  /** Live adjust step: slot 0 or 1, direction, Shift held for a big step. */
  onLiveAdjust: (slot: 0 | 1, dir: -1 | 1, big: boolean) => void = () => {};

  /** Held keyboard codes. */
  private keys = new Set<string>();
  /** Held mouse codes ("Mouse0", …). */
  private mouseButtons = new Set<string>();
  private repeatTimers = new Map<string, number>();
  private mouseAccum: [number, number] = [0, 0];
  private tickHuman: [number, number] = [0, 0];
  private tickAssist: [number, number] = [0, 0];
  private crouchToggled = false;
  private sprintLatched = false;
  private sprintPressed = false;
  private adsNow = false;
  private padIndex = -1;
  private padPrev: boolean[] = [];
  private pad: Gamepad | null = null;
  lastStickMag = 0;

  constructor(target: HTMLElement) {
    window.addEventListener("keydown", (e) => this.keyDown(e));
    window.addEventListener("keyup", (e) => this.keys.delete(codeOf(e)));
    window.addEventListener("blur", () => this.releaseAll());
    target.addEventListener("mousedown", (e) => {
      if (capture.active) return;
      this.setDevice("kbm");
      const code = mouseCode(e.button);
      this.mouseButtons.add(code);
      // Bound mouse buttons act as presses only while playing with the mouse captured.
      if (this.enabled && this.locked) this.press(code, e.shiftKey, false, true);
    });
    window.addEventListener("mouseup", (e) => this.releaseMouse(mouseCode(e.button)));
    target.addEventListener("contextmenu", (e) => e.preventDefault());
    // Side buttons (3/4) navigate back/forward on release in most browsers.
    for (const t of ["mousedown", "mouseup", "auxclick"] as const) {
      window.addEventListener(t, (e) => {
        if (e.button === 3 || e.button === 4) e.preventDefault();
      });
    }
    document.addEventListener("mousemove", (e) => {
      if (!this.locked && !(this.dragLook && e.buttons & 1)) return;
      if (e.movementX * e.movementX + e.movementY * e.movementY > 0.5) this.setDevice("kbm");
      if (this.enabled) {
        this.mouseAccum[0] += e.movementX;
        this.mouseAccum[1] += e.movementY;
      }
    });
    window.addEventListener("gamepadconnected", (e) => {
      if (this.padIndex < 0) this.padIndex = e.gamepad.index;
    });
    window.addEventListener("gamepaddisconnected", (e) => {
      if (this.padIndex === e.gamepad.index) this.padIndex = -1;
    });
  }

  private keyDown(e: KeyboardEvent) {
    if (capture.active || isTextTarget(e.target)) return;
    const code = codeOf(e);
    if (BLOCKED_KEYS.has(code) || (this.enabled && isBound(code))) e.preventDefault();
    this.setDevice("kbm");
    if (code === "Escape") {
      // Fixed binding. Esc never counts as user activation, so it cannot re-capture the mouse.
      if (!e.repeat) this.onAction("back");
      return;
    }
    if (!e.repeat) this.keys.add(code);
    this.press(code, e.shiftKey, e.repeat, false);
  }

  /** A key or mouse button went down (or OS key repeat): run its press actions. */
  private press(code: string, shift: boolean, repeat: boolean, mouse: boolean) {
    for (const a of actionsFor(code)) {
      const live = LIVE_ACTIONS[a];
      if (live) {
        // Repeat is wanted here: hold to sweep a value.
        if (!this.enabled || !settings.live_adjust) continue;
        this.onLiveAdjust(live[0], live[1], shift);
        if (mouse) this.startRepeat(code, () => this.onLiveAdjust(live[0], live[1], shift));
        continue;
      }
      if (repeat) continue;
      const ui = PRESS_ACTIONS[a];
      if (ui) {
        // Self-damage only in play; the menu toggles work from menus too (keyboard).
        if ((a === "self_damage" || mouse) && !this.enabled) continue;
        this.onAction(ui);
      } else if (a === "crouch") this.crouchPressed();
      else if (a === "sprint") this.sprintPressed = true;
    }
  }

  private startRepeat(code: string, f: () => void) {
    this.stopRepeat(code);
    const id = window.setTimeout(() => {
      const iv = window.setInterval(() => {
        if (!this.mouseButtons.has(code) || !this.enabled) this.stopRepeat(code);
        else f();
      }, REPEAT_MS);
      this.repeatTimers.set(code, iv);
    }, REPEAT_DELAY_MS);
    this.repeatTimers.set(code, id);
  }

  private stopRepeat(code: string) {
    const id = this.repeatTimers.get(code);
    if (id !== undefined) {
      clearTimeout(id);
      clearInterval(id);
      this.repeatTimers.delete(code);
    }
  }

  private releaseMouse(code: string) {
    this.mouseButtons.delete(code);
    this.stopRepeat(code);
  }

  /** Whether any code bound to `a` is held (mouse codes only while `mouseOk`). */
  private held(a: BindAction, mouseOk: boolean) {
    return codesFor(a).some((c) => c && (this.keys.has(c) || (mouseOk && this.mouseButtons.has(c))));
  }

  private crouchPressed() {
    if (this.enabled && settings.crouch_toggle) this.crouchToggled = !this.crouchToggled;
  }

  private setDevice(d: Device) {
    if (d !== this.device) {
      this.device = d;
      this.onDeviceChange(d);
    }
  }

  /** Drop all held state (focus loss, pause, resume). */
  releaseAll() {
    this.keys.clear();
    for (const c of [...this.mouseButtons]) this.releaseMouse(c);
    this.clearLook();
    this.sprintLatched = false;
    this.sprintPressed = false;
  }

  clearLook() {
    this.mouseAccum = [0, 0];
    this.tickHuman = [0, 0];
    this.tickAssist = [0, 0];
  }

  private btn(i: number) {
    return !!this.pad?.buttons[i]?.pressed;
  }
  private btnValue(i: number) {
    return this.pad?.buttons[i]?.value ?? 0;
  }

  /** Read the active pad once per frame; handles device switching and UI buttons. */
  pollPad() {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    let pad: Gamepad | null = this.padIndex >= 0 ? pads[this.padIndex] ?? null : null;
    if (!pad) {
      for (const p of pads) {
        if (p && p.connected) {
          pad = p;
          this.padIndex = p.index;
          break;
        }
      }
    }
    this.pad = pad;
    if (!pad) return;
    const pressed = pad.buttons.map((b) => b.pressed);
    const edge = (i: number) => pressed[i] && !this.padPrev[i];
    if (pressed.some((p, i) => p && !this.padPrev[i]) || pad.axes.some((a) => Math.abs(a) > 0.35)) this.setDevice("pad");
    if (edge(PAD.START)) this.onAction("pause");
    if (edge(PAD.BACK)) this.onAction("dev");
    if (edge(PAD.B) || edge(PAD.R3)) this.crouchPressed();
    if (edge(PAD.L3)) this.sprintPressed = true;
    this.padPrev = pressed;
  }

  get padConnected() {
    return this.pad !== null;
  }

  private stick(ax: number, ay: number, curve = -1): [number, number] {
    if (!this.pad) return [0, 0];
    const x = this.pad.axes[ax] ?? 0;
    const y = this.pad.axes[ay] ?? 0;
    const mag = Math.hypot(x, y);
    const inner = settings.stick_deadzone_inner;
    const outer = settings.stick_deadzone_outer;
    if (mag <= inner) return [0, 0];
    let t = clamp((mag - inner) / Math.max(outer - inner, 0.001), 0, 1);
    t = Math.pow(t, curve > 0 ? curve : settings.stick_curve_exponent);
    return [(x / mag) * t, (y / mag) * t];
  }

  /**
   * Per rendered frame: turn mouse and stick into degrees and accumulate for
   * the coming tick. `assist(stickMag)` returns slowdown and correction (deg/s).
   */
  frame(dt: number, t: LookTuning, tickDt: number, assist: (stickMag: number) => AssistResult) {
    if (!this.enabled) {
      this.mouseAccum = [0, 0];
      return;
    }
    const adsMult = this.adsNow ? settings.ads_sensitivity_mult : 1;
    const invert = settings.invert_y ? -1 : 1;
    const k = MOUSE_YAW * settings.mouse_sensitivity * adsMult;
    const mouse: [number, number] = [this.mouseAccum[0] * k, -this.mouseAccum[1] * invert * k * settings.mouse_pitch_ratio];
    this.mouseAccum = [0, 0];

    const rs = this.stick(2, 3);
    this.lastStickMag = Math.hypot(rs[0], rs[1]);
    const a = this.device === "pad" && settings.aim_assist ? assist(this.lastStickMag) : { slowdown: 1, cx: 0, cy: 0 };
    const rate = t.stick_look_rate * settings.stick_sensitivity * adsMult;
    const stick = [rs[0] * rate * dt * a.slowdown, -rs[1] * invert * rate * t.stick_pitch_ratio * dt * a.slowdown];

    const max = t.max_turn_rate * tickDt;
    for (let i = 0; i < 2; i++) {
      this.tickHuman[i] = clamp(this.tickHuman[i] + mouse[i] + stick[i], -max, max);
      const room = max - Math.abs(this.tickHuman[i]);
      const c = (i === 0 ? a.cx : a.cy) * dt;
      this.tickAssist[i] = clamp(this.tickAssist[i] + c, -room, room);
    }
  }

  /** Degrees (x right, y up) of look shown but not yet committed by a tick. */
  previewDeg(): [number, number] {
    return [this.tickHuman[0] + this.tickAssist[0], this.tickHuman[1] + this.tickAssist[1]];
  }

  /** Once per tick: write ten command floats and two assist floats. */
  sampleTick(t: LookTuning, tickDt: number, cmd: Float32Array, assist: Float32Array) {
    const norm = t.max_turn_rate * tickDt;
    cmd.fill(0);
    cmd[2] = clamp(this.tickHuman[0] / norm, -1, 1);
    cmd[3] = clamp(this.tickHuman[1] / norm, -1, 1);
    assist[0] = clamp(this.tickAssist[0] / norm, -1, 1);
    assist[1] = clamp(this.tickAssist[1] / norm, -1, 1);
    this.tickHuman = [0, 0];
    this.tickAssist = [0, 0];
    const sprintPressed = this.sprintPressed;
    this.sprintPressed = false;
    if (!this.enabled) {
      this.sprintLatched = false;
      this.adsNow = false;
      return;
    }
    // Mouse buttons count only while captured, so clicking UI never shoots.
    const mouseOk = this.locked || this.device === "pad";
    const k = (a: BindAction) => this.held(a, mouseOk);
    let mx = (k("move_right") ? 1 : 0) - (k("move_left") ? 1 : 0);
    let my = (k("move_forward") ? 1 : 0) - (k("move_back") ? 1 : 0);
    if (mx !== 0 || my !== 0) {
      const l = Math.hypot(mx, my);
      mx /= l;
      my /= l;
    } else {
      const ls = this.stick(0, 1, 1.0);
      mx = ls[0];
      my = -ls[1];
      const l = Math.hypot(mx, my);
      if (l > 1) {
        mx /= l;
        my /= l;
      }
    }
    cmd[0] = mx;
    cmd[1] = my;
    const fire = k("fire") || this.btnValue(PAD.RT) > 0.3;
    const ads = k("ads") || this.btnValue(PAD.LT) > 0.3;
    const jump = k("jump") || this.btn(PAD.A);
    const reload = k("reload") || this.btn(PAD.X);
    let crouch = settings.crouch_toggle ? this.crouchToggled : k("crouch") || this.btn(PAD.B) || this.btn(PAD.R3);
    // Sprint: keyboard holds; controller clicks to latch until forward input drops.
    if (sprintPressed && this.device === "pad") this.sprintLatched = true;
    if (my < t.sprint_forward_threshold) this.sprintLatched = false;
    const sprint = this.sprintLatched || (k("sprint") && this.device !== "pad");
    if (sprint && this.crouchToggled && sprintPressed) {
      this.crouchToggled = false;
      crouch = false;
    }
    cmd[4] = fire ? 1 : 0;
    cmd[5] = ads ? 1 : 0;
    cmd[6] = jump ? 1 : 0;
    cmd[7] = crouch ? 1 : 0;
    cmd[8] = sprint ? 1 : 0;
    cmd[9] = reload ? 1 : 0;
    this.adsNow = ads;
  }
}
