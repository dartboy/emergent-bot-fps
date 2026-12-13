// Keyboard/mouse and Gamepad API -> per-tick commands, ported from
// human_input_source.gd and game_input.gd.
//
// Look is previewed every frame and accumulated; each tick commits the total
// as a normalised turn rate, clamped to max_turn_rate (18° per tick), and
// resets the accumulator, so preview rotation is never applied twice.
// Excess look beyond the clamp is discarded, so a human can't exceed what a bot
// can output. Aim assist is accumulated separately from intent.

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

/** Keys whose browser default (help, find, reload, scroll, focus move) we block. */
const BLOCKED_KEYS = new Set([
  "F1", "F3", "F5", "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Backquote", "Tab",
]);

/** Live-adjust keys: slot and direction. */
const LIVE_KEYS: Record<string, [0 | 1, -1 | 1]> = {
  BracketLeft: [0, -1], BracketRight: [0, 1],
  Minus: [1, -1], Equal: [1, 1], NumpadSubtract: [1, -1], NumpadAdd: [1, 1],
};
/** Fallback by character when a synthetic event has no `code`. */
const LIVE_CHARS: Record<string, string> = {
  "[": "BracketLeft", "{": "BracketLeft", "]": "BracketRight", "}": "BracketRight",
  "-": "Minus", "_": "Minus", "=": "Equal", "+": "Equal",
};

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

  private keys = new Set<string>();
  private mouseButtons = new Set<number>();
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
    window.addEventListener("keyup", (e) => this.keys.delete(e.code));
    window.addEventListener("blur", () => this.releaseAll());
    target.addEventListener("mousedown", (e) => {
      this.setDevice("kbm");
      this.mouseButtons.add(e.button);
    });
    window.addEventListener("mouseup", (e) => this.mouseButtons.delete(e.button));
    target.addEventListener("contextmenu", (e) => e.preventDefault());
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
    if (isTextTarget(e.target)) return;
    if (BLOCKED_KEYS.has(e.code)) e.preventDefault();
    this.setDevice("kbm");
    const live = LIVE_KEYS[e.code || LIVE_CHARS[e.key]];
    if (live && this.enabled && settings.live_adjust) {
      // Key repeat is wanted here: hold to sweep a value.
      e.preventDefault();
      this.onLiveAdjust(live[0], live[1], e.shiftKey);
      return;
    }
    if (e.repeat) return;
    this.keys.add(e.code);
    switch (e.code) {
      case "Escape":
        // Esc never counts as user activation, so it cannot re-capture the mouse.
        this.onAction("back");
        break;
      case "KeyP":
        this.onAction("pause");
        break;
      case "F1":
      case "Backquote":
        this.onAction("dev");
        break;
      case "F3":
        this.onAction("debug");
        break;
      case "F5":
        this.onAction("record");
        break;
      case "KeyK":
        if (this.enabled) this.onAction("self_damage");
        break;
      case "KeyC":
        this.crouchPressed();
        break;
      case "ShiftLeft":
      case "ShiftRight":
        this.sprintPressed = true;
        break;
    }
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
    this.mouseButtons.clear();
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
    const k = (c: string) => this.keys.has(c);
    let mx = (k("KeyD") || k("ArrowRight") ? 1 : 0) - (k("KeyA") || k("ArrowLeft") ? 1 : 0);
    let my = (k("KeyW") || k("ArrowUp") ? 1 : 0) - (k("KeyS") || k("ArrowDown") ? 1 : 0);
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
    // Mouse buttons count only while captured, so clicking UI never shoots.
    const mouseOk = this.locked || this.device === "pad";
    const fire = (this.mouseButtons.has(0) && mouseOk) || this.btnValue(PAD.RT) > 0.3;
    const ads = (this.mouseButtons.has(2) && mouseOk) || this.btnValue(PAD.LT) > 0.3;
    const jump = k("Space") || this.btn(PAD.A);
    const reload = k("KeyR") || this.btn(PAD.X);
    let crouch = settings.crouch_toggle ? this.crouchToggled : k("KeyC") || this.btn(PAD.B) || this.btn(PAD.R3);
    // Sprint: keyboard holds; controller clicks to latch until forward input drops.
    if (sprintPressed && this.device === "pad") this.sprintLatched = true;
    if (my < t.sprint_forward_threshold) this.sprintLatched = false;
    const sprint = this.sprintLatched || ((k("ShiftLeft") || k("ShiftRight")) && this.device !== "pad");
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
