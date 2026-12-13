// In-game live adjust: two slots, each bound to a player setting or a dev
// tuning value, stepped with [ ] (slot A) and - = (slot B) while playing, so
// the change is felt immediately. Shift multiplies the step by 10.
// Settings save as usual; tuning values last for the session (use presets).

import { actionLabel, onBindingsChanged } from "./bindings";
import { setSetting, settings, SettingKey, onSettingsChanged } from "./settings";
import { TuningMeta } from "./sim";

export interface LiveTarget {
  id: string;
  label: string;
  group: string;
  min: number;
  max: number;
  step: number;
  get(): number;
  set(v: number): void;
}

/** Player settings that can be live-adjusted: key, label, min, max, step. */
export const SETTING_SLIDERS: [SettingKey, string, number, number, number][] = [
  ["fov", "Field of view (horizontal, 16:9)", 60, 120, 1],
  ["mouse_sensitivity", "Mouse sensitivity (horizontal)", 0.1, 10, 0.05],
  ["mouse_pitch_ratio", "Mouse vertical ratio", 0.2, 2, 0.05],
  ["ads_sensitivity_mult", "Aim-down-sights multiplier", 0.2, 1.5, 0.05],
  ["stick_sensitivity", "Stick sensitivity", 0.1, 3, 0.05],
  ["stick_deadzone_inner", "Stick inner deadzone", 0, 0.4, 0.01],
  ["stick_deadzone_outer", "Stick outer deadzone", 0.6, 1, 0.01],
  ["stick_curve_exponent", "Stick response curve", 1, 4, 0.1],
];

export interface TuningAccess {
  get(name: string): number;
  set(name: string, v: number): number;
  /** Reason tuning can't change right now (e.g. recording), or null. */
  locked(): string | null;
}

export function buildTargets(meta: TuningMeta[], tuning: TuningAccess): LiveTarget[] {
  const out: LiveTarget[] = SETTING_SLIDERS.map(([k, label, min, max, step]) => ({
    id: `s:${k}`,
    label,
    group: "Settings",
    min,
    max,
    step,
    get: () => settings[k] as number,
    set: (v: number) => setSetting(k, v as never),
  }));
  for (const m of meta) {
    out.push({
      id: `t:${m.name}`,
      label: m.name,
      group: `Dev · ${m.category}`,
      min: m.min,
      max: m.max,
      step: m.step,
      get: () => tuning.get(m.name),
      set: (v: number) => void tuning.set(m.name, v),
    });
  }
  return out;
}

function decimals(step: number) {
  const s = String(step);
  return s.includes(".") ? s.split(".")[1].length : 0;
}

const slotKeys = (slot: 0 | 1) =>
  slot === 0 ? `↓ ${actionLabel("live_a_down")} · ↑ ${actionLabel("live_a_up")}` : `↓ ${actionLabel("live_b_down")} · ↑ ${actionLabel("live_b_up")}`;

export class LiveAdjust {
  private byId = new Map<string, LiveTarget>();
  private root = document.getElementById("live-adjust")!;
  private rows: HTMLElement[] = [];
  private flashTimers = [0, 0];

  constructor(readonly targets: LiveTarget[], private tuning: TuningAccess, private toast: (t: string) => void) {
    for (const t of targets) this.byId.set(t.id, t);
    onSettingsChanged(() => this.render());
    onBindingsChanged(() => this.render());
    this.render();
  }

  slotTarget(slot: 0 | 1): LiveTarget | undefined {
    return this.byId.get(slot === 0 ? settings.live_slot_a : settings.live_slot_b);
  }

  step(slot: 0 | 1, dir: -1 | 1, big: boolean) {
    const t = this.slotTarget(slot);
    if (!t) return;
    if (t.id.startsWith("t:")) {
      const why = this.tuning.locked();
      if (why) {
        this.toast(why);
        return;
      }
    }
    const d = decimals(t.step);
    const raw = t.get() + dir * t.step * (big ? 10 : 1);
    // Snap to the step grid so repeated presses never drift.
    const snapped = Math.round(raw / t.step) * t.step;
    const v = Math.min(t.max, Math.max(t.min, parseFloat(snapped.toFixed(d))));
    t.set(v);
    this.render();
    const row = this.rows[slot];
    if (row) {
      row.classList.add("flash");
      clearTimeout(this.flashTimers[slot]);
      this.flashTimers[slot] = window.setTimeout(() => row.classList.remove("flash"), 180);
    }
  }

  /** Redraw the top-right panel (cheap; called on change and on resume). */
  render() {
    const show = settings.live_adjust;
    this.root.style.display = show ? "block" : "none";
    if (!show) return;
    this.rows = [];
    const kids: HTMLElement[] = [];
    for (const slot of [0, 1] as const) {
      const t = this.slotTarget(slot);
      if (!t) continue;
      const v = t.get();
      const frac = t.max > t.min ? (v - t.min) / (t.max - t.min) : 0;
      const row = document.createElement("div");
      row.className = "la-row";
      row.innerHTML =
        `<div class="la-head"><span class="la-name"></span><span class="la-val"></span></div>` +
        `<div class="la-bar"><div class="la-fill"></div></div>` +
        `<div class="la-keys"></div>`;
      (row.querySelector(".la-name") as HTMLElement).textContent = t.label;
      (row.querySelector(".la-val") as HTMLElement).textContent = v.toFixed(decimals(t.step));
      (row.querySelector(".la-fill") as HTMLElement).style.width = `${(Math.min(1, Math.max(0, frac)) * 100).toFixed(1)}%`;
      (row.querySelector(".la-keys") as HTMLElement).textContent = `${slotKeys(slot)} · step ${t.step} (Shift ×10)`;
      this.rows[slot] = row;
      kids.push(row);
    }
    if (kids.length === 0) {
      const hint = document.createElement("div");
      hint.className = "la-keys";
      hint.textContent = "Live adjust: pick a value in Settings";
      kids.push(hint);
    }
    this.root.replaceChildren(...kids);
  }
}
