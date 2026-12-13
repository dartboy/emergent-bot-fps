// Pause menu, settings menu and developer tuning panel, ported from
// menus.gd, settings_menu.gd and dev_panel.gd. Every keyboard shortcut also
// has a clickable control here (browsers reserve some keys, e.g. Esc exits
// pointer lock and F1/F5 may be taken by the browser or OS).

import { ACTIONS, BindAction, actionLabel, canBind, capture, clearBinding, codeLabel, codeOf, codesFor, mouseCode, onBindingsChanged, resetBindings, setBinding } from "./bindings";
import { LiveTarget, SETTING_SLIDERS } from "./liveadjust";
import { DEFAULTS, SettingKey, resetSettings, setSetting, settings } from "./settings";
import { TuningMeta } from "./sim";

export interface MenuHooks {
  resume(): void;
  getTuning(name: string): number;
  setTuning(name: string, v: number): number;
  tuningJson(): string;
  respawnDummies(): void;
  toggleRecord(): void;
  isRecording(): boolean;
  selfDamage(): void;
  toggleDebug(): void;
  saveSnapshot(): void;
  restoreSnapshot(): void;
  stateHash(): string;
  toast(t: string): void;
}

const $ = (id: string) => document.getElementById(id)!;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = document.createElement(tag);
  Object.assign(e, props);
  for (const k of kids) e.append(k);
  return e;
}

function decimals(step: number) {
  const s = String(step);
  return s.includes(".") ? s.split(".")[1].length : 0;
}

/** Slider + number readout row. */
function sliderRow(label: string, min: number, max: number, step: number, get: () => number, set: (v: number) => number | void, def?: number) {
  const input = el("input", { type: "range", min: String(min), max: String(max), step: String(step) });
  const out = el("input", { type: "number", min: String(min), max: String(max), step: String(step), className: "num" });
  const d = decimals(step);
  const refresh = () => {
    const v = get();
    input.value = String(v);
    out.value = v.toFixed(d);
    row.classList.toggle("changed", def !== undefined && Math.abs(v - def) > step / 2);
  };
  const apply = (v: number) => {
    if (!Number.isFinite(v)) return;
    set(v);
    refresh();
  };
  input.addEventListener("input", () => apply(parseFloat(input.value)));
  out.addEventListener("change", () => apply(parseFloat(out.value)));
  const row = el("label", { className: "row" }, el("span", { textContent: label }), input, out);
  if (def !== undefined) row.title = `default ${def}`;
  refresh();
  return { row, refresh };
}

const PRESET_KEY = "fps.presets.v1";

export class Menus {
  mode: "playing" | "paused" | "settings" | "controls" | "dev" = "paused";
  private refreshers: (() => void)[] = [];
  /** Ends an in-progress "press a key" capture, if any. */
  private endCapture: (() => void) | null = null;

  constructor(private hooks: MenuHooks, private tuningMeta: TuningMeta[], private liveTargets: LiveTarget[]) {
    this.buildPause();
    this.buildSettings();
    this.buildControls();
    this.buildDev();
    this.show("paused");
  }

  get open() {
    return this.mode !== "playing";
  }

  show(mode: Menus["mode"]) {
    this.endCapture?.();
    this.mode = mode;
    $("overlay").style.display = mode === "playing" ? "none" : "flex";
    $("pause-menu").style.display = mode === "paused" ? "block" : "none";
    $("settings-menu").style.display = mode === "settings" ? "block" : "none";
    $("controls-menu").style.display = mode === "controls" ? "block" : "none";
    $("dev-panel").style.display = mode === "dev" ? "block" : "none";
    if (mode !== "playing") this.refreshers.forEach((f) => f());
  }

  private buildPause() {
    const p = $("pause-menu");
    const help = el("pre", { className: "help" });
    const btn = (text: string, f: () => void, cls = "") => {
      const b = el("button", { textContent: text, className: cls });
      b.addEventListener("click", f);
      return b;
    };
    p.append(
      el("h1", { textContent: "Arena" }),
      el("p", { className: "sub", textContent: "Click Play to capture the mouse. Gamepads work without capture." }),
      btn("Play", () => this.hooks.resume(), "primary"),
      btn("Settings", () => this.show("settings")),
      btn("Controls", () => this.show("controls")),
      btn("Dev tuning", () => this.show("dev")),
      el(
        "div",
        { className: "btnrow" },
        btn("Toggle debug readout", () => this.hooks.toggleDebug()),
        btn("Take 25 damage", () => this.hooks.selfDamage()),
      ),
      help,
    );
    const L = actionLabel;
    const refreshHelp = () =>
      (help.textContent =
        `Move ${L("move_forward")}, ${L("move_left")}, ${L("move_back")}, ${L("move_right")} · Look mouse\n` +
        `Jump ${L("jump")} · Crouch/slide ${L("crouch")} · Sprint ${L("sprint")} (crouch + sprint = crouch sprint)\n` +
        `Fire ${L("fire")} · Aim ${L("ads")} · Reload ${L("reload")} · Pause Esc · Pause/resume ${L("pause")}\n` +
        `Dev panel ${L("dev")} · Debug ${L("debug")} · Record ${L("record")} · Self-damage ${L("self_damage")}\n` +
        `Live adjust A ${L("live_a_down")} ${L("live_a_up")} · B ${L("live_b_down")} ${L("live_b_up")} (turn on in Settings)\n` +
        "Pad: left stick move · right stick look · A jump · B/R3 crouch · L3 sprint (latches)\n" +
        "     RT fire · LT aim · X reload · Start pause · Back dev panel");
    refreshHelp();
    onBindingsChanged(refreshHelp);
  }

  /** Rebinding: two slots per action; click a slot, then press a key or mouse button. */
  private buildControls() {
    const p = $("controls-menu");
    const note = el("p", {
      className: "sub",
      textContent:
        "Click a slot, then press any key or mouse button (side buttons included). Esc cancels. " +
        "A key already in use moves to the new action. Esc itself is fixed; gamepad buttons are not rebindable.",
    });
    p.append(el("h2", { textContent: "Controls" }), note);
    const list = el("div");
    let group = "";
    for (const a of ACTIONS) {
      if (a.group !== group) {
        group = a.group;
        list.append(el("div", { className: "bind-group", textContent: group }));
      }
      const row = el("div", { className: "bind-row" }, el("span", { textContent: a.label }));
      for (const slot of [0, 1] as const) {
        const b = el("button", { className: "bind" });
        const x = el("button", { className: "clear", textContent: "×", title: "Clear" });
        const refresh = () => {
          const c = codesFor(a.id)[slot];
          b.textContent = codeLabel(c);
          b.title = c || "unbound";
          b.classList.toggle("empty", !c);
          b.classList.remove("listening");
        };
        b.addEventListener("click", () => this.listen(a.id, slot, b));
        x.addEventListener("click", () => clearBinding(a.id, slot));
        onBindingsChanged(refresh);
        this.refreshers.push(refresh);
        refresh();
        row.append(b, x);
      }
      list.append(row);
    }
    const back = el("button", { textContent: "Back" });
    back.addEventListener("click", () => this.show("paused"));
    const reset = el("button", { textContent: "Reset controls to defaults" });
    reset.addEventListener("click", () => {
      resetBindings();
      this.hooks.toast("Controls reset");
    });
    p.append(list, el("div", { className: "btnrow" }, reset, back));
  }

  /** Wait for the next key or mouse button and bind it to `a`'s slot. */
  private listen(a: BindAction, slot: 0 | 1, btn: HTMLButtonElement) {
    this.endCapture?.();
    capture.active = true;
    btn.textContent = "Press a key or button…";
    btn.classList.add("listening");
    const swallow = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
    };
    const finish = (code: string | null) => {
      end();
      if (code === null) return this.refreshers.forEach((f) => f());
      const stolen = setBinding(a, slot, code);
      if (stolen.length) this.hooks.toast(`${codeLabel(code)} moved from ${stolen.join(", ")}`, );
      // Eat the one click / context menu / auxclick that follows a bound mouse press.
      const m = /^Mouse(\d+)$/.exec(code);
      if (m) {
        const t = m[1] === "0" ? "click" : m[1] === "2" ? "contextmenu" : "auxclick";
        const once = (e: Event) => {
          swallow(e);
          window.removeEventListener(t, once, true);
        };
        window.addEventListener(t, once, true);
        setTimeout(() => window.removeEventListener(t, once, true), 1000);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      swallow(e);
      if (e.repeat) return;
      const code = codeOf(e);
      if (code === "Escape") finish(null);
      else if (code && canBind(code)) finish(code);
    };
    const onMouse = (e: MouseEvent) => {
      swallow(e);
      finish(mouseCode(e.button));
    };
    const end = () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("mousedown", onMouse, true);
      capture.active = false;
      this.endCapture = null;
    };
    // Start on the next tick so the click that opened this doesn't count.
    setTimeout(() => {
      if (!btn.classList.contains("listening")) return;
      window.addEventListener("keydown", onKey, true);
      window.addEventListener("mousedown", onMouse, true);
    });
    this.endCapture = () => {
      end();
      this.refreshers.forEach((f) => f());
    };
  }

  private buildSettings() {
    const p = $("settings-menu");
    p.append(el("h2", { textContent: "Settings" }));
    const grid = el("div", { className: "grid" });
    for (const [k, label, min, max, step] of SETTING_SLIDERS) {
      const r = sliderRow(label, min, max, step, () => settings[k] as number, (v) => setSetting(k, v as never), DEFAULTS[k] as number);
      this.refreshers.push(r.refresh);
      grid.append(r.row);
    }
    const checks: [SettingKey, string][] = [
      ["invert_y", "Invert look Y"],
      ["crouch_toggle", "Toggle crouch"],
      ["aim_assist", "Aim assist (controller)"],
      ["show_debug", "Show debug readout"],
      ["raw_mouse", "Raw mouse input (skip OS acceleration; applies on next capture)"],
      ["live_adjust", "Live adjust in game (keys in Controls), Shift ×10"],
    ];
    for (const [k, label] of checks) {
      const c = el("input", { type: "checkbox" });
      c.addEventListener("change", () => setSetting(k, c.checked as never));
      this.refreshers.push(() => (c.checked = settings[k] as boolean));
      grid.append(el("label", { className: "row check" }, c, el("span", { textContent: label })));
    }
    for (const [slot, key] of [["A", "live_slot_a"], ["B", "live_slot_b"]] as const) {
      const sel = this.liveSelect(key);
      grid.append(el("label", { className: "row live" }, el("span", { textContent: `Live adjust slot ${slot}` }), sel));
    }
    const back = el("button", { textContent: "Back" });
    back.addEventListener("click", () => this.show("paused"));
    const controls = el("button", { textContent: "Controls…" });
    controls.addEventListener("click", () => this.show("controls"));
    const reset = el("button", { textContent: "Reset to defaults" });
    reset.addEventListener("click", () => {
      resetSettings();
      this.refreshers.forEach((f) => f());
    });
    p.append(grid, el("div", { className: "btnrow" }, controls, reset, back));
  }

  private devCheck(k: "show_bot_vision" | "live_adjust", label: string) {
    const c = el("input", { type: "checkbox" });
    c.addEventListener("change", () => setSetting(k, c.checked));
    this.refreshers.push(() => (c.checked = settings[k]));
    return el("label", { className: "row check" }, c, el("span", { textContent: label }));
  }

  /** Dropdown of live-adjust targets, grouped, bound to a slot setting. */
  private liveSelect(key: "live_slot_a" | "live_slot_b") {
    const sel = el("select", { className: "wide-select" });
    sel.append(el("option", { value: "", textContent: "— none —" }));
    const groups = new Map<string, HTMLOptGroupElement>();
    for (const t of this.liveTargets) {
      let g = groups.get(t.group);
      if (!g) {
        g = el("optgroup", { label: t.group });
        groups.set(t.group, g);
        sel.append(g);
      }
      g.append(el("option", { value: t.id, textContent: t.label }));
    }
    sel.addEventListener("change", () => setSetting(key, sel.value));
    this.refreshers.push(() => (sel.value = settings[key]));
    return sel;
  }

  private buildDev() {
    const p = $("dev-panel");
    const h = this.hooks;
    const status = el("span", { className: "status" });
    const btn = (text: string, f: () => void) => {
      const b = el("button", { textContent: text });
      b.addEventListener("click", f);
      return b;
    };
    const presetName = el("input", { type: "text", placeholder: "preset name", className: "text" });
    const presetSelect = el("select");
    const presets = (): Record<string, Record<string, number>> => {
      try {
        return JSON.parse(localStorage.getItem(PRESET_KEY) ?? "{}");
      } catch {
        return {};
      }
    };
    const refreshPresets = () => {
      presetSelect.replaceChildren(el("option", { value: "", textContent: "— presets —" }), ...Object.keys(presets()).map((n) => el("option", { value: n, textContent: n })));
    };
    refreshPresets();
    const recBtn = btn("Record", () => {
      h.toggleRecord();
      recBtn.textContent = h.isRecording() ? "Stop recording" : "Record";
    });
    this.refreshers.push(() => (recBtn.textContent = h.isRecording() ? "Stop recording" : "Record"));

    p.append(
      el("h2", { textContent: "Developer tuning" }),
      el(
        "div",
        { className: "btnrow" },
        btn("Back", () => this.show("paused")),
        btn("Resume", () => h.resume()),
        btn("Defaults", () => {
          for (const m of this.tuningMeta) h.setTuning(m.name, m.default);
          this.refreshers.forEach((f) => f());
          h.toast("Tuning reset to defaults");
        }),
        btn("Copy JSON", async () => {
          const json = h.tuningJson();
          try {
            await navigator.clipboard.writeText(json);
            h.toast("Tuning JSON copied");
          } catch {
            prompt("Copy tuning JSON:", json);
          }
        }),
        btn("Respawn dummies", () => h.respawnDummies()),
        recBtn,
      ),
      el(
        "div",
        { className: "btnrow" },
        presetName,
        btn("Save preset", () => {
          const name = presetName.value.trim();
          if (!name) return;
          const all = presets();
          all[name] = JSON.parse(h.tuningJson());
          localStorage.setItem(PRESET_KEY, JSON.stringify(all));
          refreshPresets();
          h.toast(`Saved preset "${name}"`);
        }),
        presetSelect,
        btn("Load", () => {
          const v = presets()[presetSelect.value];
          if (!v) return;
          for (const [k, x] of Object.entries(v)) h.setTuning(k, x);
          this.refreshers.forEach((f) => f());
          h.toast(`Loaded preset "${presetSelect.value}"`);
        }),
      ),
      el(
        "div",
        { className: "btnrow" },
        btn("Save snapshot", () => h.saveSnapshot()),
        btn("Restore snapshot", () => h.restoreSnapshot()),
        btn("State hash", () => (status.textContent = h.stateHash())),
        status,
      ),
      this.devCheck("show_bot_vision", "Show bot vision (player camera, 96×96 sensor)"),
      this.devCheck("live_adjust", "Live adjust in game (pick values in Settings, keys in Controls)"),
    );
    const byCat = new Map<string, TuningMeta[]>();
    for (const m of this.tuningMeta) {
      if (!byCat.has(m.category)) byCat.set(m.category, []);
      byCat.get(m.category)!.push(m);
    }
    const cols = el("div", { className: "dev-cols" });
    for (const [cat, items] of byCat) {
      const sec = el("details", { open: true }, el("summary", { textContent: cat }));
      for (const m of items) {
        const r = sliderRow(m.name, m.min, m.max, m.step, () => h.getTuning(m.name), (v) => h.setTuning(m.name, v), m.default);
        this.refreshers.push(r.refresh);
        sec.append(r.row);
      }
      cols.append(sec);
    }
    p.append(cols);
  }
}
