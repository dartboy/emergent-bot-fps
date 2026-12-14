// Pause menu, settings menu and developer tuning panel. Every keyboard shortcut also
// has a clickable control here (browsers reserve some keys, e.g. Esc exits
// pointer lock and F1/F5 may be taken by the browser or OS).

import { ACTIONS, BindAction, actionLabel, canBind, capture, clearBinding, codeLabel, codeOf, codesFor, mouseCode, onBindingsChanged, resetBindings, setBinding } from "./bindings";
import { LiveTarget, SETTING_SLIDERS } from "./liveadjust";
import { MapChoice, MapMode, SideChoice, parseSeed } from "./maps";
import { DEFAULTS, SettingKey, resetSettings, setSetting, settings } from "./settings";
import { originals, savedIds } from "./model";
import { archive, clearLocal, eligible, entries, exportLocal } from "./recordings";
import { TuningMeta } from "./sim";

export interface MenuHooks {
  resume(): void;
  ended(): string;
  session(): string | undefined;
  restart(): void;
  quit(): void;
  chooseModel(id: string): void;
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
  /** Random seed, procedural mode, new round, then play. */
  newMap(): void;
  /** Persist the choice and start a round on it. */
  applyMap(c: MapChoice): void;
  /** One-line description of the current map. */
  currentMap(): string;
  /** Why map changes are refused right now (recording), or null. */
  mapLocked(): string | null;
  /** The opponent setting changed: switch the bot's policy or start a new round. */
  applyOpponent(): void;
  /** Bot temperature or reaction delay changed. */
  configureBot(): void;
  /** One line about the current opponent. */
  currentOpponent(): string;
  /** Open the file picker for an episode or recording to watch. */
  watchEpisode(): void;
  /** Close the episode viewer and go back to the game. */
  exitEpisode(): void;
  /** The episode viewer is open. */
  watching(): boolean;
  /** Open the file picker for a model (manifest.json + .onnx). */
  loadModel(): void;
  /** One line about the loaded model. */
  modelLabel(): string;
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
    const mapLine = el("p", { className: "sub map-line" });
    this.refreshers.push(() => (mapLine.textContent = this.hooks.currentMap()));
    const play = btn("Play", () => this.hooks.resume(), "primary");
    const next = btn("New Map", () => this.hooks.newMap());
    const quit = btn("End match", () => this.hooks.quit());
    const exitViewer = btn("Exit episode viewer", () => this.hooks.exitEpisode());
    this.refreshers.push(() => {
      const w = this.hooks.watching();
      const result = this.hooks.ended();
      play.textContent = w ? "Back to the episode" : result ? result + " · Rematch" : "Play";
      next.style.display = result ? "" : "none";
      quit.style.display = !result && !this.hooks.mapLocked() && settings.map_mode === "procedural" ? "" : "none";
      exitViewer.style.display = w ? "" : "none";
    });
    p.append(
      el("h1", { textContent: "Arena" }),
      mapLine,
      el("p", { className: "sub", textContent: "Click Play to capture the mouse. Gamepads work without capture." }),
      play, next, quit,
      exitViewer,
      btn("Watch episode…", () => this.hooks.watchEpisode()),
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
    p.append(this.buildMapGroup(), this.buildOpponentGroup(), this.buildMatches());
    const controls = el("button", { textContent: "Controls…" });
    controls.addEventListener("click", () => this.show("controls"));
    const reset = el("button", { textContent: "Reset to defaults" });
    reset.addEventListener("click", () => {
      if (this.hooks.mapLocked()) return this.hooks.toast(this.hooks.mapLocked()!);
      resetSettings();
      this.hooks.applyMap({ mode: "playground", side: "A", profile: "standard", seed: "" });
      this.refreshers.forEach((f) => f());
    });
    p.append(grid, el("div", { className: "btnrow" }, controls, reset, back));
  }

  private buildMatches() {
    const h = this.hooks;
    const group = el("div", { className: "map-group" }, el("h3", { textContent: "Matches & recordings" }));
    for (const [key, label] of [["practice", "Unlimited practice"], ["kill_limit", "Kill limit"],
      ["match_seconds", "Time limit (seconds)"], ["auto_record", "Record matches vs bots"],
      ["recording_mb", "Local quota (MB)"]] as const) {
      const flag = typeof settings[key] === "boolean";
      const field = el("input", { type: flag ? "checkbox" : "number", min: "1", step: "1" });
      field.onchange = () => {
        if (flag) setSetting(key, field.checked);
        else if (field.checkValidity() && Number.isSafeInteger(field.valueAsNumber)) setSetting(key, field.valueAsNumber);
        else return field.value = String(settings[key]);
        if (key !== "recording_mb" && settings.map_mode === "procedural") h.restart();
        this.show(this.mode);
      };
      this.refreshers.push(() => {
        if (flag) field.checked = Boolean(settings[key]);
        else field.value = String(settings[key]);
        field.disabled = key !== "recording_mb" && (!!h.mapLocked() ||
          (settings.practice && (key === "kill_limit" || key === "match_seconds")));
      });
      group.append(el("label", { className: "row" }, el("span", { textContent: label }), field));
    }
    const select = el("select", { ariaLabel: "Local recordings" });
    const status = el("p", { className: "sub" });
    const refresh = async () => {
      const list = await entries();
      const used = list.reduce((n, x) => n + x.bytes, 0) / 1024 ** 2;
      status.textContent = used.toFixed(2) + " / " + settings.recording_mb + " MB local · active match excluded";
      const selected = select.value;
      select.replaceChildren(el("option", { value: "", textContent: "All local recordings" }));
      for (const e of list) if (e.id !== h.session()) select.append(el("option", {
        value: e.id, textContent: [e.header.meta.opponent.policy, Math.floor(e.ticks / 60) + "s", e.id.slice(0, 8),
          !eligible(e) ? "excluded" : e.final ? "" : "prefix"].join(" · "),
      }));
      if ([...select.options].some(o => o.value === selected)) select.value = selected;
    };
    const error = (e: unknown) => h.toast(String(e));
    this.refreshers.push(() => { if (this.mode === "settings") refresh().catch(error); });
    const buttons = el("div", { className: "btnrow" });
    for (const action of ["Export recordings (.zip)", "Clear", "Retry saves", "Refresh"]) {
      if (action === "Retry saves" && !import.meta.env.DEV) continue;
      const button = el("button", { textContent: action });
      button.onclick = async () => {
        button.disabled = true;
        try {
          const selected = select.value;
          const list = (await entries()).filter(e => e.id !== h.session() && (!selected || e.id === selected));
          if (action === "Clear") {
            if (list.length && confirm("Clear " + list.length + " selected local recordings? Archived files stay on disk.")) await clearLocal(list);
          } else if (action === "Retry saves") {
            for (const e of list) if (e.final && eligible(e)) await archive(e);
          } else if (action !== "Refresh") await exportLocal(list);
          await refresh();
        } catch (err) { error(err); }
        finally { button.disabled = false; }
      };
      buttons.append(button);
    }
    group.append(status, select, buttons);
    return group;
  }

  /** Settings → Map: mode, seed, side, New Map. Locked while recording. */
  private buildMapGroup() {
    const h = this.hooks;
    const mode = el("select");
    mode.append(el("option", { value: "playground", textContent: "Playground (arena_v1)" }), el("option", { value: "procedural", textContent: "Procedural" }));
    const seed = el("input", { type: "text", className: "text seed", placeholder: "seed (decimal or 0x hex)", spellcheck: false });
    const apply = el("button", { textContent: "Apply", title: "Generate this seed and start a round" });
    const profile = el("select", {}, el("option", { value: "standard", textContent: "Standard" }),
      el("option", { value: "training", textContent: "Training" }));
    const side = el("select");
    for (const [v, t] of [["A", "Side A"], ["B", "Side B"], ["Random", "Random side"]]) side.append(el("option", { value: v, textContent: t }));
    const newMap = el("button", { textContent: "New Map", className: "primary" });
    const note = el("p", { className: "sub" });
    const choice = (): MapChoice => ({ profile: profile.value, mode: mode.value as MapMode, seed: seed.value, side: side.value as SideChoice });
    const refresh = () => {
      mode.value = settings.map_mode;
      seed.value = settings.map_seed;
      side.value = settings.map_side;
      const locked = h.mapLocked();
      const procedural = settings.map_mode === "procedural";
      for (const c of [mode, side, newMap]) c.disabled = locked !== null;
      profile.value = settings.map_profile;
      profile.disabled = seed.disabled = apply.disabled = locked !== null || !procedural;
      seed.classList.remove("bad");
      note.textContent = locked ?? h.currentMap();
      note.classList.toggle("locked", locked !== null);
    };
    // A new round can change the opponent too: refresh every group.
    const start = (c: MapChoice) => {
      h.applyMap(c);
      this.refreshers.forEach((f) => f());
    };
    profile.onchange = () => start(choice());
    mode.addEventListener("change", () => start(choice()));
    side.addEventListener("change", () => {
      // On a procedural map the side change restarts the round on the same seed.
      if (settings.map_mode === "procedural") start(choice());
      else {
        setSetting("map_side", side.value);
        refresh();
      }
    });
    const applySeed = () => {
      if (parseSeed(seed.value) === null) {
        seed.classList.add("bad");
        h.toast("Seed must be a decimal or 0x-hex number below 2^64");
        return;
      }
      start(choice());
    };
    apply.addEventListener("click", applySeed);
    seed.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key === "Enter") applySeed();
    });
    newMap.addEventListener("click", () => {
      h.newMap();
      this.refreshers.forEach((f) => f());
    });
    this.refreshers.push(refresh);
    refresh();
    return el(
      "div",
      { className: "map-group" },
      el("h3", { textContent: "Map" }),
      el("label", { className: "row" }, el("span", { textContent: "Mode" }), mode),
      el("label", { className: "row" }, el("span", { textContent: "Profile" }), profile),
      el("label", { className: "row" }, el("span", { textContent: "Seed" }), seed, apply),
      el("label", { className: "row" }, el("span", { textContent: "Side" }), side),
      el("div", { className: "btnrow" }, newMap),
      note,
    );
  }

  /** Settings → Opponent: dummy or bot policy, temperature, reaction delay. */
  private buildOpponentGroup() {
    const h = this.hooks;
    const kind = el("select");
    for (const [v, t] of [
      ["dummy", "Strafing dummy (doesn't shoot)"],
      ...["Classic", "Hesitant", "Overcorrector", "Tagger", "Camper", "Parkour"].map(t => ["scripted:" + t.toLowerCase(), t]),
      ["random", "Bot · random"],
      ["model", "Bot · trained model (ONNX)"],
    ]) kind.append(el("option", { value: v, textContent: t }));
    const note = el("p", { className: "sub" });
    const temp = sliderRow("Bot temperature", 0, 2, 0.05, () => settings.bot_temperature, (v) => {
      setSetting("bot_temperature", v);
      h.configureBot();
      note.textContent = h.currentOpponent();
    }, DEFAULTS.bot_temperature);
    const react = sliderRow("Bot reaction delay (ms)", 0, 500, 10, () => settings.bot_reaction_ms, (v) => {
      setSetting("bot_reaction_ms", v);
      h.configureBot();
      note.textContent = h.currentOpponent();
    }, DEFAULTS.bot_reaction_ms);
    for (const r of [temp, react]) r.row.classList.add("slider");
    const loadModel = el("button", { textContent: "Load model…", title: "Pick manifest.json and the .onnx file from an export folder" });
    loadModel.addEventListener("click", () => h.loadModel());
    const models = el("select", { ariaLabel: "Trained model" });
    models.onchange = () => { if (models.value) h.chooseModel(models.value); };
    const modelLine = el("span", { className: "sub" });
    const refresh = () => {
      kind.value = settings.opponent;
      const locked = h.mapLocked();
      kind.disabled = locked !== null;
      temp.refresh();
      react.refresh();
      for (const i of [temp.row, react.row].flatMap((r) => Array.from(r.querySelectorAll("input")))) i.disabled = locked !== null;
      note.textContent = locked ?? h.currentOpponent();
      note.classList.toggle("locked", locked !== null);
      modelLine.textContent = h.modelLabel();
      models.disabled = loadModel.disabled = locked !== null;
      models.replaceChildren(el("option", { value: "", textContent: "Choose a model…" }));
      for (const o of originals) models.append(el("option", { value: o.id, textContent: "Original Fragger · iteration " + o.iteration }));
      models.value = settings.opponent === "model" ? settings.model_id : "";
      savedIds().then(ids => {
        for (const id of ids) if (![...models.options].some(o => o.value === id)) models.append(el("option", { value: id, textContent: id }));
        if (settings.opponent === "model") models.value = settings.model_id;
      }).catch(console.warn);
    };
    kind.addEventListener("change", () => {
      setSetting("opponent", kind.value);
      h.applyOpponent();
      refresh();
    });
    this.refreshers.push(refresh);
    refresh();
    return el(
      "div",
      { className: "map-group" },
      el("h3", { textContent: "Opponent" }),
      el("label", { className: "row" }, el("span", { textContent: "Procedural maps" }), kind),
      models,
      el("div", { className: "btnrow" }, loadModel, modelLine),
      temp.row,
      react.row,
      note,
    );
  }

  private devCheck(k: "show_bot_vision" | "live_adjust" | "bot_vision_from_bot", label: string) {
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
      this.devCheck("show_bot_vision", "Show bot vision (96×96 sensor)"),
      this.devCheck("bot_vision_from_bot", "…from the bot's own camera (actor 1) instead of the player's"),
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
