// Rebindable keyboard and mouse controls, saved in localStorage.
//
// A binding is a code string: a KeyboardEvent.code ("KeyW", "ShiftLeft",
// "BracketLeft", …) or "Mouse<button>" (0 left, 1 middle, 2 right, 3 back
// side button, 4 forward side button, higher on mice that report more).
// Each action has two slots. Binding a code steals it from any other action.
// Esc is fixed (it always exits pointer capture in browsers). Gamepad buttons
// are not rebindable.

export type BindAction =
  | "move_forward" | "move_back" | "move_left" | "move_right"
  | "jump" | "crouch" | "sprint"
  | "fire" | "ads" | "reload"
  | "pause" | "dev" | "debug" | "record" | "self_damage"
  | "live_a_down" | "live_a_up" | "live_b_down" | "live_b_up";

export interface ActionDef {
  id: BindAction;
  label: string;
  group: string;
  defaults: [string, string];
}

export const ACTIONS: ActionDef[] = [
  { id: "move_forward", label: "Move forward", group: "Movement", defaults: ["KeyW", "ArrowUp"] },
  { id: "move_back", label: "Move back", group: "Movement", defaults: ["KeyS", "ArrowDown"] },
  { id: "move_left", label: "Strafe left", group: "Movement", defaults: ["KeyA", "ArrowLeft"] },
  { id: "move_right", label: "Strafe right", group: "Movement", defaults: ["KeyD", "ArrowRight"] },
  { id: "jump", label: "Jump", group: "Movement", defaults: ["Space", ""] },
  { id: "crouch", label: "Crouch / slide", group: "Movement", defaults: ["KeyC", ""] },
  { id: "sprint", label: "Sprint", group: "Movement", defaults: ["ShiftLeft", "ShiftRight"] },
  { id: "fire", label: "Fire", group: "Combat", defaults: ["Mouse0", ""] },
  { id: "ads", label: "Aim down sights", group: "Combat", defaults: ["Mouse2", ""] },
  { id: "reload", label: "Reload", group: "Combat", defaults: ["KeyR", ""] },
  { id: "pause", label: "Pause / resume", group: "Interface", defaults: ["KeyP", ""] },
  { id: "dev", label: "Dev panel", group: "Interface", defaults: ["Backquote", "F1"] },
  { id: "debug", label: "Debug readout", group: "Interface", defaults: ["F3", ""] },
  { id: "record", label: "Record", group: "Interface", defaults: ["F5", ""] },
  { id: "self_damage", label: "Take 25 damage", group: "Interface", defaults: ["KeyK", ""] },
  { id: "live_a_down", label: "Slot A down", group: "Live adjust", defaults: ["BracketLeft", ""] },
  { id: "live_a_up", label: "Slot A up", group: "Live adjust", defaults: ["BracketRight", ""] },
  { id: "live_b_down", label: "Slot B down", group: "Live adjust", defaults: ["Minus", "NumpadSubtract"] },
  { id: "live_b_up", label: "Slot B up", group: "Live adjust", defaults: ["Equal", "NumpadAdd"] },
];

/** Live-adjust actions: slot and direction. */
export const LIVE_ACTIONS: Partial<Record<BindAction, [0 | 1, -1 | 1]>> = {
  live_a_down: [0, -1], live_a_up: [0, 1], live_b_down: [1, -1], live_b_up: [1, 1],
};

/** Codes that can never be bound. */
const RESERVED = new Set(["Escape", ""]);

type Table = Record<BindAction, [string, string]>;
const KEY = "fps.bindings.v1";
const listeners: (() => void)[] = [];

function defaults(): Table {
  return Object.fromEntries(ACTIONS.map((a) => [a.id, [...a.defaults]])) as Table;
}

function load(): Table {
  const t = defaults();
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    for (const a of ACTIONS) {
      const v = raw[a.id];
      if (Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === "string")) t[a.id] = [v[0], v[1]];
    }
  } catch {
    // Corrupt storage: defaults.
  }
  return t;
}

const table: Table = load();
let byCode = new Map<string, BindAction[]>();
function reindex() {
  byCode = new Map();
  for (const a of ACTIONS) {
    for (const c of table[a.id]) {
      if (!c) continue;
      if (!byCode.has(c)) byCode.set(c, []);
      byCode.get(c)!.push(a.id);
    }
  }
}
reindex();

function changed() {
  reindex();
  try {
    localStorage.setItem(KEY, JSON.stringify(table));
  } catch {
    // Storage disabled: session only.
  }
  listeners.forEach((f) => f());
}

/** The two codes bound to an action ("" = empty slot). */
export function codesFor(a: BindAction): readonly [string, string] {
  return table[a];
}

/** Actions bound to a code. */
export function actionsFor(code: string): readonly BindAction[] {
  return byCode.get(code) ?? [];
}

export function isBound(code: string) {
  return byCode.has(code);
}

export function canBind(code: string) {
  return !RESERVED.has(code);
}

/**
 * Bind `code` to slot 0 or 1 of an action. The code is removed from every
 * other action; returns the labels of the actions it was taken from.
 */
export function setBinding(a: BindAction, slot: 0 | 1, code: string): string[] {
  if (!canBind(code)) return [];
  const stolen: string[] = [];
  for (const d of ACTIONS) {
    const t = table[d.id];
    for (const s of [0, 1] as const) {
      if (t[s] === code && !(d.id === a && s === slot)) {
        t[s] = "";
        if (d.id !== a) stolen.push(d.label);
      }
    }
  }
  table[a][slot] = code;
  changed();
  return stolen;
}

export function clearBinding(a: BindAction, slot: 0 | 1) {
  table[a][slot] = "";
  changed();
}

export function resetBindings() {
  Object.assign(table, defaults());
  changed();
}

export function onBindingsChanged(f: () => void) {
  listeners.push(f);
}

/** While true, the bindings menu is waiting for a press: gameplay input ignores everything. */
export const capture = { active: false };

export function mouseCode(button: number) {
  return `Mouse${button}`;
}

/** Fallback by character when a synthetic key event has no `code`. */
const CHAR_CODES: Record<string, string> = {
  "[": "BracketLeft", "{": "BracketLeft", "]": "BracketRight", "}": "BracketRight",
  "-": "Minus", "_": "Minus", "=": "Equal", "+": "Equal", " ": "Space", "`": "Backquote",
  ";": "Semicolon", "'": "Quote", ",": "Comma", ".": "Period", "/": "Slash", "\\": "Backslash",
  Shift: "ShiftLeft", Control: "ControlLeft", Alt: "AltLeft",
};

export function codeOf(e: KeyboardEvent): string {
  if (e.code) return e.code;
  const k = e.key ?? "";
  if (/^[a-z]$/i.test(k)) return `Key${k.toUpperCase()}`;
  if (/^[0-9]$/.test(k)) return `Digit${k}`;
  if (/^(F\d+|Arrow\w+|Escape|Tab|Enter|Backspace)$/.test(k)) return k;
  return CHAR_CODES[k] ?? "";
}

const MOUSE_NAMES = ["Mouse left", "Mouse middle", "Mouse right", "Mouse 4 (back)", "Mouse 5 (forward)"];
const KEY_NAMES: Record<string, string> = {
  BracketLeft: "[", BracketRight: "]", Minus: "-", Equal: "=", Backquote: "`", Semicolon: ";", Quote: "'",
  Comma: ",", Period: ".", Slash: "/", Backslash: "\\", Space: "Space", ArrowUp: "↑", ArrowDown: "↓",
  ArrowLeft: "←", ArrowRight: "→", NumpadAdd: "Num +", NumpadSubtract: "Num -", NumpadMultiply: "Num *",
  NumpadDivide: "Num /", NumpadEnter: "Num Enter", NumpadDecimal: "Num .",
};

/** Short human name for a code. */
export function codeLabel(code: string): string {
  if (!code) return "—";
  const m = /^Mouse(\d+)$/.exec(code);
  if (m) return MOUSE_NAMES[+m[1]] ?? `Mouse ${+m[1] + 1}`;
  if (KEY_NAMES[code]) return KEY_NAMES[code];
  if (code.startsWith("Key")) return code.slice(3);
  if (code.startsWith("Digit")) return code.slice(5);
  if (code.startsWith("Numpad")) return `Num ${code.slice(6)}`;
  const side = /^(Shift|Control|Alt|Meta)(Left|Right)$/.exec(code);
  if (side) return `${side[2] === "Left" ? "L" : "R"} ${side[1] === "Control" ? "Ctrl" : side[1]}`;
  return code;
}

/** "W / ↑" style label of an action's bindings. */
export function actionLabel(a: BindAction): string {
  const c = table[a].filter(Boolean).map(codeLabel);
  return c.length ? c.join(" / ") : "unbound";
}
