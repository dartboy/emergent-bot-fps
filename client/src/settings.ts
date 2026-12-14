// Player settings, saved in localStorage.

/** Degrees per mouse count = mouse_sensitivity * MOUSE_YAW (Source/Quake m_yaw). */
export const MOUSE_YAW = 0.022;

export const DEFAULTS = {
  /** Horizontal FOV at 16:9, converted to vertical (Hor+). */
  fov: 90,
  /** Horizontal mouse look; vertical is this times mouse_pitch_ratio. */
  mouse_sensitivity: 2.0,
  /** Vertical mouse look relative to horizontal (1 = same). */
  mouse_pitch_ratio: 1.0,
  /** Ask for raw mouse counts (skips OS pointer acceleration) when capturing. */
  raw_mouse: true,
  stick_sensitivity: 1.0,
  ads_sensitivity_mult: 0.8,
  invert_y: false,
  crouch_toggle: false,
  stick_deadzone_inner: 0.12,
  stick_deadzone_outer: 0.95,
  stick_curve_exponent: 2.0,
  aim_assist: true,
  show_debug: true,
  /** In-game live adjust: [ ] change slot A, - = change slot B. */
  live_adjust: false,
  live_slot_a: "s:mouse_sensitivity",
  live_slot_b: "",
  /** Developer view of the bot vision sensor. */
  show_bot_vision: false,
  /** "playground" (arena_v1) or "procedural" (generated from map_seed). */
  map_mode: "playground",
  /** Last procedural map seed, as a decimal string ("" = none yet). */
  map_seed: "",
  /** Player side on procedural maps: "A", "B" or "Random". */
  map_side: "A",
  /** Opponent on procedural maps: "dummy" (scripted strafe) or a bot: "scripted:<preset>", "random" or "model" (a loaded ONNX model). */
  opponent: "scripted:classic",
  model_id: "",
  map_profile: "standard",
  kill_limit: 5,
  match_seconds: 300,
  practice: false,
  auto_record: import.meta.env.DEV,
  recording_mb: 256,
  /** Bot sampling temperature: 0 = always its most likely action. */
  bot_temperature: 0,
  /** Extra delay before the bot acts on a decision, in ms (rounded to ticks). */
  bot_reaction_ms: 0,
  /** The developer vision view shows the bot's own camera instead of the player's. */
  bot_vision_from_bot: false,
};

export type Settings = typeof DEFAULTS;
export type SettingKey = keyof Settings;

const KEY = "fps.settings.v1";
const listeners: (() => void)[] = [];

function load(): Settings {
  const s: Settings = { ...DEFAULTS };
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    for (const k of Object.keys(DEFAULTS) as SettingKey[]) {
      if (typeof raw[k] === typeof DEFAULTS[k]) (s as Record<string, unknown>)[k] = raw[k];
    }
    if (raw.opponent === "scripted") {
      s.opponent = "scripted:classic";
      localStorage.setItem(KEY, JSON.stringify({ ...raw, opponent: s.opponent }));
    }
  } catch {
    // Corrupt storage: fall back to defaults.
  }
  return s;
}

export const settings: Settings = load();

export function setSetting<K extends SettingKey>(k: K, v: Settings[K]) {
  settings[k] = v;
  save();
  listeners.forEach((f) => f());
}

export function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
  } catch {
    // Storage full or disabled: settings stay for this session only.
  }
}

export function resetSettings() {
  Object.assign(settings, DEFAULTS);
  save();
  listeners.forEach((f) => f());
}

export function onSettingsChanged(f: () => void) {
  listeners.push(f);
}
