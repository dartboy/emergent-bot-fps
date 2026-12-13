// Player settings, saved in localStorage. Ported from scripts/autoload/settings.gd.

/** Degrees per mouse count = mouse_sensitivity * MOUSE_YAW (Source/Quake m_yaw). */
export const MOUSE_YAW = 0.022;

export const DEFAULTS = {
  /** Horizontal FOV at 16:9, converted to vertical (Hor+). */
  fov: 90,
  mouse_sensitivity: 2.0,
  stick_sensitivity: 1.0,
  ads_sensitivity_mult: 0.8,
  invert_y: false,
  crouch_toggle: false,
  stick_deadzone_inner: 0.12,
  stick_deadzone_outer: 0.95,
  stick_curve_exponent: 2.0,
  aim_assist: true,
  show_debug: true,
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
