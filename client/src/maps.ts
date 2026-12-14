// Map selection: the playground (arena_v1) or a procedurally generated map
// from a 64-bit seed, with the player on side A, B or a random side.

import { ARENA_MAP, LevelInfo, MapSpec } from "./sim";

export type MapMode = "playground" | "procedural";
export type SideChoice = "A" | "B" | "Random";

/** What the Settings map group asks for (Random side not yet resolved). */
export interface MapChoice {
  mode: MapMode;
  /** Decimal or 0x-hex seed text; empty means "pick one". */
  seed: string;
  side: SideChoice;
  profile: string;
}

const U64_MAX = (1n << 64n) - 1n;

/** Parse a decimal or 0x-hex u64; null when malformed or out of range. */
export function parseSeed(text: string): bigint | null {
  const t = text.trim();
  if (!/^(0[xX][0-9a-fA-F]+|[0-9]+)$/.test(t)) return null;
  const v = BigInt(t);
  return v <= U64_MAX ? v : null;
}

export function randomSeed(): bigint {
  const a = new BigUint64Array(1);
  crypto.getRandomValues(a);
  return a[0];
}

/** The concrete spec for a choice: picks a seed if none and resolves a Random side. */
export function resolveMap(c: MapChoice): MapSpec {
  if (c.mode === "playground") return ARENA_MAP;
  const seed = parseSeed(c.seed) ?? randomSeed();
  const side = c.side === "Random" ? (crypto.getRandomValues(new Uint8Array(1))[0] & 1 ? "B" : "A") : c.side;
  return { kind: "generated", map_seed: seed.toString(), side, profile: c.profile === "training" ? "training" : "standard", pair_mode: "mirrored" };
}

/** One line for toasts and the pause menu. */
export function describeMap(info: LevelInfo): string {
  const m = info.map;
  if (m.kind === "arena") return `Playground (${info.level_id})`;
  const sym = info.symmetry === "mirror_z" ? "mirror" : "rotated";
  const size = info.width && info.depth ? ` · ${info.width}×${info.depth} m ${sym}` : "";
  return `Map ${info.level_id} · seed ${m.map_seed} · side ${m.side}${size}${info.fallback ? " (fallback layout)" : ""}`;
}
