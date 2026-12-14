// Host for the simulation WASM: loading, the layout descriptor and typed views.
// Views are recreated on every access, so memory growth never leaves a stale
// view behind. Copy anything that must outlive the next `step`.

import init, { Sim } from "./wasm/pkg/sim.js";

export interface Layout {
  version: number;
  scalar: "f32";
  tick_rate: number;
  input_floats: number;
  input_order: string[];
  pawn: { stride: number; fields: string[]; flags: string[]; move_states: string[] };
  event: { stride: number; header: string[]; types: { name: string; payload: string[] }[] };
  box: { stride: number; fields: string[]; kinds: string[] };
  pickup: { stride: number; fields: string[]; kinds: string[] };
  observation_format: number;
  sim_version: string;
  mapgen_version: string;
  policy_contract: number;
  state_layout: number;
  action_layout: number;
  level_id: string;
  rng: string;
}

/** Which map a world is built on, as `Sim.with_map` takes it (seed as a decimal string). */
export type MapSpec = { kind: "arena" } | { kind: "generated"; map_seed: string; side: "A" | "B"; profile?: "standard" | "training"; pair_mode?: "mirrored" | "any" };

export const ARENA_MAP: MapSpec = { kind: "arena" };

/** `Sim.level_info()`: the world's level and generator diagnostics. */
export interface LevelInfo {
  level_id: string;
  map: MapSpec;
  symmetry: "rotate180" | "mirror_z" | null;
  generator_attempts: number | null;
  fallback: boolean;
  width: number | null;
  depth: number | null;
}

export interface TuningMeta {
  name: string;
  default: number;
  min: number;
  max: number;
  step: number;
  category: string;
}

export const LAYOUT_VERSION = 2;

/** Field offsets inside a pawn record. */
export const P = {
  prev_x: 0, prev_y: 1, prev_z: 2, x: 3, y: 4, z: 5, prev_yaw: 6, yaw: 7, prev_pitch: 8, pitch: 9,
  recoil_x: 10, recoil_y: 11, vx: 12, vy: 13, vz: 14, height: 15, crouch: 16, flags: 17, move_state: 18,
  health: 19, max_health: 20, mag: 21, reserve: 22, ads_amount: 23, bloom: 24, spread: 25,
  reload_progress: 26, kind: 27, hspeed: 28, respawn_in: 29, damage_taken: 30,
} as const;

export const FLAG = {
  on_floor: 1 << 0, on_wall: 1 << 1, on_ceiling: 1 << 2, sprinting: 1 << 3, sliding: 1 << 4,
  dead: 1 << 5, ads: 1 << 6, firing: 1 << 7, reloading: 1 << 8, crouch_sprinting: 1 << 9,
} as const;

/** Field offsets inside a pickup record. */
export const PK = { id: 0, kind: 1, x: 2, y: 3, z: 4, hx: 5, hy: 6, hz: 7, active: 8, respawn_in: 9 } as const;

/** `TraversalStarted` kind (event field 2) and the matching move states. */
export const TRAVERSAL = { vault: 0, mantle: 1, climb: 2 } as const;
export const TRAVERSAL_MOVE_STATES = [8, 9, 10] as const;

export const EV = {
  jumped: 1, landed: 2, slide_started: 3, damaged: 4, died: 5, respawned: 6,
  fired: 7, hit: 8, dry_fire: 9, reload_started: 10, reload_finished: 11,
  picked_up: 12, pickup_respawned: 13, traversal_started: 14, sound: 15,
} as const;

export class SimHost {
  readonly layout: Layout;
  readonly tuningMeta: TuningMeta[];
  readonly stride: number;

  private constructor(public sim: Sim, private memory: WebAssembly.Memory) {
    this.layout = JSON.parse(Sim.layout());
    if (this.layout.version !== LAYOUT_VERSION) throw new Error(`layout v${this.layout.version}, client expects v${LAYOUT_VERSION}`);
    const expect = Object.keys(P);
    expect.forEach((k, i) => {
      if (this.layout.pawn.fields[i] !== k) throw new Error(`pawn field ${i}: ${this.layout.pawn.fields[i]} != ${k}`);
    });
    this.tuningMeta = JSON.parse(Sim.tuning_meta());
    this.stride = this.layout.pawn.stride;
  }

  static async create(seed: bigint): Promise<SimHost> {
    const wasm = await init();
    return new SimHost(new Sim(seed), wasm.memory);
  }

  /** Actors in the current world (6 on the arena, 2 on a generated map). */
  get actors() {
    return this.sim.actor_count();
  }

  /**
   * Replace the world with a fresh one on `map` (new round or session).
   * Starting tuning is `tuningJson` (not logged as changes).
   */
  reset(seed: bigint, tuningJson = "{}", map: MapSpec = ARENA_MAP, opponent: string | null = null) {
    // `opponent` overrides the generated map's opponent slot ("external" lets a bot drive it).
    const next = opponent
      ? Sim.with_opponent(seed, tuningJson, JSON.stringify(map), opponent)
      : Sim.with_map(seed, tuningJson, JSON.stringify(map));
    this.sim.free();
    this.sim = next;
  }

  levelInfo(): LevelInfo {
    return JSON.parse(this.sim.level_info());
  }

  private view(ptr: number, len: number) {
    return new Float32Array(this.memory.buffer, ptr, len);
  }
  pawns() {
    return this.view(this.sim.pawns_ptr(), this.sim.pawns_len());
  }
  events() {
    return this.view(this.sim.events_ptr(), this.sim.events_len());
  }
  applied() {
    return this.view(this.sim.applied_ptr(), this.sim.applied_len());
  }
  boxes() {
    return this.view(this.sim.boxes_ptr(), this.sim.boxes_len());
  }
  pickups() {
    return this.view(this.sim.pickups_ptr(), this.sim.pickups_len());
  }
  /** Raw commands of the last step, ten floats per actor (bots' slots included). */
  commands() {
    return this.view(this.sim.commands_ptr(), this.sim.commands_len());
  }
  /** A bot's decoded vision tensor [10,96,96] of its latest capture (copy it: valid until the next sim call). */
  botVision(actor: number) {
    return this.view(this.sim.bot_vision_ptr(actor), 10 * 96 * 96);
  }
  /** A bot's state vector [52] of its latest capture. */
  botState(actor: number) {
    return this.view(this.sim.bot_state_ptr(actor), 52);
  }
  /** A bot's latest observation planes A, B, C (RGBA8, 96x96 each); valid until the next sim call. */
  botPlanes(actor: number) {
    return new Uint8Array(this.memory.buffer, this.sim.bot_planes_ptr(actor), this.sim.vision_len());
  }
  /** Bot vision planes A, B, C (RGBA8, 96x96 each); valid until the next sim call. */
  vision() {
    return new Uint8Array(this.memory.buffer, this.sim.vision_ptr(), this.sim.vision_len());
  }
}
