// A trained model as the bot's policy (rebuild.md, "Policy contract v3"):
// an ONNX file plus its manifest.json, run with ONNX Runtime Web (WASM, in a
// worker). The bot's Rust runtime captures, samples and schedules exactly as
// for the scripted bot; this file only turns (vision, state, memory) into
// logits and carries the GRU memory between decisions.
//
// Imported pairs are kept by model_id. Built-ins use separate selection keys.

import type * as Ort from "onnxruntime-web/wasm";
import { Layout } from "./sim";

/** ONNX Runtime is loaded on first use, so the game starts without it. */
let ortModule: typeof Ort | null = null;
async function loadOrt(): Promise<typeof Ort> {
  ortModule ??= await import("onnxruntime-web/wasm");
  return ortModule;
}

export interface Manifest {
  manifest_version: number;
  model_id: string;
  created?: string;
  trainer_commit?: string;
  onnx_file: string;
  opset?: number;
  contracts: { observation_format: number; state_layout: number; action_layout: number; policy_contract: number };
  tensors: { name: string; shape: number[]; dtype: string }[];
  bot_settings: { inertia: boolean; perception_delay: boolean };
  action: { layout: { marker: number[] }; marker_choices: string[] };
  hidden_size: number;
  clock?: { tick_rate: number; capture_every_ticks: number };
  training?: { sim_version?: string; mapgen_version?: string; iteration?: number; decisions?: number; run_id?: string; [k: string]: unknown };
}

const VISION = 10 * 96 * 96;
const STATE = 76;
const LOGITS = 64;
const TENSORS: Record<string, number[]> = {
  vision: [1, 10, 96, 96],
  state: [1, STATE],
  hidden_in: [1, 256],
  logits: [1, LOGITS],
  hidden_out: [1, 256],
};

/** Contract checks (rebuild.md, "Manifest"): the reasons a model is refused, empty when it is fine. */
export function checkManifest(m: Manifest, layout: Layout): string[] {
  const bad: string[] = [];
  if (m?.manifest_version !== 1) return [`manifest_version ${m?.manifest_version}, expected 1`];
  if (!m.model_id?.trim()) bad.push("missing model_id");
  const want = {
    observation_format: layout.observation_format,
    state_layout: layout.state_layout,
    action_layout: layout.action_layout,
    policy_contract: layout.policy_contract,
  };
  for (const [k, v] of Object.entries(want)) {
    const got = m.contracts?.[k as keyof Manifest["contracts"]];
    // v5 adds objectives only on curriculum maps. Normal match inputs are unchanged.
    if (k === "observation_format" && got === 4 && v === 5) continue;
    if (got !== v) bad.push(`${k} ${got}, the game has ${v}`);
  }
  for (const [name, shape] of Object.entries(TENSORS)) {
    const t = m.tensors?.find((x) => x.name === name);
    if (!t) bad.push(`no tensor ${name}`);
    else if (t.dtype !== "float32" || t.shape.join(",") !== shape.join(",")) bad.push(`tensor ${name} is ${t.dtype} [${t.shape}], expected float32 [${shape}]`);
  }
  if (typeof m.bot_settings?.inertia !== "boolean" || typeof m.bot_settings?.perception_delay !== "boolean")
    bad.push("missing bot settings");
  if (m.action?.layout?.marker?.join(",") !== "52,64" || m.action?.marker_choices?.join(",") !==
      "keep,forward_1,back_1,left_1,right_1,forward_4,back_4,left_4,right_4,place,reset,clear")
    bad.push("incompatible marker choices");
  if (m.hidden_size !== 256) bad.push(`hidden_size ${m.hidden_size}, expected 256`);
  if (m.clock && m.clock.capture_every_ticks !== 3) bad.push(`captures every ${m.clock.capture_every_ticks} ticks, the game every 3`);
  return bad;
}

/** Informational differences (`training` never blocks loading). */
export function manifestNotes(m: Manifest, layout: Layout): string[] {
  const t = m.training ?? {};
  const notes: string[] = [];
  if (t.sim_version && t.sim_version !== layout.sim_version) notes.push(`trained on ${t.sim_version}, playing on ${layout.sim_version}`);
  return notes;
}

export function describeModel(m: Manifest) {
  const t = m.training ?? {};
  const it = t.iteration !== undefined ? ` · iteration ${t.iteration}` : "";
  const dec = typeof t.decisions === "number" ? ` · ${(t.decisions / 1e6).toFixed(1)} M decisions` : "";
  return `${m.model_id}${it}${dec}` + (t.sim_version ? ` · trained on ${t.sim_version}` : "");
}

export class ModelPolicy {
  /** Last committed GRU state (zero after a reset). */
  readonly hidden = new Float32Array(256);
  private constructor(
    readonly manifest: Manifest,
    private session: Ort.InferenceSession,
    private ort: typeof Ort,
  ) {}

  static async create(manifest: Manifest, onnx: Uint8Array): Promise<ModelPolicy> {
    const ort = await loadOrt();
    ort.env.wasm.numThreads = 1; // no cross-origin isolation needed
    ort.env.wasm.proxy = true; // run in a worker: the game loop never waits
    const session = await ort.InferenceSession.create(onnx, { executionProviders: ["wasm"] });
    for (const n of ["vision", "state", "hidden_in"]) if (!session.inputNames.includes(n)) throw new Error(`the ONNX model has no input ${n}`);
    for (const n of ["logits", "hidden_out"]) if (!session.outputNames.includes(n)) throw new Error(`the ONNX model has no output ${n}`);
    const p = new ModelPolicy(manifest, session, ort);
    // One trial run: shapes and finite outputs.
    const out = await p.run(new Float32Array(VISION), new Float32Array(STATE), new Float32Array(256));
    if (out.logits.length !== LOGITS || !out.logits.every(Number.isFinite)) throw new Error("the model's trial output is not 64 finite logits");
    return p;
  }

  reset() {
    this.hidden.fill(0);
  }

  /** One decision. Inputs are copied by the caller (WASM memory views die on the next sim call). */
  async run(vision: Float32Array, state: Float32Array, hidden: Float32Array): Promise<{ logits: Float32Array; hidden: Float32Array }> {
    const ort = this.ort;
    const r = await this.session.run({
      vision: new ort.Tensor("float32", vision, TENSORS.vision),
      state: new ort.Tensor("float32", state, TENSORS.state),
      hidden_in: new ort.Tensor("float32", hidden, TENSORS.hidden_in),
    });
    return { logits: r.logits.data as Float32Array, hidden: r.hidden_out.data as Float32Array };
  }

  async release() {
    await this.session.release();
  }
}

// ---- the saved model (IndexedDB) ------------------------------------------

const DB = "fps-models";
const STORE = "models";
const KEY = "current";

function db(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, 2);
    r.onupgradeneeded = (e) => {
      if (!e.oldVersion) return void r.result.createObjectStore(STORE);
      const store = r.transaction!.objectStore(STORE);
      const old = store.get(KEY);
      old.onsuccess = () => {
        if (old.result) {
          store.delete(KEY);
          store.put(old.result, old.result.manifest.model_id);
        }
      };
    };
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

export async function saveModel(manifest: Manifest, onnx: Uint8Array) {
  const d = await db();
  const done = new Promise<void>((resolve, reject) => {
    const tx = d.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put({ manifest, onnx }, manifest.model_id);
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
  d.close();
  await done;
}

export async function loadSavedModel(id: string): Promise<{ manifest: Manifest; onnx: Uint8Array } | null> {
  try {
    const d = await db();
    const v = await new Promise<{ manifest: Manifest; onnx: Uint8Array } | undefined>((resolve, reject) => {
      const store = d.transaction(STORE).objectStore(STORE);
      const r = store.get(id || IDBKeyRange.lowerBound(""));
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    });
    d.close();
    return v ?? null;
  } catch {
    return null;
  }
}

/** Pick the manifest and the ONNX file out of a file selection (or a drop). */
export async function readModelFiles(files: File[]): Promise<{ manifest: Manifest; onnx: Uint8Array }> {
  const mf = files.find((f) => f.name.toLowerCase().endsWith(".json"));
  const of = files.find((f) => f.name.toLowerCase().endsWith(".onnx"));
  if (!mf || !of) throw new Error("select both manifest.json and the .onnx file (they are in the same export folder)");
  let manifest: Manifest;
  try {
    manifest = JSON.parse(await mf.text());
  } catch {
    throw new Error(`${mf.name} is not JSON`);
  }
  if (manifest.onnx_file && manifest.onnx_file !== of.name) throw new Error(`the manifest names ${manifest.onnx_file}, not ${of.name}`);
  return { manifest, onnx: new Uint8Array(await of.arrayBuffer()) };
}

export const builtins = ["A", "B", "C"].map(letter => ({
  key: "builtin:" + letter, label: "Blind bot " + letter, id: "blind-" + letter,
  folder: import.meta.env.BASE_URL + "models/" + letter + "/",
}));

export const originals = [50, 100, 150, 200, 250, 300].map(iteration => ({
  iteration, id: "fragger-20261213-150517-it" + String(iteration).padStart(6, "0"),
}));

export async function savedIds(): Promise<string[]> {
  const d = await db();
  const keys = d.transaction(STORE).objectStore(STORE).getAllKeys();
  d.close();
  return new Promise((resolve, reject) => {
    keys.onsuccess = () => resolve(keys.result.map(String));
    keys.onerror = () => reject(keys.error);
  });
}

export async function selectModel(id: string) {
  const bot = builtins.find(b => b.key === id);
  if (bot) {
    const get = async (name: string) => {
      const response = await fetch(bot.folder + name);
      if (!response.ok) throw new Error(`${bot.label} · ${name} (HTTP ${response.status})`);
      return response;
    };
    const manifest: Manifest = await (await get("manifest.json")).json();
    if (manifest.model_id !== bot.id || manifest.onnx_file !== "bot.onnx")
      throw new Error(`Unexpected manifest for ${bot.label}`);
    const binary = await get(manifest.onnx_file);
    return { manifest, onnx: new Uint8Array(await binary.arrayBuffer()) };
  }
  const saved = await loadSavedModel(id);
  if (saved) return saved;
  const original = originals.find(o => o.id === id);
  if (original && import.meta.env.DEV) {
    const url = "/__fragger/" + original.iteration;
    const [json, binary] = await Promise.all([fetch(url + "/manifest.json"), fetch(url + "/model.onnx")]);
    if (json.ok && binary.ok) {
      const manifest: Manifest = await json.json();
      if (manifest.model_id !== id || manifest.onnx_file !== id + ".onnx") throw new Error("Unexpected Fragger manifest");
      return { manifest, onnx: new Uint8Array(await binary.arrayBuffer()) };
    }
  }
  throw new Error("Missing export. Use Load model… to import manifest.json and ONNX");
}
