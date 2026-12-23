// Native/WASM parity: rerun native recordings through the WASM build in Node
// and require the same state hash after every tick. Recordings with a
// `vision` block also require identical sensor bytes (FNV-1a 32 of every
// plane) from actor 0 after every third tick.
// Usage: node tests/parity.mjs [recording.json ...]
// (defaults to fixtures/parity/*.json; `npm run parity` rebuilds the WASM first)
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { initSync, Sim } from "../src/wasm/pkg/sim.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../..");
const { memory: wasmMemory } = initSync({ module: readFileSync(path.join(here, "../src/wasm/pkg/sim_bg.wasm")) });

let files = process.argv.slice(2);
if (files.length === 0) {
  const dir = path.join(root, "fixtures/parity");
  files = readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => path.join(dir, f));
}

/** FNV-1a 32, as `recording::fnv1a32` in the replay tool. */
function fnv1a32(bytes) {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 0x01000193);
  return (h >>> 0).toString(16).padStart(8, "0");
}

const simVersion = JSON.parse(Sim.layout()).sim_version;
/** Recordings from another sim version would not replay the same match: refuse them by name. */
function versionError(rec) {
  return rec.sim_version === simVersion ? null : `recorded with ${rec.sim_version}, wasm runs ${simVersion}`;
}

let failed = 0;
// An older recording must be refused, naming both versions.
{
  const err = versionError({ sim_version: "sim-0.5.0" });
  if (!err || !err.includes("sim-0.5.0") || !err.includes(simVersion)) {
    failed++;
    console.log(`FAIL version check: an old-version recording was not refused (${err})`);
  } else {
    console.log(`ok   version check: old recordings refused (${err})`);
  }
}
for (const file of files) {
  const rec = JSON.parse(readFileSync(file, "utf8"));
  const versionBad = versionError(rec);
  if (versionBad) {
    failed++;
    console.log(`FAIL ${path.relative(root, file)}: ${versionBad}`);
    continue;
  }
  // Recordings without a map are on the arena.
  const map = JSON.stringify(rec.map ?? { kind: "arena" });
  // Bot recordings drive the opponent slot externally and record every actor.
  const sim = rec.opponent
    ? Sim.with_opponent(BigInt(rec.seed), JSON.stringify(rec.tuning), map, rec.opponent)
    : Sim.with_map(BigInt(rec.seed), JSON.stringify(rec.tuning), map);
  if (rec.scenario_setup) sim.configure_scenario(JSON.stringify(rec.scenario_setup));
  const level = JSON.parse(sim.level_info()).level_id;
  if (rec.level_id && rec.level_id !== level) {
    failed++;
    console.log(`FAIL ${path.relative(root, file)}: recorded on ${rec.level_id}, wasm builds ${level}`);
    sim.free();
    continue;
  }
  // Generated maps: the WASM generator must build the native boxes exactly.
  if (rec.level_boxes?.length) {
    const ptr = sim.boxes_ptr(), len = sim.boxes_len();
    const mem = new Float32Array(wasmMemory.buffer, ptr, len);
    const at = rec.level_boxes.findIndex((v, i) => Math.fround(v) !== mem[i]);
    if (len !== rec.level_boxes.length || at >= 0) {
      failed++;
      console.log(`FAIL ${path.relative(root, file)}: generated boxes differ (len ${len} vs ${rec.level_boxes.length}, first at ${at})`);
      sim.free();
      continue;
    }
  }
  const layout = JSON.parse(Sim.layout());
  const vis = rec.vision && rec.vision.observation_format === layout.observation_format ? rec.vision : null;
  if (rec.vision && !vis) {
    console.log(`note ${path.relative(root, file)}: vision digests are format ${rec.vision.observation_format}, wasm writes ${layout.observation_format}; skipped`);
  }
  let visAt = 0, visBad = -1;
  // Recordings made with bots: re-run them in WASM; their stepped commands
  // must equal the recorded ones (native-vs-WASM parity of the bot code).
  const bots = Array.isArray(rec.bots) ? rec.bots.filter((b) => typeof b === "object") : [];
  // Temporary arena-env probes supply the exact external decisions as well.
  if (rec.test_decisions) bots.push(rec.agents[0]);
  for (const b of bots) {
    sim.bot_add(b.actor, b.policy, b.temperature ?? 0, b.reaction_ticks ?? 0);
    sim.bot_feel(b.actor, b.inertia ?? false, b.perception_delay ?? false);
    if (b.delay_captures) sim.bot_delay(b.actor, ...b.delay_captures);
    if (b.knobs) sim.bot_set_knobs(b.actor, JSON.stringify(b.knobs));
  }
  let botBad = null;
  const n = sim.actor_count();
  const cmd = new Float32Array(n * 10);
  const assist = new Float32Array(n * 2);
  let bad = -1;
  const t0 = performance.now();
  for (let i = 0; i < rec.commands.length; i++) {
    cmd.set(rec.commands[i], 0); // actor 0, or every actor in bot recordings
    assist.set(rec.assist[i], 0);
    sim.step(cmd, assist);
    if (rec.test_decisions && i % 3 === 0) {
      const { state, logits } = rec.test_decisions[i / 3];
      const ptr = sim.bot_state_ptr(0);
      const got = new Float32Array(wasmMemory.buffer, ptr, 76);
      if (state.some((x, j) => got[j] !== Math.fround(x))) throw new Error("state mismatch at " + i);
      if (!sim.bot_submit(0, i, new Float32Array(logits))) throw new Error("submit failed at " + i);
    }
    if (bots.length) {
      const got = new Float32Array(wasmMemory.buffer, sim.commands_ptr(), sim.commands_len());
      for (const b of bots) {
        for (let k = 0; k < 10; k++) {
          const at = b.actor * 10 + k;
          if (got[at] !== Math.fround(rec.commands[i][at])) botBad ??= `bot ${b.actor} differs at tick ${i + 1}, float ${k}: recorded ${rec.commands[i][at]}, wasm ${got[at]}`;
        }
      }
      if (botBad) break;
    }
    if (sim.state_hash() !== rec.hashes[i]) {
      bad = i;
      break;
    }
    if (vis && sim.tick() % vis.every === 0) {
      sim.vision_observe(vis.actor);
      const bytes = new Uint8Array(wasmMemory.buffer, sim.vision_ptr(), sim.vision_len());
      if (fnv1a32(bytes) !== vis.digests[visAt]) {
        visBad = visAt;
        break;
      }
      visAt++;
    }
  }
  const ms = performance.now() - t0;
  const name = path.relative(root, file);
  if (botBad) {
    failed++;
    console.log(`FAIL ${path.relative(root, file)}: ${botBad}`);
  } else if (visBad >= 0) {
    failed++;
    console.log(`FAIL ${path.relative(root, file)}: vision differs at observation ${visBad} (tick ${sim.tick()})`);
  } else if (bad >= 0) {
    failed++;
    console.log(`FAIL ${name}: diverged at tick ${bad + 1} (native ${rec.hashes[bad]}, wasm ${sim.state_hash()})`);
  } else {
    const v = (vis ? `, ${visAt} observations identical` : "") + (bots.length ? `, ${bots.length} bots re-run identically` : "");
    console.log(`ok   ${name}: ${rec.commands.length} ticks identical${v} (${((ms * 1000) / rec.commands.length).toFixed(1)} µs/tick incl. hashing${vis ? " and vision" : ""})`);
  }
  sim.free();
}
process.exit(failed ? 1 : 0);
