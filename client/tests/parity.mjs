// Native/WASM parity: rerun native recordings through the WASM build in Node
// and require the same state hash after every tick.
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

let failed = 0;
for (const file of files) {
  const rec = JSON.parse(readFileSync(file, "utf8"));
  // Recordings without a map are on the arena.
  const sim = Sim.with_map(BigInt(rec.seed), JSON.stringify(rec.tuning), JSON.stringify(rec.map ?? { kind: "arena" }));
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
  const n = sim.actor_count();
  const cmd = new Float32Array(n * 10);
  const assist = new Float32Array(n * 2);
  let bad = -1;
  const t0 = performance.now();
  for (let i = 0; i < rec.commands.length; i++) {
    cmd.set(rec.commands[i], 0);
    assist.set(rec.assist[i], 0);
    sim.step(cmd, assist);
    if (sim.state_hash() !== rec.hashes[i]) {
      bad = i;
      break;
    }
  }
  const ms = performance.now() - t0;
  const name = path.relative(root, file);
  if (bad >= 0) {
    failed++;
    console.log(`FAIL ${name}: diverged at tick ${bad + 1} (native ${rec.hashes[bad]}, wasm ${sim.state_hash()})`);
  } else {
    console.log(`ok   ${name}: ${rec.commands.length} ticks identical (${((ms * 1000) / rec.commands.length).toFixed(1)} µs/tick incl. hashing)`);
  }
  sim.free();
}
process.exit(failed ? 1 : 0);
