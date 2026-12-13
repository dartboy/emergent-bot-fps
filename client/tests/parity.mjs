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
initSync({ module: readFileSync(path.join(here, "../src/wasm/pkg/sim_bg.wasm")) });

let files = process.argv.slice(2);
if (files.length === 0) {
  const dir = path.join(root, "fixtures/parity");
  files = readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => path.join(dir, f));
}

let failed = 0;
for (const file of files) {
  const rec = JSON.parse(readFileSync(file, "utf8"));
  const sim = Sim.with_tuning(BigInt(rec.seed), JSON.stringify(rec.tuning));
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
