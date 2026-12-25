// Run after npm run wasm. --fragger also checks the optional local export copies.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { crc32 } from "node:zlib";
import { PassThrough } from "node:stream";
import { createServer } from "vite";
import { Sim, initSync } from "../src/wasm/pkg/sim.js";
import { result } from "../src/match.ts";
import { assemble, Capture, eligible, zip } from "../src/recordings.ts";

const { memory } = initSync({ module: readFileSync(new URL("../src/wasm/pkg/sim_bg.wasm", import.meta.url)) });
const layout = JSON.parse(Sim.layout());
const rules = { practice: false, kill_limit: 5, match_seconds: 300 };
assert.equal(result([4, 4], 17999, rules), "");
assert.match(result([4, 4], 18000, rules), /Tie/);
assert.match(result([5, 5], 120, rules), /Tie/);
assert.match(result([5, 4], 120, rules), /win/);
assert.match(result([0, 1], 60, { ...rules, match_seconds: 1 }), /lose/);
assert.equal(result([12, 8], 60000, { ...rules, practice: true }), "");

const map = { kind: "generated", map_seed: "9", side: "B", profile: "training", pair_mode: "mirrored" };
const seed = Number.MAX_SAFE_INTEGER;
const build = () => Sim.with_opponent(BigInt(seed), "{}", JSON.stringify(map), "external");
const sim = build();
sim.bot_add(1, "scripted:tagger", 0.25, 3);
const { actor, policy, temperature, reaction_ticks, inertia, perception_delay, knobs } = JSON.parse(sim.bot_info(1));
assert.equal(policy, "scripted:tagger");
const capture = new Capture({
  format: "fps-recording-v1", sim_version: layout.sim_version, level_id: JSON.parse(sim.level_info()).level_id,
  map, seed, actors: 2, tuning: JSON.parse(sim.tuning_json()), opponent: "external",
  bots: [{ actor, policy, temperature, reaction_ticks, inertia, perception_delay, knobs }],
  meta: { session_id: "test", source: "human", auto: true, client_build: "dev", map_profile: "training",
    opponent: { policy, knobs, model_id: null }, input_device: "mouse", outcome: { kills: 0, deaths: 0 } },
});
const cmd = new Float32Array(20), assist = new Float32Array(4);
const chunks = [];
let final;
for (let i = 1; i <= 1201; i++) {
  cmd[0] = i % 2 ? 0.5 : -0.5;
  assist[0] = i > 600 ? 0.001 : 0;
  sim.step(cmd, assist);
  const hash = sim.state_hash();
  capture.step(new Float32Array(memory.buffer, sim.commands_ptr(), sim.commands_len()), assist.slice(0, 2), hash, i > 600);
  if (i === 101 || i % 300 === 0 || i === 1201) {
    const last = i === 1201;
    const { e, chunk } = capture.checkpoint(last ? "change" : "hidden", last);
    chunks.push(chunk);
    assert.equal(eligible(e), i >= 1200);
    assert.equal(eligible({ ...e, input: false }), false);
    if (i === 1200) assert.equal(JSON.parse(await assemble(e.header, chunks).text()).hashes.length, i);
    final = e.header;
  }
}
sim.free();
assert.equal(final.meta.input_device, "mixed");
assert.equal(final.meta.outcome.duration_s, 1201 / 60);
const file = assemble(final, chunks);
const archive = await zip((async function* () { yield ["test.json", file]; })());
const buf = Buffer.from(await archive.arrayBuffer());
assert.equal(buf.readUInt32LE(14), crc32(Buffer.from(await file.arrayBuffer())));
assert.equal(buf.readUInt32LE(buf.length - 22), 0x06054b50);
assert.equal(buf.readUInt32LE(buf.readUInt32LE(buf.length - 6)), 0x02014b50);
const rec = JSON.parse(buf.subarray(39, 39 + file.size));
for (const rerun of [false, true]) {
  const replay = build();
  if (rerun) {
    const b = rec.bots[0];
    replay.bot_add(b.actor, b.policy, b.temperature, b.reaction_ticks);
    replay.bot_set_knobs(b.actor, JSON.stringify(b.knobs));
  }
  for (let i = 0; i < rec.commands.length; i++) {
    cmd.set(rec.commands[i]);
    if (rerun) cmd.fill(0, 10);
    assist.set(rec.assist[i]);
    replay.step(cmd, assist);
    assert.equal(replay.state_hash(), rec.hashes[i], "tick " + (i + 1));
  }
  replay.free();
}
console.log("OK match rules, filters, mixed input, ZIP, 1201 hashes with and without bot rerun");

{
  const server = await createServer({ server: { middlewareMode: true, hmr: false, watch: null } });
  try {
    const { checkManifest, ModelPolicy, builtins, selectModel, readModelFiles } = await server.ssrLoadModule("/src/model.ts");
    const fetch = globalThis.fetch;
    for (const bot of builtins) {
      const requests = [];
      const folder = "/models/" + bot.label.at(-1) + "/";
      try {
        globalThis.fetch = url => {
          requests.push(url);
          return new Response(readFileSync(new URL("../public" + url, import.meta.url)));
        };
        const { manifest, onnx } = await selectModel(bot.key);
        assert.deepEqual(requests, [folder + "manifest.json", folder + "bot.onnx"]);
        assert.deepEqual(checkManifest(manifest, layout), []);
        assert.deepEqual(manifest.training, {});
        const imported = await readModelFiles([
          new File([JSON.stringify(manifest)], "manifest.json"), new File([onnx], "bot.onnx"),
        ]);
        assert.deepEqual(imported, { manifest, onnx });
        globalThis.fetch = fetch;
        const policy = await ModelPolicy.create(manifest, onnx);
        await policy.release();
        console.log("OK picker, import and inference", bot.label);
      } finally { globalThis.fetch = fetch; }
    }
    const folder = process.env.FPS_TEST_MODEL;
    if (folder) {
      const m = JSON.parse(readFileSync(folder + "/manifest.json", "utf8"));
      assert.deepEqual(checkManifest(m, layout), []);
      const legacy = { ...m, contracts: { ...m.contracts, policy_contract: 2 } };
      assert.ok(checkManifest(legacy, layout).some(x => x.startsWith("policy_contract")));
      assert.ok(checkManifest({ ...m, bot_settings: {} }, layout).length);
      assert.ok(checkManifest({ ...m, action: {} }, layout).length);
      const net = await ModelPolicy.create(m, new Uint8Array(readFileSync(folder + "/" + m.onnx_file)));
      await net.release();
      console.log("OK model", m.model_id);
    }
    let stored = '{"opponent":"scripted"}';
    Object.defineProperty(globalThis, "localStorage", { value: {
      getItem: () => stored, setItem: (_, value) => { stored = value; },
    }, configurable: true });
    const { settings } = await server.ssrLoadModule("/src/settings.ts");
    assert.equal(settings.opponent, "scripted:classic");
    assert.equal(JSON.parse(stored).opponent, settings.opponent);
    assert.equal(settings.auto_record, true);
    const { parseEpisode, EpisodeViewer } = await server.ssrLoadModule("/src/viewer.ts");
    assert.deepEqual(parseEpisode(JSON.stringify(rec), layout).map, map);
    assert.throws(() => parseEpisode(JSON.stringify({ ...rec, sim_version: "old" }), layout), /would not replay/);
    console.log("OK settings migration, dev default and viewer version/profile handling");
    await checkScenarios(server, parseEpisode, EpisodeViewer);
    if (process.argv.includes("--fragger")) await checkModels(server);
  } finally { await server.close(); }
}

// Run the actual viewer and SimHost with lightweight DOM controls. Unlike
// parity, this uses recorded commands and exercises backwards seeking.
async function checkScenarios(server, parse, Viewer) {
  const wasm = await server.ssrLoadModule("/src/wasm/pkg/sim.js");
  const { SimHost } = await server.ssrLoadModule("/src/sim.ts");
  const instance = wasm.initSync({ module: readFileSync(new URL("../src/wasm/pkg/sim_bg.wasm", import.meta.url)) });
  const host = new SimHost(new wasm.Sim(1n), instance.memory);
  const element = () => Object.assign(new EventTarget(), { style: {}, append() {}, remove() {}, classList: { toggle() {} } });
  globalThis.window = element();
  globalThis.document = { body: element(), createElement: element, getElementById: element };
  try {
    for (const kind of ["move_goal", "navigate_goal", "explore", "dummy", "bot", "match"]) {
      const file = new URL(`../../fixtures/parity/scenario_${kind}_v1.json`, import.meta.url);
      const r = parse(readFileSync(file, "utf8"), layout);
      assert.equal(r.scenario_setup.kind, kind);
      const viewer = new Viewer(host, r, kind, { rebuilt() {}, ticked() {}, seeked() {} });
      viewer.start();
      const start = host.sim.beacon_center();
      assert.equal(start.length, kind.endsWith("_goal") ? 3 : 0);
      assert.equal(host.actors, ["move_goal", "navigate_goal", "explore"].includes(kind) ? 1 : 2);
      viewer.setActor(1);
      assert.equal(viewer.actor, host.actors - 1);
      while (viewer.playing) viewer.advance(1);
      assert.equal(viewer.diverged, null, kind);
      if (kind === "move_goal") assert.equal(host.sim.beacon_center().length, 0);
      viewer.seek(0);
      viewer.advance(0);
      assert.deepEqual(host.sim.beacon_center(), start);
      viewer.destroy();
    }
    console.log("OK viewer playback, actor selection, beacon and rewind for all six scenarios");
  } finally {
    host.sim.free();
    delete globalThis.window;
    delete globalThis.document;
  }
}

async function checkModels(server) {
  const models = await server.ssrLoadModule("/src/model.ts");
  let route;
  server.config.plugins.find(p => p.name === "save-recordings").configureServer({
    middlewares: { use(name, handler) { if (name === "/__fragger") route = handler; } },
  });
  async function read(url) {
    const output = new PassThrough();
    output.writeHead = status => { output.status = status; return output; };
    route({ method: "GET", url }, output);
    const parts = [];
    for await (const part of output) parts.push(part);
    assert.equal(output.status, undefined, url);
    return Buffer.concat(parts);
  }
  await assert.rejects(read("/51/model.onnx"));
  for (const { iteration, id } of models.originals) {
    const m = JSON.parse(await read("/" + iteration + "/manifest.json"));
    assert.equal(m.model_id, id);
    if (m.contracts.policy_contract !== layout.policy_contract) {
      assert.ok(models.checkManifest(m, layout).some(reason => reason.startsWith("policy_contract")));
      continue;
    }
    assert.deepEqual(models.checkManifest(m, layout), []);
    assert.deepEqual(models.checkManifest({ ...m, training: { sim_version: "older" } }, layout), []);
    assert.ok(models.checkManifest({ ...m, hidden_size: 42 }, layout).length);
    const network = await models.ModelPolicy.create(m, new Uint8Array(await read("/" + iteration + "/model.onnx")));
    await network.release();
    console.log("OK", models.describeModel(m));
  }
}
