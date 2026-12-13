// Rebuild the simulation WASM and its JS bindings into src/wasm/pkg.
// Usage: node scripts/build-wasm.mjs [--release]
// Dev builds are also optimized: the sim must run 60 Hz in debug sessions too.
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const out = path.join(root, "client/src/wasm/pkg");
const run = (cmd, args) => execFileSync(cmd, args, { cwd: root, stdio: "inherit" });

run("cargo", ["build", "--release", "-p", "browser", "--target", "wasm32-unknown-unknown"]);
run("wasm-bindgen", [
  "--target", "web",
  "--out-dir", out,
  "--out-name", "sim",
  path.join(root, "target/wasm32-unknown-unknown/release/browser.wasm"),
]);
console.log(`[wasm] bindings written to ${path.relative(root, out)}`);
