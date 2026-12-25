import { defineConfig, Plugin } from "vite";
import { mkdirSync, writeFileSync, createReadStream } from "node:fs";
import { execFileSync } from "node:child_process";
import path from "node:path";

function revision() {
  try {
    return execFileSync("git", ["rev-parse", "--short", "HEAD"], { encoding: "utf8" }).trim() || "dev";
  } catch { return "dev"; }
}

/** Dev only: POST /__recordings saves a recording into ../recordings (gitignored). */
function saveRecordings(): Plugin {
  return {
    name: "save-recordings",
    configureServer(server) {
      server.middlewares.use("/__fragger", (req, res) => {
        const match = /^\/(50|100|150|200|250|300)\/(manifest\.json|model\.onnx)$/.exec(req.url ?? "");
        if (!match || req.method !== "GET") return res.writeHead(404).end();
        const run = "fragger-20261213-150517";
        const id = run + "-it" + match[1].padStart(6, "0");
        const name = match[2] === "manifest.json" ? match[2] : id + ".onnx";
        const stream = createReadStream(path.resolve(import.meta.dirname, "../trainer/runs", run, "export", id, name));
        stream.on("error", () => res.writeHead(404).end());
        stream.pipe(res);
      });
      server.middlewares.use("/__recordings", (req, res) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          return res.end();
        }
        req.setEncoding("utf8");
        let body = "";
        req.on("data", (c) => (body += c));
        req.on("end", () => {
          try {
            const rec = JSON.parse(body);
            if (rec.format !== "fps-recording-v1") throw new Error("Unknown recording format");
            const [day, time] = new Date().toISOString().split("T");
            const slug = String(rec.meta?.opponent?.policy ?? "unknown").toLowerCase().replace(/[^a-z0-9-]+/g, "-").slice(0, 60);
            const profile = rec.meta?.map_profile === "training" ? "training" : "standard";
            const dir = path.resolve(import.meta.dirname, "../recordings", day);
            mkdirSync(dir, { recursive: true });
            const name = `${time.replace(/[:.]/g, "-")}_${slug}_${profile}.json`;
            writeFileSync(path.join(dir, name), body, { flag: "wx" });
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ path: `recordings/${day}/${name}` }));
          } catch (e) {
            res.statusCode = 400;
            res.end(String(e));
          }
        });
      });
    },
  };
}

export default defineConfig({
  base: "./",
  define: { __CLIENT_BUILD__: JSON.stringify(revision()) },
  plugins: [saveRecordings()],
  server: { port: 5173, strictPort: true },
  // ONNX Runtime Web finds its .wasm next to its own module; pre-bundling would move it.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { target: "es2022", sourcemap: true },
});
