import { defineConfig, Plugin } from "vite";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

/** Dev only: POST /__recordings saves a recording into ../recordings (gitignored). */
function saveRecordings(): Plugin {
  return {
    name: "save-recordings",
    configureServer(server) {
      server.middlewares.use("/__recordings", (req, res) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          return res.end();
        }
        let body = "";
        req.on("data", (c) => (body += c));
        req.on("end", () => {
          try {
            JSON.parse(body);
            const dir = path.resolve(__dirname, "../recordings");
            mkdirSync(dir, { recursive: true });
            const name = `recording_${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
            writeFileSync(path.join(dir, name), body);
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ path: `recordings/${name}` }));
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
  plugins: [saveRecordings()],
  server: { port: 5173, strictPort: true },
  // ONNX Runtime Web finds its .wasm next to its own module; pre-bundling would move it.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { target: "es2022", sourcemap: true },
});
