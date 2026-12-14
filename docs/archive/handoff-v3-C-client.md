# Handoff v3-C: client: preset opponents, map profile, auto-recording and export

Read `docs/archive/plan-arena-v3.md` first, especially contracts C1, C2 and C3, and `docs/archive/browser.md`. Your branch is `v3/c-client`.

## You own

`client/src/**` and `client/vite.config.ts`. Rust is off limits. The WASM API you call is fixed by C1 and C2. Until A and B merge, the presets behave like classic and the `training` profile like standard. That's expected.

## Facts you need

- The opponent setting lives in `settings.ts` (`opponent`: dummy, scripted, random or model), with a menu at `menus.ts` (`buildOpponentGroup`, around lines 381–420). `main.ts` (around lines 235–263) applies it through `bot_add` and `bot_set_policy`. Settings persist in localStorage `fps.settings.v1`.
- Map mode, seed and side are handled in `maps.ts`, `settings.ts` and the map menu.
- F5 recording (`main.ts` `toggleRecord`, around lines 496–530) starts a fresh world, records commands, then POSTs to the dev endpoint `/__recordings` (`vite.config.ts`, which writes `recordings/`) or downloads the file.
- The episode viewer is `viewer.ts`. It must open training-profile episodes, so pass `profile` through when it rebuilds a generated map.

## Tasks

1. **Opponent menu.**
   - Replace the single "scripted" option with a preset list: Classic, Hesitant, Overcorrector, Tagger, Camper, Parkour. Use the labels from C2. Keep dummy, random and model.
   - Store it as the policy name (`scripted:tagger`).
   - Migrate the old value `scripted` to `scripted:classic`.
   - Optional: an "Advanced knobs" sub-panel (dev panel) that sends `bot_set_knobs` JSON.
2. **Map profile.** Add a Standard/Training selector next to the generated-map seed. Players need to be able to play the compact training maps, because human data should cover the maps the bot trains on. Pass `profile` in the map spec. Show the level id in the HUD or dev panel.
   - Choose a fresh safe integer world seed independent of map seed each match. Persist both, profile, side and mirrored pair_mode. Show score and simulation clock. End normal 1v1 on the complete tick reaching five kills or 300 s (configurable). Compare kills, allow ties, offer rematch/new map. Unlimited practice disables both limits.
   - Offer an original Fragger selector for iterations 50, 100, 150, 200, 250 and 300. Use the Phase 0 local exports via a dev-only allowlist or import manifest/ONNX pairs. Key saved models by model_id, migrate the existing single saved entry, keep custom imports. Show iteration and training version. Preserve contract checks, permit compatible older training versions. Missing files should offer import. Never overwrite the source run.
3. **Auto-record.**
   - Add a setting "Record matches vs bots", default **on** in dev builds.
   - Whenever the opponent is a bot (scripted preset, random or model), record from match start: same format as F5, all stepped actor commands, assists and per-tick hashes, plus the C3 `meta`.
   - Begin only from a fresh world. Finalize on match end, map/opponent/tuning change, quit or F5 takeover. Auto mode must permit these controls and viewer entry. Preserve manual locks. F5 starts a fresh manual world. Resume auto at the next fresh start.
   - For practice, persist chunks with a common session ID from tick zero, assembling one standalone replay on export. No mid-world split or forced 10-minute reset. Flush on hide, resume the same session on return, recover interrupted prefixes through the last complete tick.
   - Exclude auto recordings shorter than 20 s or with no player input.
   - In dev, POST to `/__recordings`. Queue failed saves locally for retry/export. Clear affects only selected local cache, never archived files.
   - Otherwise, keep up to a configurable quota (default 256 MB, warn before full and offer export, never silently evict) in IndexedDB and add **"Export recordings (.zip)"** and **"Clear"** buttons in the menu. Use a tiny zip writer (store-only) and no heavy dependency.
   - The F5 manual recording keeps working and sets `meta.auto = false`.
4. **Metadata.**
   - Capture effective bot config for parity (including jitter if present). Keep external model identity in meta and omit it from bots to rerun. Track device changes as mixed. Update parity.mjs.
   - Fill in C3: `client_build` (inject the git sha with Vite `define` and fall back to `dev`), opponent policy, knobs and `model_id`, `map_profile`, outcome counters (kills and deaths from sim events), and `input_device`.
   - The dev server writes files as `recordings/<yyyy-mm-dd>/<time>_<safe-preset-slug>_<profile>.json`.
5. **Viewer.** Accept `profile` in the episode and recording map spec. Show `meta` in the viewer's info panel.
6. Update `docs/archive/browser.md`, and write `docs/archive/decisions-v3-C.md`.

## Acceptance

Build the client. In one short session switch Fragger iterations, check normal/practice controls and replay a fresh auto-save without hash divergence. No screenshot matrix required.
