// Browser host: owns time, runs whole 60 Hz ticks, interpolates rendering and
// previews look between ticks. The simulation itself lives in WASM.

import "./style.css";
import { BotVisionView } from "./botvision";
import { CameraRig } from "./camera";
import { ShotFx } from "./fx";
import { Hud } from "./hud";
import { Input, LookTuning } from "./input";
import { DEG, Vec3, add, applyBasis, clamp, compose, lerp, lerpAngle, mat4, multiply, perspective, viewFromBasis, yawPitchBasis } from "./math";
import { LiveAdjust, buildTargets } from "./liveadjust";
import { MapChoice, describeMap, randomSeed, resolveMap } from "./maps";
import { Menus } from "./menus";
import { Renderer } from "./renderer";
import { onSettingsChanged, setSetting, settings } from "./settings";
import { ARENA_MAP, EV, FLAG, MapSpec, P, PK, SimHost, TRAVERSAL_MOVE_STATES } from "./sim";
import { EpisodeViewer, parseEpisode } from "./viewer";
import { Manifest, ModelPolicy, checkManifest, describeModel, loadSavedModel, selectModel, manifestNotes, readModelFiles, saveModel } from "./model";
import { Viewmodel } from "./viewmodel";
import { Capture, End, openCache } from "./recordings";
import { result } from "./match";

declare const __CLIENT_BUILD__: string;
const DT = 1 / 60;
/** At most this many ticks per frame; the rest of the backlog is dropped. */
const MAX_CATCHUP = 5;
const PITCH_LIMIT = 89 * DEG;
const PLAYER = 0;
/** The opponent slot on procedural maps, where the bot plays. */
const OPPONENT = 1;
const MOVE_STATES = [
  "idle", "walk", "sprint", "crouch", "air", "slide", "dead", "crouch_sprint", "vault", "mantle", "climb",
];

async function main() {
  const canvas = document.getElementById("view") as HTMLCanvasElement;
  let renderer: Renderer;
  try {
    renderer = new Renderer(canvas);
  } catch (e) {
    fatal(String(e));
    return;
  }
  let seed = randomSeed() >> 11n;
  const host = await SimHost.create(seed);
  const stride = host.stride;
  let tun: Record<string, number> = JSON.parse(host.sim.tuning_json());
  const refreshTuning = () => (tun = JSON.parse(host.sim.tuning_json()));

  const input = new Input(canvas);
  const cam = new CameraRig();
  const vm = new Viewmodel();
  const fx = new ShotFx();
  const hud = new Hud();
  const vision = new BotVisionView(96);
  vision.visible = settings.show_bot_vision;
  let visionMs = 0;

  // ---- state shared by the loop
  let acc = 0;
  let last = performance.now();
  let overruns = 0;
  let droppedTicks = 0;
  let fpsAvg = 60;
  let showDebug = settings.show_debug;
  let recording: Capture | null = null;
  const manual = () => recording?.header.meta.auto === false;
  const score = [0, 0];
  let deaths = 0;
  let ended = "";
  let selection = 0;
  const scoreboard = document.createElement("div");
  scoreboard.id = "scoreboard";
  document.getElementById("hud")!.append(scoreboard);
  void openCache().catch(console.warn);
  let lockWorked = false;
  /** Whether the current pointer capture asked for raw (unaccelerated) counts. */
  let rawMouseActive = false;
  const cmd = new Float32Array(10);
  const assistOut = new Float32Array(2);
  let commands = new Float32Array(host.actors * 10);
  let assists = new Float32Array(host.actors * 2);
  let lastAssist = { target: false, strength: 0, slowdown: 1 };
  /** Copy of the latest packed pawn records (views die on memory growth). */
  let pawns = new Float32Array(host.pawns());
  let pickups = new Float32Array(host.pickups());
  const refreshPawns = () => {
    pawns = new Float32Array(host.pawns());
    pickups = new Float32Array(host.pickups());
  };
  let boxes = new Float32Array(host.boxes());
  /** The map the current world was built on (Random side already resolved). */
  let mapSpec: MapSpec = ARENA_MAP;
  /** A bot drives the opponent slot in the current world. */
  let botActive = false;
  const reactionTicks = () => Math.round(settings.bot_reaction_ms / (DT * 1000));
  let levelInfo = host.levelInfo();
  /** The episode viewer, while one is open (the sim then plays a file, not the player). */
  let viewer: EpisodeViewer | null = null;
  /** The map to return to when the viewer closes. */
  let mapBeforeViewer: MapSpec = ARENA_MAP;
  let tuningBeforeViewer = "";
  /** The actor the camera, HUD and viewmodel belong to. */
  const pov = () => (viewer ? viewer.actor : PLAYER);
  /** The loaded ONNX model (Settings → Opponent → Load model…), if any. */
  let model: ModelPolicy | null = null;
  let modelBusy = false;
  /** Bumped whenever the world is replaced, so a late model answer is thrown away. */
  let worldGen = 0;
  const modelStats = { runs: 0, ms: 0, dropped: 0 };
  /** The bot policy source for the opponent setting ("model" needs a loaded model). */
  const botPolicy = () => (settings.opponent === "model" ? (model ? "external" : "scripted:classic") : settings.opponent);
  /** Rendering from an actor's own eyes (always, outside the viewer). */
  const eyesView = () => !viewer || viewer.camera === "eyes";

  const lookTuning = (): LookTuning => ({
    max_turn_rate: tun.max_turn_rate,
    stick_look_rate: tun.stick_look_rate,
    stick_pitch_ratio: tun.stick_pitch_ratio,
    sprint_forward_threshold: tun.sprint_forward_threshold,
  });
  const pf = (actor: number, field: number) => pawns[actor * stride + field];

  // ---- live adjust (settings + dev tuning, stepped in game)
  let tuningRestart = false;
  const setTuning = (n: string, v: number) => {
    // The viewer replays the file's tuning; changing it would change the match.
    if (viewer) {
      hud.showToast("Episode viewer: tuning is locked");
      return tun[n] ?? NaN;
    }
    if (manual()) {
      hud.showToast("Stop manual recording first");
      return tun[n];
    }
    if (recording && !tuningRestart && tun[n] !== v) {
      finish("change");
      tuningRestart = true;
      queueMicrotask(() => {
        tuningRestart = false;
        if (!viewer && !recording) startRound(mapSpec);
      });
    }
    const r = host.sim.set_tuning(n, v);
    refreshTuning();
    return r;
  };
  const tuningAccess = {
    get: (n: string) => tun[n] ?? NaN,
    set: setTuning,
    locked: () => (manual() ? "Recording: dev tuning is locked" : viewer ? "Episode viewer: tuning is locked" : null),
  };
  const live = new LiveAdjust(buildTargets(host.tuningMeta, tuningAccess), tuningAccess, (t) => hud.showToast(t));
  input.onLiveAdjust = (slot, dir, big) => live.step(slot, dir, big);

  /** Refuses (with a toast) actions that would change the world while the viewer plays a file. */
  const viewerBusy = () => {
    if (viewer) hud.showToast("Episode viewer: exit it first");
    return viewer !== null;
  };

  // ---- pause / resume
  const menus = new Menus(
    {
      resume: () => resume(),
      getTuning: (n) => tun[n] ?? NaN,
      setTuning,
      tuningJson: () => host.sim.tuning_json(),
      respawnDummies: () => {
        if (debugLocked()) return;
        host.sim.respawn_dead();
        refreshPawns();
        hud.showToast("Respawned");
      },
      toggleRecord: () => toggleRecord(),
      isRecording: manual,
      session: () => recording?.header.meta.session_id,
      ended: () => viewer ? "" : ended,
      restart: () => startRound(mapSpec),
      quit: () => {
        if (mapLocked()) return;
        finish("quit");
        ended = "Match ended · " + score.join(" – ");
        menus.show("paused");
      },
      chooseModel: id => chooseModel(id),
      selfDamage: () => selfDamage(),
      toggleDebug: () => {
        showDebug = !showDebug;
      },
      saveSnapshot: () => {
        if (viewerBusy()) return;
        host.sim.save_snapshot();
        hud.showToast(`Snapshot saved at tick ${host.sim.tick()}`);
      },
      restoreSnapshot: () => {
        if (debugLocked()) return;
        if (host.sim.restore_snapshot()) {
          refreshPawns();
          fx.clear();
          cam.reset();
          refreshTuning();
          hud.showToast(`Snapshot restored (tick ${host.sim.tick()})`);
        } else hud.showToast("No snapshot saved");
      },
      stateHash: () => `tick ${host.sim.tick()} · ${host.sim.state_hash()}`,
      toast: (t) => hud.showToast(t),
      newMap: () => {
        if (mapLocked()) return hud.showToast(mapLocked()!);
        applyMap({ mode: "procedural", seed: randomSeed().toString(), profile: settings.map_profile, side: settings.map_side as MapChoice["side"] });
        resume();
      },
      applyMap: (c) => {
        if (mapLocked()) return hud.showToast(mapLocked()!);
        applyMap(c);
      },
      currentMap: () => (viewer ? `Watching ${viewer.describe()}` : describeMap(levelInfo)),
      watchEpisode: () => pickEpisode(),
      exitEpisode: () => closeEpisode(),
      watching: () => viewer !== null,
      mapLocked: () => mapLocked(),
      applyOpponent: () => {
        if (mapLocked()) return hud.showToast(mapLocked()!);
        selection++;
        if (settings.opponent === "model" && !model && settings.model_id) void chooseModel(settings.model_id, false);
        if (mapSpec.kind !== "generated") return hud.showToast("Bots play on procedural maps", 2.5);
        startRound(mapSpec);
        if (settings.opponent === "model" && !model) hud.showToast(settings.model_id ? "Loading model…" : "Choose a model below or import one. Classic plays until then.", 3.5);
        else hud.showToast(describeOpponent(), 2.5);
      },
      configureBot: () => {
        if (!mapLocked() && botActive) startRound(mapSpec);
      },
      currentOpponent: () => describeOpponent(),
      loadModel: () => modelPicker.click(),
      modelLabel: () => (model ? describeModel(model.manifest) : "No model loaded"),
    },
    host.tuningMeta,
    live.targets,
  );
  onSettingsChanged(() => {
    showDebug = settings.show_debug;
    if (settings.show_bot_vision && !vision.visible) host.sim.vision_reset();
    vision.visible = settings.show_bot_vision;
  });

  // ---- rounds and maps
  function describeOpponent() {
    if (botActive) {
      const b = JSON.parse(host.sim.bot_info(OPPONENT));
      const who = b.policy === "external" && model ? `model ${describeModel(model.manifest)}` : b.policy;
      return `Bot (${who}) · temperature ${b.temperature} · reaction ${b.reaction_ticks} ticks`;
    }
    if (mapSpec.kind !== "generated") return "Playground: five scripted dummies. Bots play on procedural maps.";
    return "Strafing dummy";
  }

  function mapLocked() {
    if (viewer) return "Episode viewer: exit it to change the map";
    return manual() ? "Recording: map changes are locked" : null;
  }

  /** Fresh world on `spec` (keeps the current tuning): respawns everyone and resets pickups. */
  function startRound(spec: MapSpec, forceManual = false, tuning = host.sim.tuning_json()) {
    finish(forceManual ? "manual" : "change");
    seed = randomSeed() >> 11n;
    ended = "";
    score.fill(0);
    deaths = 0;
    // On procedural maps a bot can take the opponent slot (an external controller).
    const wantBot = spec.kind === "generated" && settings.opponent !== "dummy";
    host.reset(seed, tuning, spec, wantBot ? "external" : null);
    botActive = wantBot;
    if (wantBot) {
      host.sim.bot_add(OPPONENT, botPolicy(), settings.bot_temperature, reactionTicks());
      const mode = feelMode();
      const defaults = botPolicy() === "external" ? model?.manifest.bot_settings : undefined;
      host.sim.bot_feel(OPPONENT, mode ? mode !== "instant" : defaults?.inertia ?? true,
        mode ? !["instant", "inertia"].includes(mode) : defaults?.perception_delay ?? false);
      if (mode === "short") host.sim.bot_delay(OPPONENT, 1, 2);
      if (mode === "long") host.sim.bot_delay(OPPONENT, 2, 3);
    }
    model?.reset();
    mapSpec = spec;
    worldChanged();
    if (forceManual || (botActive && settings.auto_record)) begin(!forceManual);
  }

  /** Refresh everything that depends on the world after it was replaced. */
  function worldChanged() {
    worldGen++;
    levelInfo = host.levelInfo();
    commands = new Float32Array(host.actors * 10);
    assists = new Float32Array(host.actors * 2);
    host.sim.assist_reset();
    host.sim.vision_reset();
    refreshPawns();
    refreshTuning();
    rebuildLevel();
    fx.clear();
    cam.reset();
    acc = 0;
  }

  // ---- episode viewer (saved training episodes and game recordings)
  const filePicker = Object.assign(document.createElement("input"), { type: "file", accept: ".json,application/json" });
  filePicker.addEventListener("change", () => {
    const f = filePicker.files?.[0];
    filePicker.value = "";
    if (f) f.text().then((t) => openEpisode(t, f.name));
  });
  function pickEpisode() {
    if (manual()) return hud.showToast("Stop recording first");
    filePicker.click();
  }
  // Dropping a file anywhere on the page opens it too.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    const files = Array.from(e.dataTransfer?.files ?? []);
    // An .onnx file (with its manifest) is a model; a lone .json is an episode.
    if (files.some((f) => f.name.toLowerCase().endsWith(".onnx"))) return void loadModelFiles(files);
    const f = files[0];
    if (f) f.text().then((t) => openEpisode(t, f.name));
  });

  /** Open an episode file in the viewer; returns an error message, or null when it plays. */
  function openEpisode(text: string, name: string): string | null {
    if (manual()) {
      hud.showToast("Stop recording first");
      return "recording";
    }
    let rec;
    try {
      rec = parseEpisode(text, host.layout);
    } catch (e) {
      const msg = `Cannot open ${name}: ${(e as Error).message}`;
      hud.showToast(msg, 5);
      return msg;
    }
    finish("change");
    if (viewer) viewer.destroy();
    else {
      mapBeforeViewer = mapSpec;
      tuningBeforeViewer = host.sim.tuning_json();
    }
    viewer = new EpisodeViewer(host, rec, name.replace(/\.json$/i, ""), {
      rebuilt: () => {
        botActive = false;
        mapSpec = rec.map ?? ARENA_MAP;
        worldChanged();
      },
      ticked: () => {
        refreshPawns();
        handleEvents();
        // Bot vision debug view: what the followed actor sees, at 20 Hz.
        if (settings.show_bot_vision && host.sim.tick() % 3 === 0) {
          const a = pov();
          host.sim.vision_observe(a);
          vision.draw(host.vision(), 0, 90 - 60 * host.pawns()[a * host.stride + P.ads_amount]);
        }
      },
      seeked: () => {
        refreshPawns();
        fx.clear();
        cam.reset();
      },
      exit: () => closeEpisode(),
      active: () => menus.mode === "playing",
      currentView: () => ({ eye: [...cam.eye] as Vec3, yaw: lastPose.yaw, pitch: lastPose.pitch }),
    });
    try {
      viewer.start();
    } catch (e) {
      const msg = `Cannot open ${name}: ${(e as Error).message}`;
      closeEpisode();
      hud.showToast(msg, 5);
      return msg;
    }
    resume();
    hud.showToast(`Watching ${viewer.describe()}`, 3);
    return null;
  }

  function closeEpisode() {
    if (!viewer) return;
    viewer.destroy();
    viewer = null;
    startRound(mapBeforeViewer, false, tuningBeforeViewer);
    pause();
  }

  /** Persist a Settings map choice, then start a round on it. */
  function applyMap(c: MapChoice) {
    const spec = resolveMap(c);
    setSetting("map_profile", c.profile);
    setSetting("map_mode", c.mode);
    setSetting("map_side", c.side);
    if (spec.kind === "generated") setSetting("map_seed", spec.map_seed);
    startRound(spec);
    hud.showToast(describeMap(levelInfo), 3);
  }

  function pause(mode: "paused" | "dev" = "paused") {
    if (menus.mode === "playing") {
      menus.show(mode);
      input.enabled = false;
      input.releaseAll();
      if (document.pointerLockElement) document.exitPointerLock();
    } else if (mode !== menus.mode) {
      menus.show(mode);
    }
  }

  function resume() {
    if (ended && !viewer) startRound(mapSpec);
    if (viewer) {
      // The viewer needs no pointer capture: the mouse drives its panel and camera.
      menus.show("playing");
      input.enabled = false;
      input.releaseAll();
      last = performance.now();
      return;
    }
    menus.show("playing");
    live.render();
    input.releaseAll();
    input.enabled = true;
    acc = 0;
    last = performance.now();
    if (input.device === "kbm") {
      // Browsers refuse re-locking for about a second after Esc; keep the menu then.
      const lock = (raw: boolean) =>
        (raw ? canvas.requestPointerLock({ unadjustedMovement: true } as never) : canvas.requestPointerLock()) as unknown as Promise<void> | undefined;
      let p = lock(settings.raw_mouse);
      if (settings.raw_mouse) {
        // Raw input is unsupported on some platforms: fall back to plain capture.
        p = p?.catch?.((e: unknown) => {
          if ((e as { name?: string })?.name === "NotSupportedError") {
            rawMouseActive = false;
            return lock(false);
          }
          throw e;
        });
      }
      rawMouseActive = settings.raw_mouse;
      p?.catch?.(() => {
        if (lockWorked) {
          // Browsers refuse re-capture for about a second after Esc.
          pause();
          hud.showToast("Mouse capture refused. Click Play again in a moment.", 2.5);
        } else {
          // Embedded or automated browsers may refuse capture outright; keep playing.
          input.dragLook = true;
          hud.showToast("Mouse capture refused: drag to look, keys and pads still work", 3);
        }
      });
    }
  }

  document.addEventListener("pointerlockchange", () => {
    input.locked = document.pointerLockElement === canvas;
    if (input.locked) {
      input.dragLook = false;
      lockWorked = true;
    }
    if (!input.locked && menus.mode === "playing" && input.device === "kbm" && !viewer) pause();
  });
  window.addEventListener("blur", () => {
    if (input.device === "kbm") pause();
    else input.releaseAll();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { pause(); flush("hidden", false); }
  });
  window.addEventListener("pagehide", e => {
    if (e.persisted) flush("hidden", false);
    else finish("quit");
  });
  canvas.addEventListener("click", () => {
    if (menus.mode === "playing" && input.device === "kbm" && !input.locked && !viewer) resume();
  });

  input.onAction = (a) => {
    switch (a) {
      case "back":
        if (menus.mode === "playing") pause();
        else if (menus.mode !== "paused") menus.show("paused");
        break;
      case "pause":
        if (menus.mode === "playing") pause();
        else if (menus.mode === "paused") resume();
        else menus.show("paused");
        break;
      case "dev":
        if (menus.mode === "dev") resume();
        else pause("dev");
        break;
      case "debug":
        showDebug = !showDebug;
        break;
      case "record":
        toggleRecord();
        break;
      case "self_damage":
        selfDamage();
        break;
    }
  };
  function debugLocked() {
    if (manual()) hud.showToast("Stop manual recording before changing world state");
    else if (recording) hud.showToast("Turn off Record matches vs bots before using debug actions");
    return !!recording || viewerBusy();
  }
  function selfDamage() {
    if (debugLocked()) return;
    host.sim.debug_damage(PLAYER, 25);
    refreshPawns();
    hud.damaged(25);
  }

  function flush(reason: End, final: boolean) {
    if (!recording) return;
    const current = recording;
    current.flush(reason, final, settings.recording_mb, import.meta.env.DEV, msg => hud.showToast(msg, 6))
      .then(() => {
        if (current.failed && current === recording) {
          recording = null;
          hud.setRecording(false);
        }
      });
  }

  function finish(reason: End) {
    flush(reason, true);
    recording = null;
    hud.setRecording(false);
  }

  function toggleRecord() {
    if (viewerBusy()) return;
    if (manual()) finish("manual");
    else {
      startRound(mapSpec, true);
      hud.showToast("Manual recording · world reset");
    }
    menus.show(menus.mode);
  }

  function begin(auto: boolean) {
    const bot = botActive ? JSON.parse(host.sim.bot_info(OPPONENT)) : null;
    recording = new Capture({
      format: "fps-recording-v1",
      sim_version: host.layout.sim_version,
      mapgen_version: host.layout.mapgen_version,
      policy_contract: host.layout.policy_contract,
      level_id: levelInfo.level_id,
      map: mapSpec,
      ...(bot ? botRecordingFields(bot) : {}),
      seed: Number(seed),
      actors: host.actors,
      tuning: JSON.parse(host.sim.tuning_json()),
      meta: {
        session_id: randomSeed().toString(16) + "-" + seed.toString(16),
        source: "human", auto, client_build: __CLIENT_BUILD__,
        opponent: {
          policy: bot?.policy ?? "dummy", knobs: bot?.knobs ?? {},
          model_id: bot?.policy === "external" ? model!.manifest.model_id : null,
        },
        map_profile: mapSpec.kind === "generated" ? mapSpec.profile ?? "standard" : "standard",
        input_device: input.device === "pad" ? "gamepad" : "mouse",
        outcome: { kills: 0, deaths: 0, duration_s: 0, ended: "hidden" },
      },
    });
    hud.setRecording(true);
  }

  /** Recording fields for the bot. A model bot is listed under `agents`, not `bots`:
   *  `replay verify` re-runs `bots`, and a model cannot run there (its commands are recorded). */
  function botRecordingFields(bot: { policy: string; temperature: number; reaction_ticks: number; inertia: boolean; perception_delay: boolean; delay_captures: [number, number]; knobs: Record<string, number> | null }) {
    if (bot.policy === "external") {
      return {
        opponent: "external",
        bots: [],
        agents: [
          { actor: PLAYER, policy: "player", temperature: 0 },
          { actor: OPPONENT, policy: "external", temperature: bot.temperature, reaction_ticks: bot.reaction_ticks, inertia: bot.inertia, perception_delay: bot.perception_delay, delay_captures: bot.delay_captures, model_id: model!.manifest.model_id },
        ],
      };
    }
    return {
      opponent: "external",
      bots: [{ actor: OPPONENT, policy: bot.policy, temperature: bot.temperature, reaction_ticks: bot.reaction_ticks, inertia: bot.inertia, perception_delay: bot.perception_delay, delay_captures: bot.delay_captures, knobs: bot.knobs }],
    };
  }

  // ---- the model bot: run the network when the bot waits for a decision
  function driveModel() {
    if (!botActive || !model || modelBusy || viewer) return;
    const t = host.sim.tick() - 1; // the tick just stepped; bots capture on multiples of 3
    if (t % 3 !== 0) return;
    const info = JSON.parse(host.sim.bot_info(OPPONENT));
    if (info.policy !== "external" || info.awaiting !== t) return;
    // Copies: WASM memory views die on the next sim call, and the inputs go to a worker.
    const vision = host.botVision(OPPONENT).slice();
    const state = host.botState(OPPONENT).slice();
    const m = model;
    if (info.first_of_life) m.reset();
    const gen = worldGen;
    const t0 = performance.now();
    modelBusy = true;
    m.run(vision, state, m.hidden.slice())
      .then(({ logits, hidden }) => {
        if (gen !== worldGen || m !== model) return; // the world or the model changed meanwhile
        // Applies on the next tick; dropped if the bot has captured again (too slow).
        if (host.sim.bot_submit(OPPONENT, t, logits)) m.hidden.set(hidden);
        else modelStats.dropped++;
      })
      .catch((e) => {
        console.error(e);
        hud.showToast(`Model error: ${(e as Error).message}`, 4);
      })
      .finally(() => {
        modelBusy = false;
        modelStats.runs++;
        modelStats.ms = lerp(modelStats.ms || performance.now() - t0, performance.now() - t0, 0.1);
      });
  }

  // ---- loading a model (file picker, drop, or the copy saved in IndexedDB)
  const modelPicker = Object.assign(document.createElement("input"), { type: "file", multiple: true, accept: ".json,.onnx" });
  modelPicker.addEventListener("change", () => {
    const files = Array.from(modelPicker.files ?? []);
    modelPicker.value = "";
    if (files.length) loadModelFiles(files);
  });

  async function chooseModel(id: string, announce = true) {
    const token = ++selection;
    try {
      const saved = id ? await selectModel(id) : await loadSavedModel("");
      if (saved && token === selection) {
        const ok = await useModel(saved.manifest, saved.onnx, announce, token, id || saved.manifest.model_id);
        if (!ok && token === selection) menus.show(menus.mode);
      }
    } catch (err) {
      if (token !== selection) return;
      hud.showToast(String(err), 6);
      menus.show(menus.mode);
    }
  }

  async function loadModelFiles(files: File[]) {
    const token = ++selection;
    try {
      const { manifest, onnx } = await readModelFiles(files);
      const ok = await useModel(manifest, onnx, true, token);
      if (ok) {
        try { await saveModel(manifest, onnx); }
        catch (err) { hud.showToast("Model loaded for this session only. " + err, 5); }
        menus.show(menus.mode);
      }
    } catch (e) {
      hud.showToast(`Cannot load the model: ${(e as Error).message}`, 5);
    }
  }

  /** Check, load and switch to a model; returns whether it is now the model. */
  async function useModel(manifest: Manifest, onnx: Uint8Array, announce: boolean, token = ++selection, key = manifest.model_id): Promise<boolean> {
    if (token !== selection) return false;
    if (mapLocked()) {
      hud.showToast(mapLocked()!);
      return false;
    }
    const bad = checkManifest(manifest, host.layout);
    if (bad.length) {
      hud.showToast(`Model ${manifest?.model_id ?? "?"} refused: ${bad.join("; ")}`, 6);
      return false;
    }
    if (announce) hud.showToast("Loading model…", 2);
    // A copy: the runtime's worker takes ownership of the buffer it is given (it is saved afterwards).
    const next = await ModelPolicy.create(manifest, onnx.slice());
    if (mapLocked() || token !== selection) {
      await next.release();
      return false;
    }
    setSetting("model_id", key);
    const old = model;
    model = next;
    modelStats.runs = modelStats.dropped = modelStats.ms = 0;
    old?.release();
    if (announce) {
      setSetting("opponent", "model");
      if (!mapLocked() && mapSpec.kind === "generated") startRound(mapSpec);
      const notes = manifestNotes(manifest, host.layout);
      hud.showToast(`Model loaded: ${describeModel(manifest)}${notes.length ? ` (${notes.join("; ")})` : ""}`, 4);
    } else if (botActive && settings.opponent === "model") {
      startRound(mapSpec);
    }
    menus.show(menus.mode);
    return true;
  }

  // ---- per-tick event handling
  function handleEvents() {
    const ev = host.events();
    const es = host.layout.event.stride;
    const me = pov();
    const eyes = eyesView();
    for (let i = 0; i + es <= ev.length; i += es) {
      const type = ev[i], actor = ev[i + 1];
      switch (type) {
        case EV.landed:
          if (actor === me) cam.landed(ev[i + 2], tun as never);
          break;
        case EV.traversal_started:
          if (actor === me) cam.traversal(ev[i + 2], tun as never);
          break;
        case EV.fired: {
          const to: Vec3 = [ev[i + 5], ev[i + 6], ev[i + 7]];
          const n: Vec3 = [ev[i + 8], ev[i + 9], ev[i + 10]];
          let from: Vec3 = [ev[i + 2], ev[i + 3], ev[i + 4]];
          if (actor === me && eyes) {
            vm.fired();
            from = add(cam.eye, applyBasis(cam.basis, vm.muzzleCamera()));
          }
          fx.shot(from, to, n, ev[i + 11] > 0.5);
          break;
        }
        case EV.hit:
          if (actor === me && eyes) hud.hit(ev[i + 4] > 0.5, ev[i + 5] > 0.5);
          break;
        case EV.damaged:
          if (actor === me && eyes) hud.damaged(ev[i + 2]);
          break;
        case EV.died:
          if (!viewer) {
            const killer = ev[i + 2];
            if (killer !== actor && (killer === 0 || killer === 1)) score[killer]++;
            if (actor === PLAYER) deaths++;
          }
          if (actor === me && !viewer) hud.showToast("Eliminated");
          break;
        case EV.picked_up:
          if (actor === me && !viewer) hud.showToast("+ Ammo (reserve full)");
          break;
        case EV.respawned:
          if (actor === me) {
            cam.reset();
            host.sim.vision_reset();
          }
          break;
      }
    }
  }

  function tick() {
    input.sampleTick(lookTuning(), DT, cmd, assistOut);
    commands.fill(0);
    assists.fill(0);
    commands.set(cmd, PLAYER * 10);
    assists.set(assistOut, PLAYER * 2);
    host.sim.step(commands, assists);
    refreshPawns();
    handleEvents();
    const ticks = host.sim.tick();
    if (recording) {
      const hash = host.sim.state_hash();
      if (botActive && recording.ticks % 3 === 0) {
        const row = [];
        row[OPPONENT] = JSON.parse(host.sim.bot_markers(OPPONENT));
        (recording.header.markers ??= []).push(row);
      }
      recording.step(botActive ? host.commands() : cmd, assistOut, hash, input.device === "pad");
      Object.assign(recording.header.meta.outcome, { kills: score[0], deaths });
      if (ticks % 300 === 0) flush("hidden", false);
    }
    if (mapSpec.kind === "generated") ended = result(score, ticks, settings);
    if (ended) {
      finish("limit");
      pause();
      return;
    }
    driveModel();
    if (settings.aim_assist && input.device === "pad") host.sim.assist_tick(cmd[5] > 0.5);
    else host.sim.assist_reset();
    // Bot vision debug view at 20 Hz: the real sensor from the player's eye,
    // or the bot's own latest observation. The sensor FOV follows the ADS
    // blend, 90° to 30° (observation format v5).
    const fovOf = (a: number) => 90 - 60 * host.pawns()[a * host.stride + P.ads_amount];
    if (settings.show_bot_vision && host.sim.tick() % 3 === 0) {
      if (settings.bot_vision_from_bot && botActive) {
        vision.draw(host.botPlanes(OPPONENT), 0, fovOf(OPPONENT));
      } else {
        const t0 = performance.now();
        host.sim.vision_observe(PLAYER);
        visionMs = lerp(visionMs, performance.now() - t0, 0.2);
        vision.draw(host.vision(), visionMs, fovOf(PLAYER));
      }
    }
  }

  // ---- static level meshes (rebuilt when a round starts on another map)
  let levelModels = [] as { model: Float32Array; color: number[] }[];
  function rebuildLevel() {
    boxes = new Float32Array(host.boxes());
    levelModels = [];
    const bs = host.layout.box.stride;
    const palette = [
      [0.56, 0.6, 0.55], // floor
      [0.74, 0.72, 0.68], // wall
      [0.42, 0.5, 0.62], // cover
    ];
    for (let i = 0; i + bs <= boxes.length; i += bs) {
      const kind = boxes[i + 1];
      const v = (o: number): Vec3 => [boxes[i + o], boxes[i + o + 1], boxes[i + o + 2]];
      const h = v(6);
      levelModels.push({ model: compose(mat4(), v(9), v(12), v(15), [h[0] * 2, h[1] * 2, h[2] * 2], v(3)), color: palette[kind] ?? palette[1] });
    }
  }
  rebuildLevel();
  // Start in the persisted mode: a reload restores the last procedural map.
  if (settings.map_mode === "procedural") {
    applyMap({ mode: "procedural", seed: settings.map_seed, profile: settings.map_profile, side: settings.map_side as MapChoice["side"] });
    menus.show(menus.mode);
  }

  const view = mat4(), proj = mat4(), vmProj = mat4(), ident = mat4(), tmp = mat4();
  const hudEl = document.getElementById("hud")!;
  const lastPose = { yaw: 0, pitch: 0 };

  function frame(now: number) {
    requestAnimationFrame(frame);
    const dt = Math.min((now - last) / 1000, 0.25);
    last = now;
    if (dt > 0) fpsAvg = lerp(fpsAvg, 1 / dt, 0.05);
    input.pollPad();

    const playing = menus.mode === "playing";
    let alpha = 1;
    if (playing && viewer) {
      viewer.advance(dt);
      alpha = viewer.alpha;
    } else if (playing) {
      const cyaw = pf(PLAYER, P.yaw), cpitch = pf(PLAYER, P.pitch);
      input.frame(dt, lookTuning(), DT, (mag) => {
        const prev = input.previewDeg();
        const a = host.sim.assist_frame(cyaw - prev[0] * DEG, cpitch + prev[1] * DEG, mag);
        lastAssist = { target: a[3] > 0.5, strength: a[4], slowdown: a[0] };
        return { slowdown: a[0], cx: a[1], cy: a[2] };
      });
      acc += dt;
      let n = 0;
      while (!ended && acc >= DT && n < MAX_CATCHUP) {
        tick();
        acc -= DT;
        n++;
      }
      if (acc >= DT) {
        overruns++;
        droppedTicks += Math.floor(acc / DT);
        acc %= DT;
      }
      alpha = acc / DT;
    }

    // ---- viewed pose: interpolated body. The player's look is previewed between
    // ticks (no double rotation); a replayed actor's look is interpolated.
    const me = pov();
    const eyes = eyesView();
    let yaw: number, pitch: number;
    if (viewer) {
      yaw = lerpAngle(pf(me, P.prev_yaw), pf(me, P.yaw), alpha);
      pitch = lerp(pf(me, P.prev_pitch), pf(me, P.pitch), alpha);
    } else {
      const prev = playing ? input.previewDeg() : [0, 0];
      yaw = pf(PLAYER, P.yaw) - prev[0] * DEG;
      pitch = clamp(pf(PLAYER, P.pitch) + prev[1] * DEG, -PITCH_LIMIT, PITCH_LIMIT);
    }
    const ip = (a: number, f: number) => lerp(pf(a, f - 3), pf(a, f), alpha); // prev_x is 3 before x
    const flags = pf(me, P.flags);
    const has = (f: number) => (flags & f) !== 0;
    const ads = pf(me, P.ads_amount);
    const traversing = (TRAVERSAL_MOVE_STATES as readonly number[]).includes(pf(me, P.move_state));
    const feetOf = (a: number): Vec3 => [ip(a, P.x), ip(a, P.y), ip(a, P.z)];

    const aspect = renderer.resize();
    cam.update(
      playing ? dt : 0,
      {
        origin: feetOf(me),
        height: pf(me, P.height),
        yaw,
        pitch,
        recoilX: pf(me, P.recoil_x),
        recoilY: pf(me, P.recoil_y),
        onFloor: has(FLAG.on_floor),
        sliding: has(FLAG.sliding),
        sprinting: has(FLAG.sprinting),
        hspeed: pf(me, P.hspeed),
        ads,
        dead: has(FLAG.dead),
      },
      tun as never,
      settings.fov,
    );
    let eye = cam.eye, basis = cam.basis;
    let fovY = cam.fovY;
    if (viewer && !eyes) {
      // Chase or free camera: no first-person effects; the settings FOV (horizontal at 16:9).
      const v = viewer.view({ feet: feetOf(me), height: pf(me, P.height), yaw });
      eye = v.eye;
      basis = yawPitchBasis(v.yaw, v.pitch);
      fovY = 2 * Math.atan(Math.tan((settings.fov * DEG) / 2) / (16 / 9));
      lastPose.yaw = v.yaw;
      lastPose.pitch = v.pitch;
    } else {
      lastPose.yaw = yaw;
      lastPose.pitch = pitch;
    }
    // Keep vertical FOV for 16:9 or wider; narrower windows keep horizontal FOV.
    if (aspect < 16 / 9) fovY = 2 * Math.atan(Math.tan(fovY / 2) * (16 / 9) / aspect);
    perspective(proj, fovY, aspect, 0.04, 400);
    viewFromBasis(view, basis[0], basis[1], basis[2], eye);

    vm.update(playing ? dt : 0, {
      yaw,
      pitch,
      ads,
      hspeed: pf(me, P.hspeed),
      onFloor: has(FLAG.on_floor),
      sliding: has(FLAG.sliding),
      sprinting: has(FLAG.sprinting),
      reloading: has(FLAG.reloading),
      reloadProgress: pf(me, P.reload_progress),
      traversing,
    });
    if (playing) fx.update(dt);

    // ---- draw world
    renderer.beginFrame();
    renderer.setCamera(view, proj, eye, true);
    for (const b of levelModels) renderer.draw(renderer.cube, b.model, b.color, 0, 1);
    for (let a = 0; a < host.actors; a++) {
      if (a === me && eyes) continue;
      const f = pf(a, P.flags);
      if (f & FLAG.dead) continue;
      const h = pf(a, P.height);
      const y = lerpAngle(pf(a, P.prev_yaw), pf(a, P.yaw), alpha);
      const basis = yawPitchBasis(y, 0);
      const feet: Vec3 = [ip(a, P.x), ip(a, P.y), ip(a, P.z)];
      const hurt = clamp(1 - pf(a, P.health) / pf(a, P.max_health), 0, 1);
      compose(tmp, basis[0], basis[1], basis[2], [1, h / 1.8, 1], [feet[0], feet[1] + h / 2, feet[2]]);
      renderer.draw(renderer.capsule, tmp, [0.85, lerp(0.42, 0.2, hurt), lerp(0.25, 0.2, hurt)]);
      // Visor shows facing.
      const visor = add(feet, applyBasis(basis, [0, h - 0.3, -0.33]));
      compose(tmp, basis[0], basis[1], basis[2], [0.42, 0.12, 0.16], visor);
      renderer.draw(renderer.cube, tmp, [0.12, 0.14, 0.18]);
    }
    if (viewer) {
      const goal = host.sim.beacon_center();
      if (goal.length === 3) {
        compose(tmp, [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 3, 0.5], [goal[0], goal[1], goal[2]]);
        renderer.draw(renderer.cube, tmp, [0.1, 0.95, 0.95]);
      }
    }
    // Pickups: an olive ammo crate with a yellow band, while active.
    {
      const ks = host.layout.pickup.stride;
      for (let i = 0; i + ks <= pickups.length; i += ks) {
        if (pickups[i + PK.active] < 0.5) continue;
        const half: Vec3 = [pickups[i + PK.hx], pickups[i + PK.hy], pickups[i + PK.hz]];
        const c: Vec3 = [pickups[i + PK.x], pickups[i + PK.y] + half[1], pickups[i + PK.z]];
        compose(tmp, [1, 0, 0], [0, 1, 0], [0, 0, 1], [half[0] * 2, half[1] * 2, half[2] * 2], c);
        renderer.draw(renderer.cube, tmp, [0.36, 0.44, 0.22]);
        compose(tmp, [1, 0, 0], [0, 1, 0], [0, 0, 1], [half[0] * 2 + 0.02, half[1] * 0.5, half[2] * 2 + 0.02], c);
        renderer.draw(renderer.cube, tmp, [0.95, 0.78, 0.2]);
      }
    }
    renderer.setBlend(true);
    fx.draw(renderer);
    renderer.setBlend(false);

    // ---- viewmodel in camera space, own depth range
    if (eyes && !has(FLAG.dead)) {
      renderer.clearDepth();
      perspective(vmProj, fovY, aspect, 0.01, 10);
      renderer.setCamera(ident, vmProj, [0, 0, 0], false);
      for (const part of vm.parts()) {
        renderer.setBlend(part.emissive > 0);
        renderer.draw(renderer.cube, part.model, part.color, part.emissive);
      }
      renderer.setBlend(false);
    }

    const seconds = Math.floor(host.sim.tick() / 60);
    scoreboard.hidden = !!viewer || mapSpec.kind !== "generated";
    scoreboard.textContent = score.join(" – ") + "   ·   " + Math.floor(seconds / 60) + ":" +
      String(seconds % 60).padStart(2, "0") + (settings.practice ? "   ·   Practice" : "") + "   ·   " + levelInfo.level_id;
    // ---- HUD
    hud.update(playing ? dt : 0, {
      health: pf(me, P.health),
      maxHealth: pf(me, P.max_health),
      mag: pf(me, P.mag),
      magSize: tun.mag_size,
      reserve: pf(me, P.reserve),
      reloading: has(FLAG.reloading),
      reloadProgress: pf(me, P.reload_progress),
      dead: eyes && has(FLAG.dead),
      respawnIn: pf(me, P.respawn_in),
      spreadDeg: pf(me, P.spread),
      vfov: fovY,
      ads,
      hideCrosshair: !eyes || has(FLAG.sprinting) || has(FLAG.sliding),
    });
    hudEl.style.display = eyes ? "" : "none";
    if (viewer) {
      multiply(tmp, proj, view);
      const w = canvas.clientWidth, hgt = canvas.clientHeight;
      const project = (p: Vec3): [number, number] | null => {
        const x = tmp[0] * p[0] + tmp[4] * p[1] + tmp[8] * p[2] + tmp[12];
        const y = tmp[1] * p[0] + tmp[5] * p[1] + tmp[9] * p[2] + tmp[13];
        const cw = tmp[3] * p[0] + tmp[7] * p[1] + tmp[11] * p[2] + tmp[15];
        if (cw <= 0.05) return null;
        return [(x / cw * 0.5 + 0.5) * w, (0.5 - y / cw * 0.5) * hgt];
      };
      const poses = Array.from({ length: host.actors }, (_, a) => ({
        feet: feetOf(a),
        height: pf(a, P.height),
        yaw: pf(a, P.yaw),
        dead: (pf(a, P.flags) & FLAG.dead) !== 0,
      }));
      viewer.updateTags(poses, project);
    }
    if (showDebug) {
      const vel: Vec3 = [pf(me, P.vx), pf(me, P.vy), pf(me, P.vz)];
      hud.setDebug(
        `${fpsAvg.toFixed(0)} fps · tick ${host.sim.tick()} · overruns ${overruns} (${droppedTicks} dropped)\n` +
          `speed ${pf(me, P.hspeed).toFixed(2)} m/s · vy ${vel[1].toFixed(2)} · ${MOVE_STATES[pf(me, P.move_state)] ?? "?"}\n` +
          `pos ${ip(me, P.x).toFixed(2)} ${ip(me, P.y).toFixed(2)} ${ip(me, P.z).toFixed(2)} · height ${pf(me, P.height).toFixed(2)}\n` +
          `device ${input.device}${input.padConnected ? " (pad connected)" : ""} · input ${Array.from(cmd.slice(0, 4), (v) => v.toFixed(2)).join(" ")}\n` +
          `spread ${pf(me, P.spread).toFixed(2)}° · ads ${ads.toFixed(2)} · fov ${(fovY / DEG).toFixed(1)}° v\n` +
          `assist ${lastAssist.target ? `target s=${lastAssist.strength.toFixed(2)} slow=${lastAssist.slowdown.toFixed(2)}` : "none"}` +
          (botActive ? `\n${botLine()}` : ""),
      );
    } else hud.setDebug(null);
  }
  requestAnimationFrame(frame);

  function botLine() {
    const b = JSON.parse(host.sim.bot_info(OPPONENT));
    const hp = pf(OPPONENT, P.health).toFixed(0);
    const st = MOVE_STATES[pf(OPPONENT, P.move_state)] ?? "?";
    const m = b.policy === "external" && model ? ` · model ${modelStats.ms.toFixed(1)} ms/decision, ${modelStats.dropped} late` : "";
    return `bot ${b.policy} T=${b.temperature} · ${st} · hp ${hp} · mag ${pf(OPPONENT, P.mag)} · decisions ${b.decisions} (${b.dropped} dropped)${m}`;
  }

  // Developer hook for automated browser checks.
  (window as unknown as { __game: unknown }).__game = {
    host,
    input,
    menus,
    live,
    get rawMouseActive() {
      return rawMouseActive;
    },
    get pawns() {
      return pawns;
    },
    get overruns() {
      return overruns;
    },
    get recording() {
      return recording;
    },
    toggleRecord,
    resume,
    pause,
    get map() {
      return { spec: mapSpec, info: levelInfo };
    },
    get bot() {
      return botActive ? JSON.parse(host.sim.bot_info(OPPONENT)) : null;
    },
    startRound,
    openEpisode,
    closeEpisode,
    useModel,
    get model() {
      return model ? { manifest: model.manifest, stats: { ...modelStats } } : null;
    },
    get viewer() {
      return viewer;
    },
  };
  document.getElementById("loading")!.remove();
  // A blank id also finds the migrated single-entry store.
  if (settings.opponent === "model") void chooseModel(settings.model_id, false);
}

function fatal(msg: string) {
  const l = document.getElementById("loading");
  if (l) l.textContent = `Cannot start: ${msg}`;
}

main().catch((e) => {
  console.error(e);
  fatal(String(e));
});

// Developer comparisons. Each trio shares one blind permutation in this browser, across tabs.
function feelMode(): string | undefined {
  const mode = new URLSearchParams(location.search).get("feel") ?? "";
  if (["instant", "inertia", "short", "long", "delayed"].includes(mode)) return mode;
  const [letters, key, choices] = "XYZ".includes(mode)
    ? ["XYZ", "bot-playtest-delay", ["inertia", "short", "long"]] as const
    : ["ABC", "bot-playtest-A2", ["instant", "inertia", "delayed"]] as const;
  const index = letters.indexOf(mode);
  if (mode.length !== 1 || index < 0) return;
  if (!localStorage.getItem(key)) {
    const order: string[] = [...choices];
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    localStorage.setItem(key, JSON.stringify(order));
  }
  return JSON.parse(localStorage.getItem(key)!)[index];
}
