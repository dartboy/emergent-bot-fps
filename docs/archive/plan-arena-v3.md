# Plan: arena v3: tall maps, scripted bot styles, human-data pretraining, league RL

Revised 2026-12-13 after a planning conversation with the user. The plan is to be executed by several agents working in parallel, each in its own git worktree. Read this file first, then your silo's handoff:

| Silo | Handoff | Owns |
| --- | --- | --- |
| A: map generator v3 | `docs/archive/handoff-v3-A-mapgen.md` | `crates/sim/src/mapgen*`, spawn and respawn code in `world.rs`, map-spec parsing in `crates/browser` |
| B: scripted bot styles | `docs/archive/handoff-v3-B-scripted.md` | `crates/sim/src/bot/*` |
| C: client (opponents, auto-record, export) | `docs/archive/handoff-v3-C-client.md` | `client/src/*`, `client/vite.config.ts` |
| D: training env | `docs/archive/handoff-v3-D-env.md` | `crates/arena-env/*` |
| E: trainer (opponent pool, league, shaping schedule, anchor) | `docs/archive/handoff-v3-E-league.md` | `trainer/fps_trainer/{train,config,export}.py`, new `league.py` and `eval.py`, `trainer/configs/*` |
| F: human data to BPTT pretraining | `docs/archive/handoff-v3-F-imitation.md` | `crates/replay/*`, new `trainer/fps_trainer/{dataset,bc}.py` |

`rebuild.md` (contracts) and `DECISIONS.md` (decision log) still govern. Every silo adds its own rows to `DECISIONS.md` **in a new file** `docs/archive/decisions-v3-<silo>.md`. The integrator folds those files into `DECISIONS.md` at merge, so that file never conflicts.

---

## 1. What the user decided

**Match rules and continuity**

- Normal browser 1v1 ends at 5 kills or 300 simulated seconds. Pool and league start at 5 kills or 60 seconds. Both limits are configurable. Unlimited browser practice disables both. Finish the whole terminal tick, compare kills, tie on equal scores, no overtime. Browser offers rematch or new map. Headless worlds reset immediately and advance fixed ticks without sleeping or rendering.
- Start fresh at sim-0.6.0. Leave all old recordings, episodes, runs and exports intact. Reject incompatible files with a version explanation. For future playback retain the versioned source revision including generator, build metadata, seeds and exact map spec. No historical player this milestone.
- Preserve the original Fragger timeline (Phase 0 and C). Keep observation v4, state/action layouts 1, policy contract 2, GRU 256 and 3-tick cadence unchanged. Training version differences are informational for compatible models.
- Neural navigation should emerge from existing observations and the GRU. No extra spatial input, planner or goal task in v3. Scripted memory stays private to the script. Revisit after observing encounter rates. A later experiment could fork a winning checkpoint, interleave exploration episodes with ordinary matches and compare against the unchanged parent. A specific destination needs an observable cue or goal specification. Exploration alone does not teach following an arbitrary goal.

**Maps**
- Ramp angles are {10°, 15°, 20°} as today, plus 35° for the tall pieces. No other angles.
- New 3 m pieces (pillar height): mesas reached by a 35° ramp; two-tier high points (a low ramp at today's angles to a 1.5 m ledge, then 35° to 3 m); narrow bridges at 3 m between mesas; cover on mesa tops.
- Training profile: maps 20–80 m with cover density per area roughly equal across sizes. A 20 m arena gets only a handful of elements: tall cover, a low wall or two, pillars, and no mesas. Large features are gated by size.
- Spawns are chosen from validated candidate points, in game and in training. The two spawns of a pair never have line of sight to each other. This replaces the spawns derived from map symmetry. The layout stays symmetric. Training pairs may be asymmetric. Browser and fixed evaluation use mirrored starts. Pick a fresh JS-safe world seed each match independently of map seed, and reuse it for paired side swaps.

**Scripted bots**
- There is one scripted brain with knobs, plus named presets. Presets are playable in the browser and usable in training, and in training their knobs can be randomized (jittered).
- Presets: **classic** (today's bot, bit-identical), **hesitant**, **overcorrector**, **tagger**, **camper**, **parkour**.
- The Tagger hunts, tags (gets close with the target in view), then flees. After 5 tags it **turns hunter**: it switches to lethal classic-style aim until either pawn dies, then resets. This is purely a brain mode, with no new sim rule.
- The NN's reward against a Tagger is the same permanent and temporary rewards as against other opponents.

**Human data and BPTT**
- Goal: behaviour-cloning (BC) pretraining with truncated BPTT through the GRU on human play, then PPO from those weights with a KL anchor toward the BC policy (weight annealed).
- Export: the client auto-records every match against a bot, with metadata. Saving goes through the dev server, with an "Export all" fallback.

**RL**
- NN vs NN is a **PPO league only**: frozen past snapshots plus scripted presets in the opponent pool, with an Elo table. No evolution strategies.
- The user wants behaviour to be **emergent**. The permanent v3 reward starts at +1 per kill, −1 per death, +0.005 per HP dealt, −0.005 per HP taken, and one terminal +2 win / −2 loss / 0 draw. All configurable. Preserve legacy fragger() defaults. The only temporary shaping allowed is
  - `no_target_shot`: a penalty per shot fired while the shooter's latest observation has **zero opponent pixels anywhere on the 96×96 vision**.
  - `explore`: a bonus for each new cell visited during a life.
  - Both are config weights with a linear fade (default: fade to 0 over a configurable number of env steps). A fade of 0 means the term stays permanently.
- Maintain configurable small, medium and large map shares (20–35, 36–51, 52–80 m, initially equal) and a permanent mix of opponent difficulties. Headless training draws the enemy from the scripted preset list at random (weighted, knobs jittered), and later mixes in league snapshots.

**Logistics**
- The integrator commits the current uncommitted work before handoff (with the user's OK), so all worktrees share one base.
- This plan lives in `docs/`, with one handoff per silo, with this document as the integration runbook.

### Background: does RL use backprop?

Yes. PPO computes a surrogate loss from sampled actions and advantages and backpropagates it through the whole network, including BPTT through the GRU over the rollout sequence. The gradient picks which weights to nudge. "Nudge copies and keep the winner" is evolution strategies, a gradient-free method. The user chose not to pursue it. NN-vs-NN comparison happens through the league's Elo table instead.

---

## 2. Shared contracts (frozen in Phase 0)

These signatures land as **stubs on the base commit** before any silo starts. Silos code against them and must not change them without the integrator. A stub compiles and keeps today's behaviour, for example a new preset that falls back to classic.

### C1. Map profiles and level ids (`crates/sim/src/mapgen.rs`)

```rust
pub const MAPGEN_VERSION: &str = "gen_v3";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapProfile { Standard, Training }          // names "standard", "training"
impl MapProfile { pub fn name(self) -> &'static str; pub fn from_name(&str) -> Option<Self>; }
impl MapGenParams { pub fn for_profile(p: MapProfile) -> MapGenParams; }  // Standard 40–80, Training 20–80
pub fn generate_profile(map_seed: u64, profile: MapProfile) -> GeneratedMap; // generate() == Standard
```

- The level id is `gen_v3:<profile>:<hex16 seed>`.
- Freeze gen_v2 through the pre-v3 Git revision. Only gen_v3 is required at runtime. Reject stale versions before reconstruction.
- In recordings and episodes, the map spec JSON gains an optional `"profile"` (default `"standard"`).
- **Spawns:** `GeneratedMap` exposes `spawn_candidates: Vec<SpawnPoint>` and `spawn_pairs: Vec<(u16, u16)>`, the validated pairs that are LOS-free and far enough apart. Carry candidates and pair indices into Level. MapSpec::Generated carries profile and pair_mode ("mirrored" by default or "any" for training), serialized in every adapter. Profile controls size independently of pair mode. The world picks a pair from its world seed (stream `Spawn`), and a side swap maps the pair. The pick is not part of the level, so one map can start from different pairs.

### C2. Scripted presets and knobs (`crates/sim/src/bot/`)

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptedPreset { Classic, Hesitant, Overcorrector, Tagger, Camper, Parkour }
pub enum PolicySource { Scripted(ScriptedPreset), Random, External }
// names: "scripted" == "scripted:classic", "scripted:hesitant", ... ; name() returns the long form
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptedKnobs { /* fields in handoff B; all f64 or u32, Copy */ }
impl ScriptedPreset { pub const ALL: [ScriptedPreset; 6]; pub fn knobs(self) -> ScriptedKnobs; pub fn label(self) -> &'static str; }
impl ScriptedKnobs {
    pub fn jitter(&self, rng: &mut Rng, amount: f64) -> ScriptedKnobs;   // multiplicative ±amount within each knob's range
    pub fn with_overrides(&self, kv: &[(String, f64)]) -> Result<ScriptedKnobs, String>;
}
impl Bot { pub fn set_scripted_knobs(&mut self, knobs: ScriptedKnobs); }   // resets the brain
```

- In the browser, `bot_add` and `bot_set_policy` accept the new names unchanged. New method: `bot_set_knobs(actor, json)`, a flat JSON of overrides.
- `ScriptedPreset::Classic` with default knobs must produce **bit-identical logits** to today's `scripted_logits` (a regression test pins this).

### C3. Recording metadata (`fps-recording-v1`, optional field)

```jsonc
"meta": {
  "source": "human" | "bot",          // human = actor 0 is a person
  "auto": true,                        // auto-recorded vs F5
  "client_build": "<git short sha or 'dev'>",
  "opponent": { "policy": "scripted:tagger", "knobs": { }, "model_id": null },
  "map_profile": "standard" | "training",
  "outcome": { "kills": 3, "deaths": 1, "duration_s": 94.2, "ended": "quit" | "limit" | "manual" | "change" | "hidden" },
  "input_device": "mouse" | "gamepad" | "mixed"
}
```

- The replay crate's `Recording` accepts and preserves `meta`. Unknown keys inside `meta` are ignored.
- `format` stays `fps-recording-v1`, because `meta` is optional.

### C4. Env API additions (`arena_env` Python and `EnvConfig`)

```python
env.set_reward_weights({"no_target_shot": -0.01, "explore": 0.002, ...})  # takes effect next decision
env.set_policy(world, actor, "scripted:hesitant", temperature=1.0, *, knobs=None, jitter=0.0, assignment_id=None)  # queue for next start
# config: map = {"profile": "training", "seed": null}, match_seconds, kill_limit (0 = off), explore_cell = 2.0
# take_episodes() stats per episode: per actor kills, deaths, damage_dealt, shots, no_target_shots,
#   cells_explored, policy name, knobs; plus "winner": actor index or -1 (tie on kills)
```

- `RewardWeights` gains `no_target_shot` and `explore`, plus a signed terminal win weight, all 0 in `fragger()`. Weight updates patch only supplied keys.
- `no_target_shot` counts shots fired during a decision period whose **preceding observation** has no opponent pixel. That is opponent flag bit 0 of plane B, the same mask as vision channel 6 in the decoded float input.
- `explore` pays once per **new** cell per life. A cell is `explore_cell` m in x and z, plus a vertical band of 1.5 m so mesas count.

- Freeze D/E names in Phase 0. Use map.pair_mode and map.size_weights (three nonnegative floats with positive sum), reward.win (positive magnitude), and optional integer assignment_id per opponent (0 reserved for configured start). Return episode_id and assignment_id per world on step/reset and in completed stats, plus elapsed_ticks and per-actor base_return and shaping_return. Reuse the initial assignment until a replacement is queued.
- D returns active episode and assignment IDs alongside observations and completed IDs in stats. Episode zero uses configured actors. E queues the next opponent immediately after reset and each auto-reset. The observation accompanying done belongs to the newly active episode. Reward and stats belong to the completed one. Pin active and queued snapshots until released.
- Record effective knobs, temperature, reaction ticks and RNG inputs for every scripted actor in bots, including training files. F and browser parity must restore them. External model commands replay without inference. Preserve every actor's applied commands and the existing assist layout.
- D samples a size band by weights then tries deterministic map seeds until dimensions match (shorter side, bounded retries, report misses). Fixed seeds bypass this. Never alter geometry behind a given level id.

### C5. Trainer checkpoint and flags

- BC (silo F) writes the same checkpoint dict as PPO (`model` state_dict of `Policy`, plus counters).
- `train.py --init <ckpt>` starts PPO from those weights, with a fresh optimizer.
- `train.py --anchor <ckpt>` adds `β·KL(π_θ ‖ π_anchor)` on the policy logits, masked like the PPO loss. `β` has a fade schedule like the shaping weights. Both flags are silo E's.

### C6. Versions

- Silo A sets `MAPGEN_VERSION = "gen_v3"`.
- **Nobody bumps `SIM_VERSION`** in a silo. The integrator bumps it once, to `sim-0.6.0`, at merge, and regenerates fixtures.

---

## 3. Phases

```
Phase 0 (serial, integrator)          Phase 1 (parallel worktrees)                 Phase 2 (serial)      Phase 3 (user + GPU)
commit WIP ─► contract stubs ─► fan out ─┬─ A mapgen v3 ─────────────────────┐
                                         ├─ B scripted brain + presets ──────┤
                                         ├─ C client menus, auto-record ─────┼─► merge A,B,D,C,F,E ─► record human data
                                         ├─ D arena-env profile/pool/shaping ┤   bump sim-0.6.0       ─► BC pretrain
                                         ├─ E trainer pool/league/anchor ────┤   fixtures, smoke run  ─► PPO vs scripted pool
                                         └─ F replay extract + BC trainer ───┘                         ─► PPO league
```

### Phase 0: integrator, serial, before fan-out

1. Commit the current working tree, with the user's OK: model bot, viewer and related docs.
   Record the pre-v3 revision. Inventory recordings and trainer/runs/fragger-20261213-150517 in the original checkout. Preserve all six ONNX/manifest pairs (50 through 300 by 50) and checkpoints outside cleanup paths. Supply C a read-only local copy of exports in its worktree, since ignored files do not follow Git. No model binaries in Git by default.
2. Land the C1–C6 stubs in one commit:
   - `MapProfile` and `generate_profile`, with Training aliased to Standard for now.
   - Thread C1 fields through constructors, JSON readers/writers and tests. Freeze the browser knob method and effective bot metadata schema. Keep IDs truthful until A lands. Use the versioned Git checkout for future playback.
   - `ScriptedPreset` and `ScriptedKnobs`, with every preset routing to classic.
   - `PolicySource::Scripted(_)` and the long names.
   - `Recording.meta` passthrough.
   - Empty `RewardWeights` fields.
   - Extend set_policy without losing existing temperature behavior. Stub new options and reward patches. Provide C4 ID shapes for E.
   - `--init` and `--anchor` parsed but unimplemented, erroring if used.
3. `cargo test --workspace`, `npm run build` in `client/`, and a trainer smoke run must pass.
4. Create one worktree and branch per silo from that commit (`v3/a-mapgen`, `v3/b-scripted`, …).

### Phase 1: silos A–F in parallel

See the handoffs. **File ownership is exclusive.** If a silo needs a change in a file it does not own, it writes the request into its `docs/archive/decisions-v3-<silo>.md` under "Requests to other silos" and codes against the contract.

Each silo's done criteria:
- Run focused checks for changed code. Reserve integrated checks for Phase 2.
- Its handoff checklist is complete.
- Its decisions file is written.
- It has rebased onto the Phase 0 base only, with no merges from other silos.

### Phase 2: integration, serial

Merge order and why:

1. **A** (maps)
2. **B** (brain)
3. **D** (env uses A's profile and B's knobs)
4. **C** (client uses B's names and A's profile)
5. **F** (extractor replays A's maps and uses B's features)
6. **E** (trainer drives D and loads F's checkpoints)

After merging:
- Bump `SIM_VERSION` to `sim-0.6.0`.
- Regenerate `crates/replay` fixtures.
- Fold the `docs/archive/decisions-v3-*.md` files into `DECISIONS.md`.
- Update `rebuild.md` (Level, Policy contract stand-ins, Training environment, Recording contract).
- Keep verification lean. Run workspace tests and client build once at integration. Play a short Fragger match and replay one new auto-save. Extract it, run a short BC update and initialize PPO. Exercise one queued frozen opponent in a short league run with an early snapshot. Check a saved training episode in the viewer. Use a human recording over 20 seconds, single-file smoke mode and small overrides, no tournament or long benchmark gate.

### Phase 3: user-driven runbook

1. Play about 2–4 hours across presets and both profiles (auto-recorded). F randomly mirrors training chunks. Keep raw files and exclude inactive or invalid data.
2. `uv run fps-extract recordings/ data/human/`, then `uv run fps-bc --data data/human --out runs/bc-...`. Watch held-out NLL and look-bin accuracy.
3. Export the BC policy and play against it in the browser. It should already move with intent.
4. `train.py configs/pool.toml --init bc.pt --anchor bc.pt`: PPO on the training profile against jittered presets, with shaping and anchor fading out.
5. `train.py configs/league.toml --promote <pool-run>`: add frozen snapshots and track Elo, using the presets as fixed-rating anchors.
6. Compare checkpoints with `eval.py`, a round robin that produces an Elo table and per-preset win rates.

---

## 4. Ownership matrix (who may edit what)

| Path | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| `crates/sim/src/mapgen*.rs`, `level.rs` | ✎ | | | | | |
| `crates/sim/src/world.rs` (spawn/respawn only) | ✎ | | | | | |
| `crates/sim/src/bot/*` | | ✎ | | | | |
| `crates/sim/src/lib.rs` (module lines only) | ✎ | ✎ | | | | |
| `crates/browser/src/lib.rs` | ✎ map spec | ✎ `bot_set_knobs` | | | | |
| `client/**` | | | ✎ | | | |
| `crates/arena-env/**` | | | | ✎ | | |
| `crates/replay/**` | | | | | | ✎ |
| `trainer/fps_trainer/{train,config,export}.py`, `league.py`, `eval.py`, `configs/*` | | | | | ✎ | |
| `trainer/fps_trainer/{dataset,bc}.py`, `trainer/pyproject.toml` (scripts only) | | | | | | ✎ |
| `trainer/fps_trainer/model.py` | | | | | read | read |
| `DECISIONS.md`, `rebuild.md`, `SIM_VERSION` | integrator only | | | | | |

Additional ownership overrides: A owns sim map tests and procedural-map-plan.md. B owns sim bot tests. C owns browser.md and client/tests/parity.mjs. E owns trainer/README.md including imitation instructions supplied by F. F owns the extraction CLI wrapper. Integrator owns shared lockfiles, cross-crate constructor migrations and any public sim exports beyond module lines. Keep A/B diagnostics in their own tests.

Shared files with two editors (`lib.rs` module lines, `browser/src/lib.rs`) get small, separate hunks. The integrator resolves them.

---

## 5. Risks and open points

- **Walk-grid validation on 35° ramps.** The validator's `walk_rise` (0.3 m per cell) will reject 35° slopes, because the rise per cell exceeds it. Silo A must classify ramp cells by surface angle (under 46°) instead.
- **Elevated sightlines.** Mesas and bridges create long sightlines that the eye-height lane check doesn't see. Silo A adds a check that fraction-limits sightlines from elevated cells.
- **Human data drift.** BC data is tied to the observation format (v4) and the sim version. Keep the raw recordings, which can be re-extracted while the sim replays them, plus the extracted shards. Start serious recording only **after Phase 2**, so the data is on gen_v3 maps and the final presets.
- **Overcorrector and camper are stateful.** Today's `scripted_logits` is a pure function. Silo B introduces a `ScriptedBrain` state per bot. It must reset on respawn and on `set_policy`, and it is seeded from the bot's own stream, so runs stay deterministic.
- **League cost.** Frozen opponents double inference per step. E batches all frozen slots per snapshot and caps the active snapshots per iteration (default 4).
- **Anchor vs emergence.** The KL anchor biases toward human style. Its weight fades to 0 by default, so late behaviour is driven by the permanent reward.
- **Respawn proximity.** On generated maps flip away from a previous spawn within 2 m horizontally of a living opponent. A defines fallback. Playground stays fixed.
- **Resource budget.** Target RTX 5080, Ryzen 9 and 32 GB DDR5. Start with 32 worlds, increase toward 96 if memory and throughput allow. Stream shards and bound batches. Report simulated seconds per wall second per world and aggregate separately. Use actual ticks including early finishes. No speed guarantee.

## 6. Process notes (added 2026-12-14 from `report-v3-silo-review.md`)

1. Codex in linked git worktrees on Windows can't write the index, even with `--add-dir <repo>\.git`: the orchestrator commits, or use full clones.
2. `uv` and the venv Python are blocked in the Codex sandbox: pre-build the venv and have the orchestrator rerun every Python check.
3. Run the tests of every crate that depends on the files you change (silo A broke a `sim` bot test it never ran).
4. Before fan-out, check the Phase 0 stubs against every "uses stream X / field Y" sentence in the handoffs (`StreamKind::Spawn` was missed).
