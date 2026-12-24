//! An isolated simulation instance: level, pawns, tuning, seeded streams and
//! its own clock. `step` advances exactly one 60 Hz tick.

use crate::collide::{PawnCollider, Scene};
use crate::geom::{ray_capsule, ray_obb, ray_sphere};
use crate::input::{InputState, INPUT_FLOATS};
#[cfg(feature = "feel-tests")]
pub mod feel;
#[path = "scenario.rs"]
pub mod scenario;
use crate::level::{Level, MapSpec, ScriptMode, SpawnPoint};
use crate::mapgen::{visible, PairMode};
use crate::math::{cos, deg_to_rad, exp, lerp, move_toward, sin, tan, Vec3, TAU};
use crate::pawn::{Controller, Pawn, PawnKind, Scripted};
use crate::pickup::{Pickup, PickupKind};
use crate::rng::{Rng, StreamKind};
use crate::tuning::Tuning;

pub const TICK_RATE: u32 = 60;
pub const DT: f64 = 1.0 / TICK_RATE as f64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventKind {
    Jumped,
    Landed {
        impact_speed: f64,
    },
    SlideStarted,
    /// The actor began a vault, mantle or climb.
    TraversalStarted {
        kind: crate::traversal::TraversalKind,
    },
    /// The actor took damage. `from` is where it came from (the shooter's
    /// eye for a shot), None for damage with no position (harness, self-damage).
    Damaged {
        amount: f64,
        source: Option<u32>,
        from: Option<Vec3>,
    },
    Died {
        killer: Option<u32>,
    },
    Respawned,
    /// A shot from `from` ending at `to`; `normal` is zero on a miss.
    Fired {
        from: Vec3,
        to: Vec3,
        normal: Vec3,
        hit_world: bool,
    },
    /// The actor's shot hit `victim`.
    Hit {
        victim: u32,
        damage: f64,
        headshot: bool,
        killed: bool,
    },
    DryFire,
    ReloadStarted,
    ReloadFinished,
    /// The actor collected pickup `pickup`.
    PickedUp {
        pickup: u32,
        kind: PickupKind,
    },
    /// Pickup `pickup` reappeared (actor is unused, 0).
    PickupRespawned {
        pickup: u32,
    },
    /// The actor made a sound at `at` (bot hearing). Gunshots come with every
    /// `Fired`; footsteps from walking and sprinting on the floor.
    Sound {
        kind: SoundKind,
        at: Vec3,
    },
}

/// Sounds other pawns can hear. Crouching, crouch-sprinting, sliding, jumps
/// and landings are silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SoundKind {
    Gunshot = 0,
    SprintStep = 1,
    WalkStep = 2,
}

impl SoundKind {
    /// Hearing loudness at the source and its reference distance (m):
    /// a listener at distance d hears `base / (1 + (d / ref)^2)`.
    pub fn loudness(self) -> (f64, f64) {
        match self {
            SoundKind::Gunshot => (1.0, 30.0),
            SoundKind::SprintStep => (0.5, 8.0),
            SoundKind::WalkStep => (0.25, 4.0),
        }
    }
}

/// Ticks between footsteps while sprinting and walking.
pub const SPRINT_STEP_TICKS: u64 = 18;
pub const WALK_STEP_TICKS: u64 = 27;
/// Slower than this (m/s, horizontal) makes no footsteps.
pub const FOOTSTEP_MIN_SPEED: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub actor: u32,
    pub kind: EventKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TuningChange {
    pub tick: u64,
    pub name: &'static str,
    pub value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerSpec {
    External,
    Scripted(ScriptMode),
}

impl ControllerSpec {
    /// Wire name: `external`, `static`, `strafe`, `strafe_crouch`, `strafe_jump`.
    pub fn name(self) -> &'static str {
        match self {
            ControllerSpec::External => "external",
            ControllerSpec::Scripted(ScriptMode::Static) => "static",
            ControllerSpec::Scripted(ScriptMode::Strafe) => "strafe",
            ControllerSpec::Scripted(ScriptMode::StrafeCrouch) => "strafe_crouch",
            ControllerSpec::Scripted(ScriptMode::StrafeJump) => "strafe_jump",
            ControllerSpec::Scripted(ScriptMode::Random) => "random_dummy",
        }
    }

    pub fn from_name(name: &str) -> Option<ControllerSpec> {
        Some(match name {
            "external" => ControllerSpec::External,
            "random_dummy" => ControllerSpec::Scripted(ScriptMode::Random),
            "static" => ControllerSpec::Scripted(ScriptMode::Static),
            "strafe" => ControllerSpec::Scripted(ScriptMode::Strafe),
            "strafe_crouch" => ControllerSpec::Scripted(ScriptMode::StrafeCrouch),
            "strafe_jump" => ControllerSpec::Scripted(ScriptMode::StrafeJump),
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct WorldConfig {
    pub seed: u64,
    pub tuning: Tuning,
    /// Add the player (actor 0, external) and the level's other actors: the
    /// five scripted dummies on the arena, the opponent (actor 1) on a
    /// generated map.
    pub populate: bool,
    /// Which level to build. Independent of `seed`: the same map can be
    /// replayed with other gameplay randomness and vice versa.
    pub map: MapSpec,
    /// Controller of the opponent slot (actor 1) on generated maps.
    /// `External` lets a bot (`crate::bot`) or a replay drive it.
    pub opponent: ControllerSpec,
}

impl Default for WorldConfig {
    fn default() -> Self {
        WorldConfig {
            seed: 1,
            tuning: Tuning::default(),
            populate: true,
            map: MapSpec::Arena,
            opponent: opponent_controller(),
        }
    }
}

/// Default controller of the opponent slot (actor 1) on generated maps: a
/// scripted strafing dummy. `WorldConfig::opponent` overrides it.
pub fn opponent_controller() -> ControllerSpec {
    ControllerSpec::Scripted(ScriptMode::Strafe)
}

/// A saved world. Restoring it reproduces every later tick exactly.
#[derive(Clone, Debug)]
pub struct Snapshot(World);

impl Snapshot {
    pub fn tick(&self) -> u64 {
        self.0.tick
    }
}

#[derive(Clone, Debug)]
pub struct World {
    tick: u64,
    seed: u64,
    tuning: Tuning,
    tuning_log: Vec<TuningChange>,
    map: MapSpec,
    level: Level,
    pawns: Vec<Pawn>,
    pickups: Vec<Pickup>,
    events: Vec<Event>,
    applied: Vec<InputState>,
    /// When set, every actor (scripted ones included) takes the external command.
    replay_override: bool,
    task: Option<scenario::Task>,
    beacon: Option<crate::level::Obb>,
    scratch: Vec<PawnCollider>,
}

impl World {
    /// Build a world. Panics if the level's spawn layout is invalid; use
    /// [`World::try_new`] to get that as an error.
    pub fn new(config: WorldConfig) -> World {
        World::try_new(config).unwrap_or_else(|e| panic!("invalid level: {e}"))
    }

    /// Build a world, or report an invalid generated spawn layout.
    pub fn try_new(config: WorldConfig) -> Result<World, String> {
        let level = Level::from_spec(&config.map);
        level.check_spawns()?;
        let pickups = level
            .pickup_spawns
            .iter()
            .enumerate()
            .map(|(i, &s)| Pickup::new(i as u32, s))
            .collect();
        let mut w = World {
            tick: 0,
            seed: config.seed,
            tuning: config.tuning,
            tuning_log: Vec::new(),
            map: config.map,
            level,
            pawns: Vec::new(),
            pickups,
            events: Vec::new(),
            applied: Vec::new(),
            replay_override: false,
            task: None,
            beacon: None,
            scratch: Vec::new(),
        };
        if config.populate {
            let starts = w.spawn_pair();
            let sp = starts.map_or(w.level.player_spawn, |p| p[0]);
            w.add_pawn(PawnKind::Player, ControllerSpec::External, sp.pos, sp.yaw);
            if let Some([_, op]) = starts {
                // Actor 1: the opponent slot, on the other side's spawn.
                w.add_pawn(PawnKind::Dummy, config.opponent, op.pos, op.yaw);
            }
            for (sp, mode) in w.level.dummy_spawns.clone() {
                w.add_pawn(
                    PawnKind::Dummy,
                    ControllerSpec::Scripted(mode),
                    sp.pos,
                    sp.yaw,
                );
            }
        }
        Ok(w)
    }

    /// Add a pawn; returns its actor ID (its index in stable order).
    pub fn add_pawn(
        &mut self,
        kind: PawnKind,
        controller: ControllerSpec,
        pos: Vec3,
        yaw: f64,
    ) -> u32 {
        let id = self.pawns.len() as u32;
        let controller = match controller {
            ControllerSpec::External => Controller::External,
            ControllerSpec::Scripted(mode) => Controller::Scripted(Scripted::new(
                mode,
                Rng::stream(self.seed, StreamKind::Script, id),
            )),
        };
        let weapon_rng = Rng::stream(self.seed, StreamKind::Weapon, id);
        self.pawns.push(Pawn::new(
            id,
            kind,
            controller,
            pos,
            yaw,
            &self.tuning,
            weapon_rng,
        ));
        self.applied.push(InputState::default());
        id
    }

    // ------------------------------------------------------------ accessors

    pub fn tick(&self) -> u64 {
        self.tick
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn level(&self) -> &Level {
        &self.level
    }
    /// The spec the level was built from.
    pub fn map_spec(&self) -> MapSpec {
        self.map
    }
    pub fn pawns(&self) -> &[Pawn] {
        &self.pawns
    }
    pub fn pawn(&self, actor: u32) -> &Pawn {
        &self.pawns[actor as usize]
    }
    pub fn pickups(&self) -> &[Pickup] {
        &self.pickups
    }
    /// Events produced by the last `step`.
    pub fn events(&self) -> &[Event] {
        &self.events
    }
    /// Validated input each actor used on the last tick (before dead masking),
    /// so a replay of these commands reproduces the run.
    pub fn applied_inputs(&self) -> &[InputState] {
        &self.applied
    }
    pub fn tuning(&self) -> &Tuning {
        &self.tuning
    }
    pub fn tuning_log(&self) -> &[TuningChange] {
        &self.tuning_log
    }
    pub fn set_replay_override(&mut self, on: bool) {
        self.replay_override = on;
    }

    /// Change one tuning value (clamped). Logged with the next tick number.
    pub fn set_tuning(&mut self, name: &str, value: f64) -> Option<f64> {
        let meta = Tuning::meta(name)?;
        let v = self.tuning.set(name, value)?;
        self.tuning_log.push(TuningChange {
            tick: self.tick,
            name: meta.name,
            value: v,
        });
        Some(v)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot(self.clone())
    }
    pub fn restore(&mut self, s: &Snapshot) {
        *self = s.0.clone();
    }

    // ------------------------------------------------------------ debug / harness

    /// Teleport a pawn (developer tools and trace harness).
    pub fn set_pawn_position(&mut self, actor: u32, pos: Vec3) {
        self.pawns[actor as usize].body.position = pos;
    }

    /// Damage outside a tick (self-damage key, harness). Counts as the last tick.
    pub fn apply_damage(&mut self, actor: u32, amount: f64, source: Option<u32>) -> bool {
        let tick = self.tick.saturating_sub(1);
        let mut ev = Vec::new();
        let killed = damage(
            &mut self.pawns[actor as usize],
            amount,
            source,
            None,
            tick,
            &self.tuning,
            &mut ev,
        );
        self.events.extend(ev);
        killed
    }

    // The `Spawn` stream, keyed by tick so snapshots need no extra mutable
    // RNG state. Draws are identical to the earlier local derivation.
    fn spawn_index(&self, n: usize) -> usize {
        let state = Rng::stream(self.seed, StreamKind::Spawn, 0).state();
        let draw =
            Rng::from_state(state.wrapping_add(self.tick.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .next_u64();
        (draw % n as u64) as usize
    }

    fn spawn_pair(&self) -> Option<[SpawnPoint; 2]> {
        let MapSpec::Generated {
            player_side,
            pair_mode,
            ..
        } = self.map
        else {
            return None;
        };
        let mut pairs = self
            .level
            .spawn_pairs
            .iter()
            .copied()
            .filter(|&(i, j)| pair_mode == PairMode::Any || i ^ 1 == j);
        let index = self.spawn_index(pairs.clone().count());
        let (a, b) = pairs.nth(index)?;
        let c = &self.level.spawn_candidates;
        let pair = [c[a as usize], c[b as usize]];
        Some([pair[player_side.index()], pair[player_side.other().index()]])
    }

    fn prepare_respawns(&mut self, manual: bool) {
        if self.task.is_some() || self.level.symmetry.is_none() || self.pawns.len() != 2 {
            return;
        }
        let due = |p: &Pawn| p.dead && (manual || p.respawn_tick.is_some_and(|t| t <= self.tick));
        let index = match (due(&self.pawns[0]), due(&self.pawns[1])) {
            (true, true) => {
                let pair = self.spawn_pair().unwrap();
                for (pawn, start) in self.pawns.iter_mut().zip(pair) {
                    pawn.spawn_pos = start.pos;
                    pawn.spawn_yaw = start.yaw;
                }
                return;
            }
            (true, false) => 0,
            (false, true) => 1,
            _ => return,
        };
        // Hidden-first (DECISIONS, respawn): the mirror of the last spawn if
        // the living opponent can't see it, else a hidden candidate from the
        // Spawn stream, else the farthest clear candidate. With no living
        // opponent the last spawn is kept.
        let other = &self.pawns[1 - index];
        if other.dead {
            return;
        }
        let enemy = other.position();
        let distance = |v: Vec3| (v - enemy).horizontal().length();
        let last = self.pawns[index].spawn_pos;
        let c = &self.level.spawn_candidates;
        let clear = |s: &SpawnPoint| distance(s.pos) > 2.0 * crate::pawn::RADIUS;
        let hidden =
            |s: &SpawnPoint| clear(s) && !visible(&self.level.boxes, s.pos, enemy, &self.tuning);
        let mirror = c.iter().position(|s| s.pos == last).map(|i| c[i ^ 1]);
        let chosen = mirror.filter(hidden).unwrap_or_else(|| {
            let options: Vec<_> = c.iter().copied().filter(hidden).collect();
            if !options.is_empty() {
                return options[self.spawn_index(options.len())];
            }
            *c.iter()
                .filter(|s| clear(s))
                .max_by(|a, b| distance(a.pos).total_cmp(&distance(b.pos)))
                .expect("validated spawn layout has a clear candidate")
        });
        self.pawns[index].spawn_pos = chosen.pos;
        self.pawns[index].spawn_yaw = chosen.yaw;
    }

    /// Respawn every dead pawn now (dev panel "respawn dummies").
    pub fn respawn_all(&mut self) {
        self.prepare_respawns(true);
        for p in self.pawns.iter_mut().filter(|p| p.dead) {
            p.respawn(&self.tuning);
            self.events.push(Event {
                actor: p.id,
                kind: EventKind::Respawned,
            });
        }
    }

    // ------------------------------------------------------------ tick

    /// Advance one tick. `commands` holds ten floats per actor in ID order (or
    /// is empty for all-neutral); `assist` optionally holds two look-assist
    /// floats per actor. Scripted actors ignore their slot unless the replay
    /// override is on. Returns the number of the tick just simulated.
    pub fn step(&mut self, commands: &[f32], assist: &[f32]) -> u64 {
        let n = self.pawns.len();
        assert!(
            commands.is_empty() || commands.len() == n * INPUT_FLOATS,
            "commands must hold {} floats",
            n * INPUT_FLOATS
        );
        assert!(
            assist.is_empty() || assist.len() == n * 2,
            "assist must hold {} floats",
            n * 2
        );
        let tick = self.tick;
        self.events.clear();

        // Timers that fire between physics ticks.
        self.prepare_respawns(false);
        for p in self.pawns.iter_mut() {
            if p.dead && p.respawn_tick.is_some_and(|t| t <= tick) {
                p.respawn(&self.tuning);
                self.events.push(Event {
                    actor: p.id,
                    kind: EventKind::Respawned,
                });
            }
            p.regenerate(&self.tuning, DT);
        }
        for k in self.pickups.iter_mut() {
            if !k.active && k.respawn_tick.is_some_and(|t| t <= tick) {
                k.active = true;
                k.respawn_tick = None;
                self.events.push(Event {
                    actor: 0,
                    kind: EventKind::PickupRespawned { pickup: k.id },
                });
            }
        }

        for i in 0..n {
            let mut external = if commands.is_empty() {
                InputState::default()
            } else {
                InputState::from_array(&commands[i * INPUT_FLOATS..(i + 1) * INPUT_FLOATS])
            };
            if !assist.is_empty() {
                external = external.with_assist(assist[i * 2], assist[i * 2 + 1]);
            }
            if i == 1 {
                if let Some(cmd) = self
                    .task
                    .as_mut()
                    .and_then(|t| t.route_input(tick, &self.pawns[1], &self.pawns[0]))
                {
                    if !self.replay_override {
                        external = cmd;
                    }
                }
            }
            let on_floor = self.pawns[i].is_on_floor();
            let input = match &mut self.pawns[i].controller {
                // Scripted output goes through the ten-float wire format so the
                // recorded command reproduces it exactly.
                Controller::Scripted(s) if !self.replay_override => {
                    InputState::from_array(&s.sample(on_floor, &self.tuning, DT).to_array())
                }
                _ => external,
            };
            self.applied[i] = input;

            {
                let p = &mut self.pawns[i];
                p.prev_position = p.body.position;
                p.prev_yaw = p.yaw;
                p.prev_pitch = p.pitch;
            }

            self.scratch.clear();
            for (j, o) in self.pawns.iter().enumerate() {
                if j != i && !o.dead {
                    self.scratch.push(PawnCollider {
                        actor: o.id,
                        feet: o.body.position,
                        shape: o.body.shape,
                    });
                }
            }
            let scene = Scene {
                boxes: &self.level.boxes,
                pawns: &self.scratch,
            };
            self.pawns[i].physics_process(input, &scene, &self.tuning, DT, &mut self.events);
            self.weapon_process(i, tick);
            self.pickup_process(i, tick);
            self.footstep_process(i, tick);
        }

        if let Some(mut task) = self.task.take() {
            task.advance(self);
            self.task = Some(task);
        }
        self.tick += 1;
        tick
    }

    fn weapon_process(&mut self, i: usize, tick: u64) {
        let t = &self.tuning;
        let p = &mut self.pawns[i];
        let s = p.current_input;
        if p.dead {
            p.weapon.ads_amount = 0.0;
            p.is_ads = false;
            p.is_firing = false;
            return;
        }
        let id = p.id;

        let want_ads = s.ads && !p.is_sliding && !p.is_traversing();
        p.weapon.ads_amount = move_toward(
            p.weapon.ads_amount,
            if want_ads { 1.0 } else { 0.0 },
            DT / t.ads_time.max(0.01),
        );
        p.is_ads = want_ads;

        let reload_edge = s.reload && !p.prev_input.reload;
        if p.weapon.reloading {
            p.weapon.reload_t -= DT;
            if p.weapon.reload_t <= 0.0 {
                p.weapon.finish_reload(t);
                self.events.push(Event {
                    actor: id,
                    kind: EventKind::ReloadFinished,
                });
            }
        } else if reload_edge && p.weapon.mag < t.mag_size as i32 && p.weapon.reserve > 0 {
            p.weapon.start_reload(t);
            self.events.push(Event {
                actor: id,
                kind: EventKind::ReloadStarted,
            });
        }

        p.is_firing = s.fire && !p.weapon.reloading && p.weapon.mag > 0 && !p.is_traversing();
        let interval = 60.0 / t.fire_rate_rpm.max(1.0);
        p.weapon.cooldown -= DT;
        let mut fired = false;
        if s.fire && !p.weapon.reloading && !p.is_sprinting && !p.is_sliding && !p.is_traversing() {
            if p.weapon.mag <= 0 {
                if !p.prev_input.fire {
                    self.events.push(Event {
                        actor: id,
                        kind: EventKind::DryFire,
                    });
                    if p.weapon.reserve > 0 {
                        p.weapon.start_reload(t);
                        self.events.push(Event {
                            actor: id,
                            kind: EventKind::ReloadStarted,
                        });
                    }
                }
            } else {
                while self.pawns[i].weapon.cooldown <= 0.0 && self.pawns[i].weapon.mag > 0 {
                    self.shoot(i, tick);
                    fired = true;
                    self.pawns[i].weapon.cooldown += interval;
                }
            }
        }
        let t = &self.tuning;
        let p = &mut self.pawns[i];
        if p.weapon.cooldown < 0.0 {
            p.weapon.cooldown = 0.0;
        }
        if !fired {
            p.weapon.bloom = move_toward(p.weapon.bloom, 0.0, t.bloom_recovery * DT);
        }
        let k = 1.0 - exp(-t.recoil_recovery * DT);
        p.recoil = (lerp(p.recoil.0, 0.0, k), lerp(p.recoil.1, 0.0, k));
    }

    /// Collect any active pickup pawn `i` touches. Ammo is only taken when it
    /// would add something (reserve below full), so a full pawn leaves it.
    fn pickup_process(&mut self, i: usize, tick: u64) {
        let t = &self.tuning;
        let p = &mut self.pawns[i];
        if p.dead {
            return;
        }
        for k in self.pickups.iter_mut().filter(|k| k.active) {
            if !k.touches(p.body.position, p.body.shape.radius, p.height()) {
                continue;
            }
            match k.kind {
                PickupKind::Ammo => {
                    let full = t.reserve_ammo as i32;
                    if p.weapon.reserve >= full {
                        continue;
                    }
                    p.weapon.reserve = full;
                }
            }
            k.active = false;
            let ticks = (t.ammo_pickup_respawn / DT).round() as u64;
            k.respawn_tick = Some(tick + ticks.max(1));
            self.events.push(Event {
                actor: p.id,
                kind: EventKind::PickedUp {
                    pickup: k.id,
                    kind: k.kind,
                },
            });
        }
    }

    /// Footsteps are a pure function of the tick and the pawn's state (no
    /// stored phase), so they leave the state hash unchanged. Each actor is
    /// offset so pawns don't step in unison.
    fn footstep_process(&mut self, i: usize, tick: u64) {
        let p = &self.pawns[i];
        if p.dead
            || !p.is_on_floor()
            || p.is_traversing()
            || p.is_sliding
            || p.crouch_amount > 0.5
            || p.horizontal_speed() <= FOOTSTEP_MIN_SPEED
        {
            return;
        }
        let (kind, period) = if p.is_sprinting {
            (SoundKind::SprintStep, SPRINT_STEP_TICKS)
        } else {
            (SoundKind::WalkStep, WALK_STEP_TICKS)
        };
        if (tick + 7 * p.id as u64).is_multiple_of(period) {
            self.events.push(Event {
                actor: p.id,
                kind: EventKind::Sound {
                    kind,
                    at: p.position(),
                },
            });
        }
    }

    /// Closest active pickup box along a ray (sensor only; pickups never stop
    /// shots). Returns distance, normal and pickup index.
    pub fn raycast_pickups(&self, from: Vec3, dir: Vec3, max_t: f64) -> Option<(f64, Vec3, usize)> {
        let mut best: Option<(f64, Vec3, usize)> = None;
        for (i, k) in self.pickups.iter().enumerate() {
            if !k.active {
                continue;
            }
            if let Some(h) = ray_obb(from, dir, max_t, &k.obb()) {
                if best.is_none_or(|b| h.t < b.0) {
                    best = Some((h.t, h.normal, i));
                }
            }
        }
        best
    }

    fn shoot(&mut self, i: usize, tick: u64) {
        let t = self.tuning.clone();
        let (from, dir, id) = {
            let p = &mut self.pawns[i];
            p.weapon.mag -= 1;
            p.weapon.shots_fired += 1;
            let spread = p.weapon.spread(&t, p.horizontal_speed(), p.is_on_floor());
            let spread_rad = deg_to_rad(spread) * 0.5;
            let r = p.weapon.rng.randf().sqrt() * tan(spread_rad);
            let a = p.weapon.rng.randf() * TAU;
            let dir = p
                .aim_dir(Vec3::new(cos(a) * r, sin(a) * r, -1.0))
                .normalized();
            (p.eye_position(), dir, p.id)
        };
        let range = t.range;
        let hit = self.raycast(from, dir, range, Some(i));
        let (end, normal, hit_world) = match hit {
            Some(RayResult {
                t: d,
                normal,
                target: RayTarget::World(_),
            }) => (from + dir * d, normal, true),
            Some(RayResult {
                t: d,
                normal,
                target: RayTarget::Pawn { actor, head },
            }) => {
                let victim = &mut self.pawns[actor as usize];
                if !victim.dead {
                    let dmg = t.damage * if head { t.headshot_mult } else { 1.0 };
                    let killed = damage(
                        victim,
                        dmg,
                        Some(id),
                        Some(from),
                        tick,
                        &t,
                        &mut self.events,
                    );
                    self.events.push(Event {
                        actor: id,
                        kind: EventKind::Hit {
                            victim: actor,
                            damage: dmg,
                            headshot: head,
                            killed,
                        },
                    });
                }
                (from + dir * d, normal, false)
            }
            None => (from + dir * range, Vec3::ZERO, false),
        };
        self.events.push(Event {
            actor: id,
            kind: EventKind::Fired {
                from,
                to: end,
                normal,
                hit_world,
            },
        });
        self.events.push(Event {
            actor: id,
            kind: EventKind::Sound {
                kind: SoundKind::Gunshot,
                at: from,
            },
        });

        let p = &mut self.pawns[i];
        p.weapon.bloom = (p.weapon.bloom + t.bloom_per_shot).min(t.bloom_max);
        let mult = lerp(1.0, t.ads_recoil_mult, p.weapon.ads_amount);
        let kick = (
            p.weapon.rng.randf_range(-1.0, 1.0) * t.recoil_yaw * mult,
            t.recoil_pitch * mult,
        );
        let ret = t.recoil_return_fraction;
        p.recoil.0 += kick.0 * ret;
        p.recoil.1 += kick.1 * ret;
        p.apply_look_deg(kick.0 * (1.0 - ret), kick.1 * (1.0 - ret));
    }

    /// True when no level box blocks the segment `from`-`to`.
    pub fn line_of_sight(&self, from: Vec3, to: Vec3) -> bool {
        let d = to - from;
        let len = d.length();
        if len <= 0.0 {
            return true;
        }
        let dir = d / len;
        !self
            .level
            .boxes
            .iter()
            .any(|b| ray_obb(from, dir, len, b).is_some())
    }

    /// Level boxes ordered for many rays from one origin (the vision
    /// sensor's eye): see [`World::raycast_from`].
    pub fn ray_origin(&self, from: Vec3) -> RayOrigin {
        let mut order: Vec<OrderedBox> = self
            .level
            .boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                // Bounding sphere, slightly inflated so the culling below is
                // conservative under rounding.
                let r = b.half.length() + CULL_MARGIN;
                let c = b.center;
                OrderedBox {
                    near: (c - from).length() - r - CULL_MARGIN,
                    index: i,
                    center: c,
                    radius: r,
                }
            })
            .collect();
        order.sort_by(|a, b| a.near.total_cmp(&b.near).then(a.index.cmp(&b.index)));
        RayOrigin { from, order }
    }

    /// Exactly [`World::raycast`] from `origin.from` with a unit `dir`, but
    /// faster for many rays: boxes are visited nearest-first and skipped when
    /// their bounding sphere misses the ray or cannot be nearer than the best
    /// hit. Ties keep the lowest box index, as the level-order scan does, so
    /// the result is bit-identical.
    pub fn raycast_from(
        &self,
        origin: &RayOrigin,
        dir: Vec3,
        max_t: f64,
        exclude: Option<usize>,
    ) -> Option<RayResult> {
        let from = origin.from;
        let mut best: Option<(RayResult, usize)> = None;
        for ob in &origin.order {
            if ob.near > max_t || best.is_some_and(|(b, _)| ob.near > b.t) {
                break;
            }
            let oc = ob.center - from;
            let tca = oc.dot(dir);
            if tca + ob.radius < 0.0 || oc.dot(oc) - tca * tca > ob.radius * ob.radius + CULL_MARGIN
            {
                continue;
            }
            let b = &self.level.boxes[ob.index];
            if let Some(h) = ray_obb(from, dir, max_t, b) {
                if best.is_none_or(|(r, i)| h.t < r.t || (h.t == r.t && ob.index < i)) {
                    best = Some((
                        RayResult {
                            t: h.t,
                            normal: h.normal,
                            target: RayTarget::World(b.id),
                        },
                        ob.index,
                    ));
                }
            }
        }
        self.raycast_pawns(from, dir, max_t, exclude, best.map(|b| b.0))
    }

    /// Closest hit against level boxes and live pawns' hitboxes (never
    /// movement capsules). `exclude` skips one pawn (the shooter).
    pub fn raycast(
        &self,
        from: Vec3,
        dir: Vec3,
        max_t: f64,
        exclude: Option<usize>,
    ) -> Option<RayResult> {
        let mut best: Option<RayResult> = None;
        let mut consider = |r: RayResult| {
            if best.is_none_or(|b| r.t < b.t) {
                best = Some(r);
            }
        };
        for b in &self.level.boxes {
            if let Some(h) = ray_obb(from, dir, max_t, b) {
                consider(RayResult {
                    t: h.t,
                    normal: h.normal,
                    target: RayTarget::World(b.id),
                });
            }
        }
        self.raycast_pawns(from, dir, max_t, exclude, best)
    }

    /// The pawn part of a raycast: live pawns' hitboxes nearer than `best`.
    fn raycast_pawns(
        &self,
        from: Vec3,
        dir: Vec3,
        max_t: f64,
        exclude: Option<usize>,
        mut best: Option<RayResult>,
    ) -> Option<RayResult> {
        let mut consider = |r: RayResult| {
            if best.is_none_or(|b| r.t < b.t) {
                best = Some(r);
            }
        };
        for (j, p) in self.pawns.iter().enumerate() {
            if Some(j) == exclude || p.dead {
                continue;
            }
            let ((a, b, r), (c, hr)) = p.hitboxes();
            if let Some(h) = ray_capsule(from, dir, max_t, a, b, r) {
                consider(RayResult {
                    t: h.t,
                    normal: h.normal,
                    target: RayTarget::Pawn {
                        actor: p.id,
                        head: false,
                    },
                });
            }
            if let Some(h) = ray_sphere(from, dir, max_t, c, hr) {
                consider(RayResult {
                    t: h.t,
                    normal: h.normal,
                    target: RayTarget::Pawn {
                        actor: p.id,
                        head: true,
                    },
                });
            }
        }
        best
    }

    // ------------------------------------------------------------ hashing

    /// Hash of every piece of simulation state: tick, configuration, tuning,
    /// pawns (pose, physics, timers, latches, previous inputs, health,
    /// lifetimes), weapons, controllers and random stream state.
    pub fn state_hash(&self) -> u64 {
        let mut h = StateHasher::new();
        h.u(self.tick);
        h.u(self.seed);
        h.b(self.replay_override);
        for v in self.tuning.values() {
            h.f(v);
        }
        h.u(self.tuning_log.len() as u64);
        for c in &self.tuning_log {
            h.u(c.tick);
            h.bytes(c.name.as_bytes());
            h.f(c.value);
        }
        h.bytes(self.level.id.as_bytes());
        if let Some(task) = &self.task {
            task.hash(&mut h);
            if let Some(b) = self.beacon() {
                h.v(b.center);
            }
        }
        h.u(self.level.boxes.len() as u64);
        h.u(self.pawns.len() as u64);
        for p in &self.pawns {
            hash_pawn(&mut h, p);
        }
        h.u(self.pickups.len() as u64);
        for k in &self.pickups {
            h.u(k.id as u64);
            h.u(k.kind as u64);
            h.v(k.base);
            h.b(k.active);
            h.u(k.respawn_tick.unwrap_or(u64::MAX));
        }
        h.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RayTarget {
    World(u32),
    Pawn { actor: u32, head: bool },
}

/// Absolute slack (metres) that keeps ray culling conservative.
const CULL_MARGIN: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
struct OrderedBox {
    /// Lower bound of any hit distance on the box from the origin.
    near: f64,
    index: usize,
    center: Vec3,
    radius: f64,
}

/// Level boxes sorted nearest-first from one ray origin
/// (`World::ray_origin`).
#[derive(Clone, Debug)]
pub struct RayOrigin {
    from: Vec3,
    order: Vec<OrderedBox>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayResult {
    pub t: f64,
    pub normal: Vec3,
    pub target: RayTarget,
}

fn damage(
    p: &mut Pawn,
    amount: f64,
    source: Option<u32>,
    from: Option<Vec3>,
    tick: u64,
    t: &Tuning,
    events: &mut Vec<Event>,
) -> bool {
    if p.dead || p.health <= 0.0 || amount <= 0.0 {
        return false;
    }
    p.health = (p.health - amount).max(0.0);
    p.damage_taken += amount;
    p.undamaged_ticks = 0;
    events.push(Event {
        actor: p.id,
        kind: EventKind::Damaged {
            amount,
            source,
            from,
        },
    });
    if p.health <= 0.0 {
        p.die(tick, t, DT);
        events.push(Event {
            actor: p.id,
            kind: EventKind::Died { killer: source },
        });
        return true;
    }
    false
}

struct StateHasher(u64);

impl StateHasher {
    fn new() -> Self {
        StateHasher(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn u(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f(&mut self, v: f64) {
        self.u(v.to_bits());
    }
    fn b(&mut self, v: bool) {
        self.bytes(&[v as u8]);
    }
    fn v(&mut self, v: Vec3) {
        self.f(v.x);
        self.f(v.y);
        self.f(v.z);
    }
    fn input(&mut self, s: &InputState) {
        for v in [
            s.move_x, s.move_y, s.look_x, s.look_y, s.assist_x, s.assist_y,
        ] {
            self.f(v);
        }
        self.bytes(&[s.buttons_bits()]);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

fn hash_pawn(h: &mut StateHasher, p: &Pawn) {
    h.u(p.id as u64);
    h.u(p.kind as u64);
    match &p.controller {
        Controller::External => h.u(0),
        Controller::Scripted(s) => {
            h.u(1 + s.mode as u64);
            h.f(s.strafe_period);
            h.f(s.t);
            h.f(s.dir);
            h.f(s.period);
            h.u(s.rng.state());
        }
    }
    let b = &p.body;
    h.v(b.position);
    h.v(b.velocity);
    h.f(b.shape.radius);
    h.f(b.shape.height);
    h.b(b.state.floor);
    h.b(b.state.wall);
    h.b(b.state.ceiling);
    h.v(b.floor_normal);
    h.v(b.wall_normal);
    h.v(b.ceiling_normal);
    h.f(p.yaw);
    h.f(p.pitch);
    h.f(p.recoil.0);
    h.f(p.recoil.1);
    h.input(&p.current_input);
    h.input(&p.prev_input);
    for v in [
        p.crouch_amount,
        p.slide_time,
        p.slide_cooldown,
        p.coyote,
        p.jump_buffer,
        p.air_time,
        p.jump_held,
        p.health,
        p.max_health,
        p.damage_taken,
        p.spawn_yaw,
        p.prev_yaw,
        p.prev_pitch,
    ] {
        h.f(v);
    }
    for v in [
        p.is_sprinting,
        p.is_crouch_sprinting,
        p.sprint_airborne,
        p.is_sliding,
        p.is_ads,
        p.is_firing,
        p.was_on_floor,
        p.dead,
    ] {
        h.b(v);
    }
    match &p.traversal {
        None => h.u(0),
        Some(tr) => {
            h.u(1 + tr.kind as u64);
            h.v(tr.start);
            h.v(tr.waypoint);
            h.v(tr.end);
            h.v(tr.dir);
            for v in [
                tr.apex_y,
                tr.height,
                tr.elapsed,
                tr.duration,
                tr.capsule_height,
                tr.exit_speed,
            ] {
                h.f(v);
            }
        }
    }
    h.u(p.undamaged_ticks);
    h.u(p.respawn_tick.unwrap_or(u64::MAX));
    h.v(p.spawn_pos);
    h.v(p.prev_position);
    let w = &p.weapon;
    h.u(w.mag as u64);
    h.u(w.reserve as u64);
    for v in [w.ads_amount, w.bloom, w.reload_t, w.cooldown] {
        h.f(v);
    }
    h.b(w.reloading);
    h.u(w.shots_fired as u64);
    h.u(w.rng.state());
}
