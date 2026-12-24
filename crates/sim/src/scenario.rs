//! Scenario setup is shared by training, native replay and the WASM viewer.
//! Only the sensor box is observable. The reverse flood is reward data.
use super::{ControllerSpec, World};
use crate::{
    level::{self, Obb, SpawnPoint, SurfaceKind},
    mapgen::{MapGenParams, WalkGrid},
    math::{atan2, rad_to_deg, Basis, Vec3},
    rng::Rng,
    vision::SensorCamera,
    Level, MapProfile, PawnKind, ScriptMode,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    MoveGoal,
    NavigateGoal,
    Chase,
    Explore,
    Dummy,
    Bot,
    #[default]
    Match,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    #[default]
    Any,
    Visible,
    Hidden,
    Far,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    #[default]
    Static,
    Strafe,
    Jump,
    Random,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub seconds: f64,
    pub goals: u32,
    pub kills: u32,
    pub room_size: f64,
    pub cover_density: f64,
    pub map: String,
    pub size_weights: Option<[f64; 3]>,
    pub distance: Option<[f64; 2]>,
    pub bearing: Option<[f64; 2]>,
    pub placement: Placement,
    pub min_path: f64,
    pub motion: Motion,
    pub health: f64,
    pub respawn: f64,
    pub preset: String,
    pub knobs: std::collections::BTreeMap<String, f64>,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            seconds: 30.,
            goals: 1,
            kills: 1,
            room_size: 40.,
            cover_density: 0.,
            map: "room".into(),
            size_weights: None,
            distance: None,
            bearing: None,
            placement: Placement::Any,
            min_path: 0.,
            motion: Motion::Static,
            health: 100.,
            respawn: 1.,
            preset: "classic".into(),
            knobs: Default::default(),
        }
    }
}
impl Params {
    pub fn validate(&self) -> Result<(), String> {
        let [a, b] = self.distance.unwrap_or([2., 100.]);
        let [l, r] = self.bearing.unwrap_or([-180., 180.]);
        if !(8. ..=100.).contains(&self.room_size)
            || !(0. ..=1.).contains(&self.cover_density)
            || !(1. ..=1000.).contains(&self.health)
            || !(0. ..=10.).contains(&self.respawn)
            || !(self.seconds > 0.
                && self.seconds.is_finite()
                && self.goals > 0
                && self.kills > 0
                && a > 1.
                && a <= b
                && b.is_finite()
                && l >= -180.
                && l <= r
                && r <= 180.
                && self.min_path >= 0.
                && self.min_path.is_finite())
            || !matches!(self.map.as_str(), "room" | "generated")
            || self.size_weights.is_some_and(|w| {
                w.iter().any(|x| !x.is_finite() || *x < 0.) || w.iter().sum::<f64>() <= 0.
            })
        {
            return Err("invalid scenario range, duration, map, size weights or count".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub kind: Kind,
    #[serde(default)]
    pub params: Params,
}
impl Setup {
    pub fn room(&self) -> bool {
        self.kind == Kind::MoveGoal || (self.kind == Kind::Dummy && self.params.map == "room")
    }
}

fn block(center: Vec3, half: Vec3, kind: SurfaceKind) -> Obb {
    let wall = kind == SurfaceKind::Wall;
    Obb {
        id: 0,
        center,
        half,
        basis: Basis::IDENTITY,
        convex_radius: level::convex_radius(half),
        kind,
        flags: level::sensor_flags(kind, wall),
        no_mantle: wall,
    }
}

impl Level {
    fn room(seed: u64, p: &Params) -> Self {
        use SurfaceKind::*;
        let h = p.room_size / 2.;
        let v = Vec3::new;
        let mut boxes = vec![block(v(0., -0.5, 0.), v(h, 0.5, h), Floor)];
        for sign in [-1., 1.] {
            let d = sign * (h + 0.5);
            boxes.push(block(v(d, 2.5, 0.), v(0.5, 2.5, h + 1.), Wall));
            boxes.push(block(v(0., 2.5, d), v(h, 2.5, 0.5), Wall));
        }
        let mut rng = Rng::from_state(seed ^ 0x524f4f4d);
        for _ in 0..(p.cover_density * p.room_size * p.room_size / 20.).round() as usize {
            let x = rng.randf_range(2. - h, h - 2.);
            let z = rng.randf_range(2. - h, h - 2.);
            if x * x + z * z < 12.
                || boxes[5..]
                    .iter()
                    .any(|b| (x - b.center.x).abs() < 3. && (z - b.center.z).abs() < 3.)
            {
                continue;
            }
            let y = if rng.randf() < 0.5 { 0.5 } else { 1.75 };
            boxes.push(block(v(x, y, z), v(1., y, 0.75), Cover));
        }
        for (i, b) in boxes.iter_mut().enumerate() {
            b.id = i as u32;
        }
        Level {
            id: format!("room_v1:{seed:x}:{}:{}", p.room_size, p.cover_density),
            boxes,
            player_spawn: SpawnPoint {
                pos: v(0., 0.05, 0.),
                yaw: 0.,
            },
            dummy_spawns: vec![],
            pickup_spawns: vec![],
            symmetry: None,
            spawns: None,
            spawn_candidates: vec![],
            spawn_pairs: vec![],
            player_side: None,
            generator: None,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Task {
    params: Params,
    grid: WalkGrid,
    rng: Rng,
    distances: Vec<u32>,
    reached: u32,
    distance: f64,
    progress: f64,
    missed: bool,
    route: Option<Route>,
}

impl World {
    /// Apply once, before the first capture. Room setups replace the base
    /// level. Other scenarios retain the generated map and player start.
    pub fn configure_scenario(&mut self, setup: &Setup) -> Result<(), String> {
        if self.tick != 0 || self.pawns.is_empty() {
            return Err("scenario requires a fresh populated world".into());
        }
        let p = &setup.params;
        p.validate()?;
        if matches!(setup.kind, Kind::Match | Kind::Bot) {
            return Ok(());
        }
        let (width, depth) = if setup.room() {
            self.level = Level::room(self.seed, p);
            self.pickups.clear();
            self.pawns.clear();
            self.applied.clear();
            self.add_pawn(
                PawnKind::Player,
                ControllerSpec::External,
                self.level.player_spawn.pos,
                0.,
            );
            (p.room_size, p.room_size)
        } else {
            let g = self
                .level
                .generator
                .ok_or("scenario requires generated map")?;
            (g.width, g.depth)
        };
        self.pawns.truncate(1);
        self.applied.truncate(1);
        if setup.kind == Kind::Explore {
            return Ok(());
        }
        let mut task = Task {
            params: p.clone(),
            grid: WalkGrid::build(&self.level.boxes, width, depth, &self.tuning),
            rng: Rng::from_state(self.seed ^ 0x474f414c),
            distances: vec![],
            reached: 0,
            distance: 0.,
            progress: 0.,
            missed: false,
            route: None,
        };
        if setup.kind == Kind::Chase {
            task.chase(self)?;
        } else if setup.kind == Kind::Dummy {
            self.tuning.dummy_max_health = p.health;
            self.tuning.respawn_time = p.respawn;
            let pos = task.place(self, true)?;
            let delta = self.pawns[0].position() - pos;
            let mode = match p.motion {
                Motion::Static => ScriptMode::Static,
                Motion::Strafe => ScriptMode::Strafe,
                Motion::Jump => ScriptMode::StrafeJump,
                Motion::Random => ScriptMode::Random,
            };
            self.add_pawn(
                PawnKind::Dummy,
                ControllerSpec::Scripted(mode),
                pos + Vec3::UP * 0.05,
                atan2(-delta.x, -delta.z),
            );
        } else {
            task.place(self, false)?;
        }
        self.task = Some(task);
        Ok(())
    }
    pub fn beacon(&self) -> Option<&Obb> {
        self.beacon.as_ref()
    }
    pub fn goals_reached(&self) -> u32 {
        self.task.as_ref().map_or(0, |t| t.reached)
    }
    /// Reward-only potential in metres, retained on the last goal tick.
    pub fn goal_distance(&self) -> Option<f64> {
        self.task
            .as_ref()
            .filter(|t| !t.distances.is_empty())
            .map(|t| t.distance)
    }
    /// Signed progress for this tick, measured before any target change.
    pub fn goal_progress(&self) -> f64 {
        self.task.as_ref().map_or(0., |t| t.progress)
    }
    pub fn placement_miss(&self) -> bool {
        self.task.as_ref().is_some_and(|t| t.missed)
    }
}

impl Task {
    pub(super) fn hash(&self, h: &mut super::StateHasher) {
        if let Some(r) = &self.route {
            h.u(r.start);
            h.u(r.next as u64);
            h.u(r.fight as u64);
            h.u(r.patrol.unwrap_or_default() as u64);
            for p in &r.path {
                h.v(*p);
            }
        }
        h.u(self.rng.state());
        h.u(self.reached as u64);
        h.f(self.distance);
        h.f(self.progress);
        h.u(self.params.goals as u64);
        h.u(self.params.placement as u64);
        h.f(self.params.min_path);
        for x in self
            .params
            .distance
            .into_iter()
            .flatten()
            .chain(self.params.bearing.into_iter().flatten())
        {
            h.f(x);
        }
    }

    fn point(&self, n: usize) -> Vec3 {
        let (x, z) = self.grid.node_xz(n);
        Vec3::new(x, self.grid.heights[n], z)
    }
    // Airborne or straddling a cell boundary: project to the closest surface.
    fn nearest(&self, pos: Vec3) -> Option<usize> {
        self.grid.node_at(pos, 1.).or_else(|| {
            (0..self.grid.heights.len()).min_by(|&a, &b| {
                (self.point(a) - pos)
                    .length_squared()
                    .total_cmp(&(self.point(b) - pos).length_squared())
            })
        })
    }
    fn place(&mut self, w: &mut World, dummy: bool) -> Result<Vec3, String> {
        let pawn = &w.pawns[0];
        let pos = pawn.position();
        let eye = pawn.eye_position();
        let (right, forward) = crate::bot::senses::yaw_axes(pawn.yaw);
        let start = self.nearest(pos).ok_or("empty walk grid")?;
        let params = MapGenParams::for_profile(MapProfile::Training);
        let paths = self.grid.distances(start, &params, false);
        let p = &self.params;
        let [near, far] = p.distance.unwrap_or([2., f64::INFINITY]);
        let [left, right_limit] = p.bearing.unwrap_or([-180., 180.]);
        let mut candidates = Vec::new();
        let mut fallback = None;
        let mut best = f64::INFINITY;
        for (n, &steps) in paths.iter().enumerate() {
            if steps == u32::MAX || self.grid.crouch_only[n] || self.grid.heights[n] != 0. {
                continue;
            }
            let delta = (self.point(n) - pos).horizontal();
            let d = delta.length();
            if d <= 1.1 {
                continue;
            }
            let angle = rad_to_deg(atan2(delta.dot(right), delta.dot(forward)));
            let path = steps as f64 * self.grid.cell;
            let miss = (d - d.clamp(near, far)).abs()
                + (angle - angle.clamp(left, right_limit)).abs() * 0.1
                + (p.min_path - path).max(0.);
            if miss < best {
                best = miss;
                fallback = Some(n);
            }
            if miss == 0. {
                candidates.push(n);
            }
        }
        if candidates.is_empty() {
            self.missed = true;
            candidates.push(fallback.ok_or("no reachable floor target")?);
        }
        // A random permutation avoids bias toward the edges of occluders.
        for i in (1..candidates.len()).rev() {
            let j = (self.rng.next_u64() % (i + 1) as u64) as usize;
            candidates.swap(i, j);
        }
        let mut chosen = candidates[0];
        if !dummy {
            match p.placement {
                Placement::Far => chosen = *candidates.iter().max_by_key(|&&n| paths[n]).unwrap(),
                Placement::Hidden | Placement::Visible => {
                    let visible = p.placement == Placement::Visible;
                    let camera = SensorCamera::of_actor(w, 0);
                    let mut found = false;
                    for &n in &candidates {
                        let base = self.point(n);
                        if visible && (base - eye).dot(forward) <= 0. {
                            continue;
                        }
                        if !visible
                            && [0.1, 1.5, 2.99]
                                .iter()
                                .any(|h| w.line_of_sight(eye, base + Vec3::UP * *h))
                        {
                            continue;
                        }
                        let seen = camera.sees_beacon(w, &beacon(base));
                        if seen == visible {
                            chosen = n;
                            found = true;
                            break;
                        }
                    }
                    self.missed |= !found;
                }
                Placement::Any => {}
            }
            w.beacon = Some(beacon(self.point(chosen)));
            self.distances = self.grid.distances(chosen, &params, true);
            self.distance = paths[chosen] as f64 * self.grid.cell;
        }
        Ok(self.point(chosen))
    }
    pub(super) fn advance(&mut self, w: &mut World) {
        if self.params.preset == "recall" && w.tick == 59 {
            w.pawns[0].apply_look_deg(180., 0.);
        }
        let Some(goal) = w.beacon.as_ref() else {
            self.progress = 0.;
            return;
        };
        let pos = w.pawns[0].position();
        let reached = (goal.center - pos).horizontal().length() <= 1.;
        // Keep the last finite potential on an unreachable projection.
        let next = self
            .nearest(pos)
            .map(|n| self.distances[n])
            .filter(|&d| d != u32::MAX)
            .map_or(self.distance, |d| d as f64 * self.grid.cell);
        self.progress = self.distance - next;
        self.distance = next;
        if reached {
            self.reached += 1;
            w.beacon = None;
            if self.reached < self.params.goals && self.place(w, false).is_err() {
                self.missed = true;
            }
        }
    }
}
fn beacon(base: Vec3) -> Obb {
    block(
        base + Vec3::UP * 1.5,
        Vec3::new(0.25, 1.5, 0.25),
        SurfaceKind::Cover,
    )
}

#[derive(Clone, Debug)]
struct Route {
    start: u64,
    path: Vec<Vec3>,
    next: usize,
    fight: bool,
    patrol: Option<usize>,
}

impl Task {
    fn chase(&mut self, w: &mut World) -> Result<(), String> {
        let eye = w.pawns[0].eye_position();
        let start = self.nearest(w.pawns[0].position()).ok_or("empty grid")?;
        let params = MapGenParams::for_profile(MapProfile::Training);
        let paths = self.grid.distances(start, &params, false);
        let long = self.params.preset == "long_hide";
        let mut starts = Vec::new();
        for (i, &steps) in paths.iter().enumerate() {
            if steps == u32::MAX || self.grid.crouch_only[i] || self.grid.heights[i] != 0. {
                continue;
            }
            let target = self.point(i) + Vec3::UP * 1.2;
            let d = (target - eye).length();
            if d < 5. || (!long && d > 22.) {
                continue;
            }
            if w.line_of_sight(eye, target) {
                starts.push(i);
            }
        }
        // Favour distant reachable sightings for the long-memory probe.
        starts.sort_by_key(|&i| std::cmp::Reverse(paths[i]));
        if long {
            starts.truncate(10);
        }
        if starts.is_empty() {
            self.missed = true;
            starts.push(self.place(w, true).map(|p| self.nearest(p).unwrap())?);
        }
        // Prefer a sighting by a corner. Otherwise the opponent often spends
        // its whole life crossing open floor before it can start a chase.
        let mut origin = starts[(self.rng.next_u64() % starts.len() as u64) as usize];
        for _ in 0..32 {
            let n = starts[(self.rng.next_u64() % starts.len() as u64) as usize];
            if [
                Vec3::X,
                -Vec3::X,
                Vec3::new(0., 0., 1.),
                Vec3::new(0., 0., -1.),
            ]
            .iter()
            .any(|&dir| {
                let test = self.point(n) + dir * 2.5;
                self.grid
                    .node_at(test, 0.2)
                    .is_some_and(|k| paths[k] != u32::MAX && !self.grid.crouch_only[k])
                    && !w.line_of_sight(eye, test + Vec3::UP * 1.65)
            }) {
                origin = n;
                break;
            }
        }
        let pos = self.point(origin);
        let delta = pos - eye;
        let yaw = atan2(-delta.x, -delta.z);
        w.pawns[0].yaw = yaw;
        w.pawns[0].prev_yaw = yaw;
        // A full magazine let found-b kill the stationary prop before it could leave.
        // Begin mid-encounter, with an ordinary empty-mag reload already underway.
        w.pawns[0].weapon.mag = 0;
        w.pawns[0].weapon.start_reload(&w.tuning);
        w.tuning.dummy_max_health = 40.;
        w.add_pawn(
            PawnKind::Dummy,
            ControllerSpec::External,
            pos + Vec3::UP * 0.05,
            atan2(delta.x, delta.z),
        );
        let mut prev = vec![usize::MAX; paths.len()];
        let steps = self
            .grid
            .paths_with_parents(origin, &params, false, Some(&mut prev));
        let mix = matches!(self.params.preset.as_str(), "double_back" | "fight_back");
        let variant = if mix {
            self.rng.next_u64() % 3
        } else if self.params.preset == "run" {
            1
        } else {
            0
        };
        let mut exits = Vec::new();
        for (i, &n) in steps.iter().enumerate() {
            let d = n as f64 * self.grid.cell;
            if !(2.0..=15.).contains(&d) || self.grid.crouch_only[i] {
                continue;
            }
            let p = self.point(i);
            if [1.65, 0.5]
                .iter()
                .all(|h| !w.line_of_sight(eye, p + Vec3::UP * *h))
            {
                exits.push(i);
            }
        }
        exits.sort_by_key(|&i| steps[i]);
        if exits.is_empty() {
            self.missed = true;
            exits.push(
                (0..steps.len())
                    .filter(|&i| steps[i] != u32::MAX)
                    .max_by_key(|&i| steps[i])
                    .unwrap(),
            );
        }
        let cover = exits[(self.rng.next_u64() % exits.len().min(5) as u64) as usize];
        let mut node = cover;
        let mut path = vec![];
        while node != origin {
            path.push(self.point(node));
            node = prev[node];
        }
        path.reverse();
        if variant == 2 {
            let back = path.clone();
            path.extend(back.into_iter().rev());
            path.push(pos);
        }
        let path_start = path.len();
        if variant == 1 {
            // Pick a second hidden waypoint, then patrol beyond the first corner.
            let from_cover = self
                .grid
                .paths_with_parents(cover, &params, false, Some(&mut prev));
            exits.retain(|&n| (5.0..=18.).contains(&(from_cover[n] as f64 * self.grid.cell)));
            if !exits.is_empty() {
                let mut exit = exits[(self.rng.next_u64() % exits.len() as u64) as usize];
                let mut leg = Vec::new();
                while exit != cover {
                    leg.push(self.point(exit));
                    exit = prev[exit];
                }
                path.extend(leg.iter().rev().copied());
                path.extend(leg.into_iter().skip(1));
                path.push(self.point(cover));
            }
        }
        self.route = Some(Route {
            start: 60 + self.rng.next_u64() % 13,
            path,
            next: 0,
            patrol: if variant == 1 { Some(path_start) } else { None },
            fight: self.params.preset == "fight_back",
        });
        Ok(())
    }
    pub(super) fn route_input(
        &mut self,
        tick: u64,
        actor: &crate::pawn::Pawn,
        player: &crate::pawn::Pawn,
    ) -> Option<crate::input::InputState> {
        let r = self.route.as_mut()?;
        let mut cmd = crate::input::InputState::default();
        let (right, forward) = crate::bot::senses::yaw_axes(actor.yaw);
        if tick >= r.start {
            if r.next == r.path.len() {
                r.next = r.patrol.unwrap_or(r.next);
            }
            while let Some(&p) = r.path.get(r.next) {
                let v = p - actor.position();
                if v.horizontal().length() < 0.38 {
                    r.next += 1;
                    continue;
                }
                let dir = v.horizontal().normalized();
                cmd.move_x = dir.dot(right);
                cmd.move_y = dir.dot(forward);
                cmd.jump = v.y > 0.25;
                break;
            }
            if r.fight {
                let v = player.eye_position() - actor.eye_position();
                let a = crate::bot::senses::relative_angle(v, actor.yaw).unwrap_or_default();
                cmd.look_x = (a * 2.).clamp(-0.08, 0.08);
                cmd.look_y =
                    ((atan2(v.y, v.horizontal().length()) - actor.pitch) * 2.).clamp(-0.08, 0.08);
                cmd.fire = tick % 45 == 0 && a.abs() < 0.15;
            }
        }
        Some(crate::input::InputState::from_array(&cmd.to_array()))
    }
}
