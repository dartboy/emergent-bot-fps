//! The bean pawn, ported from `scripts/pawn/bean_pawn.gd`. Driven only by an
//! `InputState` per tick. Origin at the feet; crouching shrinks the capsule
//! from the top, and in the air it tucks the legs so the feet rise.

use crate::body::Body;
use crate::collide::{Capsule, Scene};
use crate::input::InputState;
use crate::level::ScriptMode;
use crate::math::{clamp, deg_to_rad, lerp, move_toward, wrapf, Vec3, PI};
use crate::rng::Rng;
use crate::tuning::Tuning;
use crate::weapon::Weapon;
use crate::world::{Event, EventKind};

pub const RADIUS: f64 = 0.4;
pub const HEAD_RADIUS: f64 = 0.26;
pub const EYE_FROM_TOP: f64 = 0.16;
pub fn pitch_limit() -> f64 {
    deg_to_rad(89.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PawnKind {
    Player = 0,
    Dummy = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MoveState {
    Idle = 0,
    Walk = 1,
    Sprint = 2,
    Crouch = 3,
    Air = 4,
    Slide = 5,
    Dead = 6,
    /// Crouched with sprint held: `crouch_sprint_speed` instead of `crouch_speed`.
    CrouchSprint = 7,
}

impl MoveState {
    pub fn as_str(self) -> &'static str {
        match self {
            MoveState::Idle => "idle",
            MoveState::Walk => "walk",
            MoveState::Sprint => "sprint",
            MoveState::Crouch => "crouch",
            MoveState::Air => "air",
            MoveState::Slide => "slide",
            MoveState::Dead => "dead",
            MoveState::CrouchSprint => "crouch_sprint",
        }
    }
}

/// Port of `scripts/input/scripted_input_source.gd`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scripted {
    pub mode: ScriptMode,
    pub strafe_period: f64,
    pub t: f64,
    pub dir: f64,
    pub period: f64,
    pub rng: Rng,
}

impl Scripted {
    pub fn new(mode: ScriptMode, mut rng: Rng) -> Self {
        let strafe_period = 1.6;
        let t = rng.randf_range(0.0, strafe_period);
        Scripted {
            mode,
            strafe_period,
            t,
            dir: 1.0,
            period: strafe_period,
            rng,
        }
    }

    pub fn sample(&mut self, on_floor: bool, tuning: &Tuning, dt: f64) -> InputState {
        let mut s = InputState::default();
        if self.mode == ScriptMode::Static {
            return s;
        }
        self.t += dt;
        let period = self.period;
        if self.t >= period {
            self.t = 0.0;
            self.dir = -self.dir;
            self.period = self.strafe_period * self.rng.randf_range(0.75, 1.25);
        }
        let speed_scale = clamp(
            tuning.dummy_strafe_speed / tuning.walk_speed.max(0.01),
            0.0,
            1.0,
        );
        s.move_x = self.dir * speed_scale;
        match self.mode {
            ScriptMode::StrafeCrouch => s.crouch = self.t > period * 0.5,
            ScriptMode::StrafeJump => s.jump = self.t < 0.05 && on_floor,
            _ => {}
        }
        s
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Controller {
    /// Driven by the external command array (human, policy or replay).
    External,
    Scripted(Scripted),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pawn {
    pub id: u32,
    pub kind: PawnKind,
    pub controller: Controller,
    pub body: Body,
    /// Radians, positive turns left; wrapped to [-pi, pi).
    pub yaw: f64,
    /// Radians, positive looks up; within +-89°.
    pub pitch: f64,
    /// Weapon recoil offset in degrees (x right, y up) on top of yaw/pitch.
    pub recoil: (f64, f64),
    pub current_input: InputState,
    pub prev_input: InputState,

    pub crouch_amount: f64,
    pub is_sprinting: bool,
    /// Crouched, sprint held and moving forward on the floor.
    pub is_crouch_sprinting: bool,
    /// The pawn left the floor while sprinting (jump or ledge). Lets a crouch
    /// held on the landing tick start a slide; cleared on landing.
    pub sprint_airborne: bool,
    pub is_sliding: bool,
    pub is_ads: bool,
    pub is_firing: bool,
    pub slide_time: f64,
    pub slide_cooldown: f64,
    pub coyote: f64,
    pub jump_buffer: f64,
    pub was_on_floor: bool,
    pub air_time: f64,

    pub health: f64,
    pub max_health: f64,
    pub dead: bool,
    /// Tick on which the pawn respawns while dead.
    pub respawn_tick: Option<u64>,
    pub spawn_pos: Vec3,
    pub spawn_yaw: f64,
    pub weapon: Weapon,
    /// Damage taken since the last observation reset (for state features).
    pub damage_taken: f64,

    /// Pose at the start of the last tick, for render interpolation.
    pub prev_position: Vec3,
    pub prev_yaw: f64,
    pub prev_pitch: f64,
}

impl Pawn {
    pub fn new(
        id: u32,
        kind: PawnKind,
        controller: Controller,
        pos: Vec3,
        yaw: f64,
        tuning: &Tuning,
        weapon_rng: Rng,
    ) -> Self {
        let max_health = match kind {
            PawnKind::Player => tuning.player_max_health,
            PawnKind::Dummy => tuning.dummy_max_health,
        };
        Pawn {
            id,
            kind,
            controller,
            body: Body::new(
                pos,
                Capsule {
                    radius: RADIUS,
                    height: tuning.stand_height,
                },
            ),
            yaw,
            pitch: 0.0,
            recoil: (0.0, 0.0),
            current_input: InputState::default(),
            prev_input: InputState::default(),
            crouch_amount: 0.0,
            is_sprinting: false,
            is_crouch_sprinting: false,
            sprint_airborne: false,
            is_sliding: false,
            is_ads: false,
            is_firing: false,
            slide_time: 0.0,
            slide_cooldown: 0.0,
            coyote: 0.0,
            jump_buffer: 0.0,
            was_on_floor: true,
            air_time: 0.0,
            health: max_health,
            max_health,
            dead: false,
            respawn_tick: None,
            spawn_pos: pos,
            spawn_yaw: yaw,
            weapon: Weapon::new(tuning, weapon_rng),
            damage_taken: 0.0,
            prev_position: pos,
            prev_yaw: yaw,
            prev_pitch: 0.0,
        }
    }

    #[inline]
    pub fn position(&self) -> Vec3 {
        self.body.position
    }
    #[inline]
    pub fn height(&self) -> f64 {
        self.body.shape.height
    }
    pub fn eye_position(&self) -> Vec3 {
        self.body.position + Vec3::UP * (self.height() - EYE_FROM_TOP)
    }
    /// Upper chest, where aim assist pulls.
    pub fn aim_point(&self) -> Vec3 {
        self.body.position + Vec3::UP * (self.height() * 0.68)
    }
    pub fn horizontal_speed(&self) -> f64 {
        self.body.velocity.horizontal().length()
    }
    pub fn is_on_floor(&self) -> bool {
        self.body.is_on_floor()
    }

    /// Unit aim direction including recoil.
    pub fn aim_dir(&self, local: Vec3) -> Vec3 {
        let yaw = self.yaw - deg_to_rad(self.recoil.0);
        let pitch = clamp(
            self.pitch + deg_to_rad(self.recoil.1),
            -pitch_limit(),
            pitch_limit(),
        );
        local.rotated_x(pitch).rotated_y(yaw)
    }

    pub fn movement_state(&self) -> MoveState {
        if self.dead {
            MoveState::Dead
        } else if self.is_sliding {
            MoveState::Slide
        } else if !self.is_on_floor() {
            MoveState::Air
        } else if self.crouch_amount > 0.5 {
            if self.is_crouch_sprinting {
                MoveState::CrouchSprint
            } else {
                MoveState::Crouch
            }
        } else if self.is_sprinting {
            MoveState::Sprint
        } else if self.horizontal_speed() > 0.2 {
            MoveState::Walk
        } else {
            MoveState::Idle
        }
    }

    pub fn apply_look_deg(&mut self, dx: f64, dy: f64) {
        self.yaw = wrapf(self.yaw - deg_to_rad(dx), -PI, PI);
        self.pitch = clamp(self.pitch + deg_to_rad(dy), -pitch_limit(), pitch_limit());
    }

    /// One 60 Hz tick of `_physics_process` for an already-sampled input.
    pub fn physics_process(
        &mut self,
        input: InputState,
        scene: &Scene,
        tuning: &Tuning,
        dt: f64,
        events: &mut Vec<Event>,
    ) {
        self.prev_input = self.current_input;
        self.current_input = if self.dead { input.look_only() } else { input };
        let (lx, ly) = self.current_input.total_look();
        let k = tuning.max_turn_rate * dt;
        self.apply_look_deg(lx * k, ly * k);
        if self.dead {
            self.body.velocity = Vec3::ZERO;
            return;
        }
        let s = self.current_input;
        self.simulate(&s, scene, tuning, dt, events);
    }

    fn simulate(
        &mut self,
        s: &InputState,
        scene: &Scene,
        t: &Tuning,
        dt: f64,
        events: &mut Vec<Event>,
    ) {
        let on_floor = self.is_on_floor();
        // First tick on the floor after being airborne (air_time is reset below).
        let just_landed = on_floor && self.air_time > 0.0;

        // Timers
        self.slide_cooldown = (self.slide_cooldown - dt).max(0.0);
        if on_floor {
            self.coyote = t.coyote_time;
            self.air_time = 0.0;
        } else {
            self.coyote = (self.coyote - dt).max(0.0);
            self.air_time += dt;
        }
        if s.jump && !self.prev_input.jump {
            self.jump_buffer = t.jump_buffer_time;
        } else {
            self.jump_buffer = (self.jump_buffer - dt).max(0.0);
        }

        let v = self.body.velocity;
        let mut hvel = v.horizontal();
        let hspeed = hvel.length();
        let wish = Vec3::new(s.move_x, 0.0, -s.move_y).rotated_y(self.yaw);
        let forward = Vec3::new(0.0, 0.0, -1.0).rotated_y(self.yaw);

        // Sprint
        let forward_ok = s.move_y >= t.sprint_forward_threshold;
        self.is_sprinting = (s.sprint
            && forward_ok
            && on_floor
            && self.crouch_amount < 0.5
            && !self.is_sliding
            && !self.is_ads
            && !self.is_firing
            && !s.crouch)
            || (self.is_sprinting && !on_floor && forward_ok && s.sprint);

        // Slide start: crouch pressed while sprinting fast, or crouch held on
        // landing from a sprint jump (a walking jump never qualifies).
        let crouch_edge = s.crouch && !self.prev_input.crouch;
        let sprint_landing = just_landed && self.sprint_airborne && s.crouch;
        if just_landed {
            self.sprint_airborne = false;
        }
        if (sprint_landing || (crouch_edge && (self.is_sprinting || self.prev_input.sprint)))
            && !self.is_sliding
            && on_floor
            && self.slide_cooldown <= 0.0
            && hspeed >= t.slide_min_start_speed
        {
            self.is_sliding = true;
            self.is_sprinting = false;
            self.slide_time = 0.0;
            let dir = if hspeed > 0.1 {
                hvel.normalized()
            } else {
                forward
            };
            hvel = dir * (hspeed + t.slide_boost).min(t.slide_max_speed);
            events.push(Event {
                actor: self.id,
                kind: EventKind::SlideStarted,
            });
        }

        self.update_crouch(s.crouch || self.is_sliding, on_floor, scene, t, dt);

        // Crouch sprint: a faster crouch walk. Same gates as sprint, except it
        // needs the crouch (held, or forced by low headroom) instead of forbidding it.
        self.is_crouch_sprinting = s.sprint
            && forward_ok
            && on_floor
            && (s.crouch || self.crouch_amount > 0.5)
            && !self.is_sliding
            && !self.is_ads
            && !self.is_firing;

        // Horizontal velocity
        if self.is_sliding {
            self.slide_time += dt;
            let sp = (hvel.length() - t.slide_friction * dt).max(0.0);
            let mut dir2 = if hvel.length() > 0.01 {
                hvel.normalized()
            } else {
                forward
            };
            if wish.length() > 0.1 {
                let steer = t.slide_steer * dt;
                dir2 = dir2
                    .slerp(wish.normalized(), clamp(steer, 0.0, 1.0))
                    .normalized();
            }
            hvel = dir2 * sp;
            let end_slide = sp <= t.crouch_speed + 0.25
                || self.slide_time >= t.slide_max_time
                || !s.crouch
                || (!on_floor && self.air_time > 0.15);
            if end_slide {
                self.is_sliding = false;
                self.slide_cooldown = t.slide_cooldown;
            }
        } else {
            let target_speed = self.target_speed(t);
            let target = wish * target_speed;
            if on_floor {
                let rate = if target.length() >= hspeed - 0.01 {
                    t.ground_accel
                } else {
                    t.ground_decel
                };
                hvel = hvel.move_toward(target, rate * dt);
            } else if wish.length() > 0.01 {
                // Air control: steer without bleeding existing momentum.
                let air_target = wish.normalized() * (target_speed * wish.length()).max(hspeed);
                hvel = hvel.move_toward(air_target, t.air_accel * dt);
            }
        }

        // Vertical: jump and asymmetric gravity
        let (h, tp, tf) = (t.jump_height, t.jump_peak_time, t.jump_fall_time);
        let jump_gravity = 2.0 * h / (tp * tp);
        let fall_gravity = 2.0 * h / (tf * tf);
        let jump_velocity = jump_gravity * tp;
        let mut vy = v.y;
        if self.jump_buffer > 0.0 && self.coyote > 0.0 {
            vy = jump_velocity;
            self.jump_buffer = 0.0;
            self.coyote = 0.0;
            if self.is_sliding {
                self.is_sliding = false; // slide-jump keeps horizontal momentum
                self.slide_cooldown = t.slide_cooldown;
            }
            events.push(Event {
                actor: self.id,
                kind: EventKind::Jumped,
            });
        } else if !on_floor {
            let g = if vy > 0.0 { jump_gravity } else { fall_gravity };
            vy -= g * dt;
        } else {
            vy = vy.min(0.0);
        }

        let pre_vy = vy;
        self.body.velocity = Vec3::new(hvel.x, vy, hvel.z);
        self.body.move_and_slide(scene, dt);

        let now_floor = self.is_on_floor();
        if self.was_on_floor && !now_floor {
            // Took off (jump or ledge): remember whether it was at a sprint.
            self.sprint_airborne = self.is_sprinting;
        }
        if now_floor && !self.was_on_floor {
            events.push(Event {
                actor: self.id,
                kind: EventKind::Landed {
                    impact_speed: -pre_vy,
                },
            });
        }
        self.was_on_floor = now_floor;
    }

    fn target_speed(&self, t: &Tuning) -> f64 {
        let mut speed = if self.is_sprinting {
            t.sprint_speed
        } else {
            t.walk_speed
        };
        let crouched = if self.is_crouch_sprinting {
            t.crouch_sprint_speed
        } else {
            t.crouch_speed
        };
        speed = lerp(speed, crouched, self.crouch_amount);
        if self.is_ads {
            speed *= t.ads_move_mult;
        }
        speed
    }

    fn update_crouch(
        &mut self,
        want_crouch: bool,
        on_floor: bool,
        scene: &Scene,
        t: &Tuning,
        dt: f64,
    ) {
        let stand = t.stand_height;
        let crouch_h = t.crouch_height.min(stand);
        let mut target = if want_crouch { 1.0 } else { 0.0 };
        if target < self.crouch_amount && !self.can_stand(stand, scene) {
            target = self.crouch_amount;
        }
        self.crouch_amount =
            move_toward(self.crouch_amount, target, t.crouch_transition_speed * dt);
        let new_h = lerp(stand, crouch_h, self.crouch_amount);
        if !on_floor && new_h < self.height() {
            // Mid-air crouch tucks the legs: head stays put, feet rise.
            self.body.position.y += self.height() - new_h;
        }
        self.body.shape.height = new_h;
    }

    fn can_stand(&self, stand: f64, scene: &Scene) -> bool {
        if self.crouch_amount <= 0.0 {
            return true;
        }
        // Godot: capsule r 0.35, height stand-0.1, centred stand/2 + 0.05 above the feet.
        let shape = Capsule {
            radius: RADIUS - 0.05,
            height: stand - 0.1,
        };
        let feet = self.body.position + Vec3::UP * 0.1;
        !scene.intersects(shape, feet)
    }

    /// Body hitbox (capsule segment and radius) and head sphere (centre, radius).
    pub fn hitboxes(&self) -> ((Vec3, Vec3, f64), (Vec3, f64)) {
        let h = self.height();
        let p = self.body.position;
        let body_h = (h - HEAD_RADIUS * 1.6).max(RADIUS * 2.0);
        let body = (
            p + Vec3::UP * RADIUS,
            p + Vec3::UP * (body_h - RADIUS),
            RADIUS,
        );
        let head = (p + Vec3::UP * (h - HEAD_RADIUS), HEAD_RADIUS);
        (body, head)
    }

    pub(crate) fn die(&mut self, tick: u64, tuning: &Tuning, dt: f64) {
        self.dead = true;
        self.is_sliding = false;
        self.is_sprinting = false;
        self.is_crouch_sprinting = false;
        self.sprint_airborne = false;
        self.body.velocity = Vec3::ZERO;
        // Godot's SceneTree timer fires in the idle step after `respawn_time`
        // seconds of frames, so the pawn is back for the tick after that.
        let ticks = (tuning.respawn_time.max(0.05) / dt).round() as u64;
        self.respawn_tick = Some(tick + ticks + 1);
    }

    pub(crate) fn respawn(&mut self, tuning: &Tuning) {
        self.dead = false;
        self.respawn_tick = None;
        self.body.position = self.spawn_pos;
        self.yaw = self.spawn_yaw;
        self.pitch = 0.0;
        self.recoil = (0.0, 0.0);
        self.body.velocity = Vec3::ZERO;
        self.crouch_amount = 0.0;
        self.body.shape.height = tuning.stand_height;
        self.max_health = match self.kind {
            PawnKind::Player => tuning.player_max_health,
            PawnKind::Dummy => tuning.dummy_max_health,
        };
        self.health = self.max_health;
        self.weapon.refill(tuning);
        self.prev_position = self.spawn_pos;
        self.prev_yaw = self.yaw;
        self.prev_pitch = self.pitch;
    }
}
