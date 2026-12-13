//! Port of Godot 4.5 `CharacterBody3D::move_and_slide` (grounded mode) with the
//! settings the prototype uses: margin 0.001, snap 0.35 m, max floor 46°,
//! stop on slope, block on wall, no constant speed, slide on ceiling, six slides,
//! wall_min_slide_angle 15°. Platform velocity handling is omitted (no moving
//! platforms in the arena).

use crate::collide::{Capsule, MotionResult, Scene};
use crate::math::{acos, deg_to_rad, Vec3, CMP_EPSILON, PI};

pub const MARGIN: f64 = 0.001;
pub const FLOOR_SNAP_LENGTH: f64 = 0.35;
pub const MAX_SLIDES: usize = 6;
const FLOOR_ANGLE_THRESHOLD: f64 = 0.01;
const UP: Vec3 = Vec3::UP;

pub fn floor_max_angle() -> f64 {
    deg_to_rad(46.0)
}
fn wall_min_slide_angle() -> f64 {
    deg_to_rad(15.0)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollisionState {
    pub floor: bool,
    pub wall: bool,
    pub ceiling: bool,
}

const APPLY_ALL: CollisionState = CollisionState {
    floor: true,
    wall: true,
    ceiling: true,
};
const APPLY_FLOOR: CollisionState = CollisionState {
    floor: true,
    wall: false,
    ceiling: false,
};

#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    /// Feet position.
    pub position: Vec3,
    pub velocity: Vec3,
    pub shape: Capsule,
    pub state: CollisionState,
    pub floor_normal: Vec3,
    pub wall_normal: Vec3,
    pub ceiling_normal: Vec3,
}

impl Body {
    pub fn new(position: Vec3, shape: Capsule) -> Self {
        Body {
            position,
            velocity: Vec3::ZERO,
            shape,
            state: CollisionState::default(),
            floor_normal: Vec3::ZERO,
            wall_normal: Vec3::ZERO,
            ceiling_normal: Vec3::ZERO,
        }
    }

    pub fn is_on_floor(&self) -> bool {
        self.state.floor
    }

    pub fn move_and_slide(&mut self, scene: &Scene, delta: f64) {
        let was_on_floor = self.state.floor;
        self.state = CollisionState::default();
        self.move_and_slide_grounded(scene, delta, was_on_floor);
    }

    fn move_and_collide(
        &mut self,
        scene: &Scene,
        motion: Vec3,
        max_collisions: usize,
        test_only: bool,
        mut cancel_sliding: bool,
    ) -> MotionResult {
        let mut r = scene.test_motion(self.shape, self.position, motion, MARGIN, max_collisions);
        if cancel_sliding {
            let motion_length = motion.length();
            let mut precision = 0.001;
            if r.collided {
                precision += motion_length * (r.unsafe_fraction - r.safe_fraction);
                if r.collisions[0].depth > MARGIN + precision {
                    cancel_sliding = false;
                }
            }
            if cancel_sliding {
                let motion_normal = if motion_length > CMP_EPSILON {
                    motion / motion_length
                } else {
                    Vec3::ZERO
                };
                let projected = r.travel.dot(motion_normal);
                let recovery = r.travel - motion_normal * projected;
                if recovery.length() < MARGIN + precision {
                    r.travel = motion_normal * projected;
                    r.remainder = motion - r.travel;
                }
            }
        }
        if !test_only {
            self.position += r.travel;
        }
        r
    }

    fn move_and_slide_grounded(&mut self, scene: &Scene, delta: f64, was_on_floor: bool) {
        let mut motion = self.velocity * delta;
        let motion_slide_up = motion.slide(UP);
        let prev_floor_normal = self.floor_normal;
        self.floor_normal = Vec3::ZERO;
        self.wall_normal = Vec3::ZERO;
        self.ceiling_normal = Vec3::ZERO;

        // floor_stop_on_slope: no sliding on the first attempt.
        let mut sliding_enabled = false;
        let vel_dir_facing_up = self.velocity.dot(UP) > 0.0;

        for _ in 0..MAX_SLIDES {
            let mut result = self.move_and_collide(scene, motion, 6, false, !sliding_enabled);
            let collided = result.collided;
            if collided {
                let previous_state = self.state;
                let result_state = self.set_collision_direction(&result, APPLY_ALL);

                if self.state.floor && (self.velocity.normalized() + UP).length() < 0.01 {
                    if result.travel.length() <= MARGIN + CMP_EPSILON {
                        self.position -= result.travel;
                    }
                    self.velocity = Vec3::ZERO;
                    break;
                }

                if result.remainder.is_zero_approx() {
                    break;
                }

                let mut apply_default_sliding = true;

                if result_state.wall && motion_slide_up.dot(self.wall_normal) <= 0.0 {
                    // floor_block_on_wall
                    let horizontal_motion = motion.slide(UP);
                    let horizontal_normal = self.wall_normal.slide(UP).normalized();
                    let motion_angle =
                        acos(-horizontal_normal.dot(horizontal_motion.normalized())).abs();
                    if motion_angle < 0.5 * PI {
                        apply_default_sliding = false;
                        if was_on_floor && !vel_dir_facing_up {
                            // Cancel the motion.
                            let travel_total = result.travel.length();
                            let cancel_dist_max = (MARGIN * 20.0).min(0.1);
                            if travel_total <= MARGIN + CMP_EPSILON {
                                self.position -= result.travel;
                                result.travel = Vec3::ZERO;
                            } else if travel_total < cancel_dist_max {
                                self.position -= result.travel.slide(UP);
                                motion = motion.slide(UP);
                                result.travel = Vec3::ZERO;
                            } else {
                                result.travel = result.travel.slide(UP);
                                motion = result.remainder;
                            }
                            self.snap_on_floor(scene, true, false);
                        } else {
                            motion = result.remainder;
                        }

                        let forward = self.wall_normal.slide(UP).normalized();
                        motion = motion.slide(forward);

                        if vel_dir_facing_up {
                            let slide_motion = self.velocity.slide(result.collisions[0].normal);
                            self.velocity = UP * UP.dot(self.velocity) + slide_motion.slide(UP);
                        } else {
                            self.velocity = self.velocity.slide(forward);
                        }

                        if was_on_floor && !vel_dir_facing_up && motion.dot(UP) > 0.0 {
                            let floor_side = prev_floor_normal.cross(self.wall_normal);
                            if floor_side != Vec3::ZERO {
                                motion = floor_side * motion.dot(floor_side);
                            }
                        }

                        let mut stop_all_motion = previous_state.wall && !vel_dir_facing_up;
                        if !self.state.floor && motion.dot(UP) < 0.0 {
                            let slide_motion = motion.slide(self.wall_normal);
                            if slide_motion.dot(UP) < 0.0 {
                                stop_all_motion = false;
                                motion = slide_motion;
                            }
                        }
                        if stop_all_motion {
                            motion = Vec3::ZERO;
                            self.velocity = Vec3::ZERO;
                        }
                    }

                    // Stop horizontal motion when under the wall slide threshold.
                    if was_on_floor && result_state.wall {
                        let horizontal_normal = self.wall_normal.slide(UP).normalized();
                        let motion_angle =
                            acos(-horizontal_normal.dot(motion_slide_up.normalized())).abs();
                        if motion_angle < wall_min_slide_angle() {
                            motion = UP * motion.dot(UP);
                            self.velocity = UP * self.velocity.dot(UP);
                            apply_default_sliding = false;
                        }
                    }
                }

                if apply_default_sliding {
                    // slide_on_ceiling is true, so the ceiling clause always passes.
                    if sliding_enabled || !self.state.floor {
                        let normal = result.collisions[0].normal;
                        let mut slide_motion = result.remainder.slide(normal);
                        if self.state.floor && !self.state.wall && !motion_slide_up.is_zero_approx()
                        {
                            // Slide along the intersection of the motion plane and the floor plane.
                            let motion_length = slide_motion.length();
                            slide_motion = UP
                                .cross(result.remainder)
                                .cross(self.floor_normal)
                                .normalized()
                                * motion_length;
                        }
                        motion = if slide_motion.dot(self.velocity) > 0.0 {
                            slide_motion
                        } else {
                            Vec3::ZERO
                        };
                        if result_state.ceiling {
                            if vel_dir_facing_up {
                                self.velocity = self.velocity.slide(normal);
                            } else {
                                self.velocity = UP * UP.dot(self.velocity);
                            }
                        }
                    } else {
                        motion = result.remainder;
                    }
                }
            }

            if !collided || motion.is_zero_approx() {
                break;
            }
            sliding_enabled = true;
        }

        self.snap_on_floor(scene, was_on_floor, vel_dir_facing_up);

        // Reset gravity accumulation when touching the ground.
        if self.state.floor && !vel_dir_facing_up {
            self.velocity = self.velocity.slide(UP);
        }
    }

    fn snap_on_floor(&mut self, scene: &Scene, was_on_floor: bool, vel_dir_facing_up: bool) {
        if self.state.floor || !was_on_floor || vel_dir_facing_up {
            return;
        }
        self.apply_floor_snap(scene);
    }

    fn apply_floor_snap(&mut self, scene: &Scene) {
        if self.state.floor {
            return;
        }
        let length = FLOOR_SNAP_LENGTH.max(MARGIN);
        let r = self.move_and_collide(scene, -UP * length, 4, true, false);
        if r.collided {
            let rs = self.set_collision_direction(&r, APPLY_FLOOR);
            if rs.floor {
                let travel = if r.travel.length() > MARGIN {
                    UP * UP.dot(r.travel)
                } else {
                    Vec3::ZERO
                };
                self.position += travel;
            }
        }
    }

    fn set_collision_direction(
        &mut self,
        r: &MotionResult,
        apply: CollisionState,
    ) -> CollisionState {
        let mut rs = CollisionState::default();
        let mut wall_depth = -1.0;
        let mut floor_depth = -1.0;
        let was_on_wall = self.state.wall;
        let prev_wall_normal = self.wall_normal;
        let mut wall_count = 0;
        let mut combined_wall_normal = Vec3::ZERO;
        let mut tmp_wall_col = Vec3::ZERO;
        let max_angle = floor_max_angle() + FLOOR_ANGLE_THRESHOLD;

        for c in r.collisions.iter().rev() {
            if acos(c.normal.dot(UP)) <= max_angle {
                rs.floor = true;
                if apply.floor && c.depth > floor_depth {
                    self.state.floor = true;
                    self.floor_normal = c.normal;
                    floor_depth = c.depth;
                }
                continue;
            }
            if acos(c.normal.dot(-UP)) <= max_angle {
                rs.ceiling = true;
                if apply.ceiling {
                    self.ceiling_normal = c.normal;
                    self.state.ceiling = true;
                }
                continue;
            }
            rs.wall = true;
            if apply.wall && c.depth > wall_depth {
                self.state.wall = true;
                wall_depth = c.depth;
                self.wall_normal = c.normal;
            }
            if !c.normal.is_equal_approx(tmp_wall_col) {
                tmp_wall_col = c.normal;
                combined_wall_normal += c.normal;
                wall_count += 1;
            }
        }

        if rs.wall && wall_count > 1 && !rs.floor {
            let combined = combined_wall_normal.normalized();
            if acos(combined.dot(UP)) <= max_angle {
                rs.floor = true;
                rs.wall = false;
                if apply.floor {
                    self.state.floor = true;
                    self.floor_normal = combined;
                }
                if apply.wall {
                    self.state.wall = was_on_wall;
                    self.wall_normal = prev_wall_normal;
                }
            }
        }
        rs
    }
}
