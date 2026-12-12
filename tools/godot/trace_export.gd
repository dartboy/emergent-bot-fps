extends Node
## Per-tick movement traces for the Rust port (see rebuild.md, phase 1 baseline).
## Builds the arena, drives one BeanPawn per scenario from a fixed per-tick input
## script, and writes one JSON Lines file per scenario: a header line, then one
## line per physics tick with the applied InputState and the post-tick pawn state.
##
## Run (headless, fixed 60 Hz so every frame is exactly one physics tick):
##   Godot_console.exe --headless --path . --fixed-fps 60 res://scripts/dev/trace_export.tscn -- --out=C:/path/to/dir
##
## Added for the Rust rebuild. Changes nothing else in the project.

const FORMAT_VERSION := 1

var out_dir := ""
var level: LevelBuilder
var scenarios: Array = []
var current := -1
var pawn: BeanPawn
var source: TraceSource
var tick := 0
var lines := PackedStringArray()
var events: Array = []
var _started := false


class TraceSource extends InputSource:
	var fn: Callable
	var tick := 0
	var last := InputState.new()

	func sample(p: BeanPawn, _delta: float) -> InputState:
		last = fn.call(tick, p)
		tick += 1
		return last


class Recorder extends Node:
	var owner_script
	func _ready() -> void:
		process_physics_priority = 100   # after every pawn
	func _physics_process(_dt: float) -> void:
		owner_script.after_tick()


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out_dir = a.substr(6)
	if out_dir == "":
		out_dir = ProjectSettings.globalize_path("user://traces")
	DirAccess.make_dir_recursive_absolute(out_dir)
	_build_scenarios()
	_setup.call_deferred()


func _setup() -> void:
	level = LevelBuilder.new()
	level.name = "Level"
	get_tree().root.add_child(level)
	level.build_arena()
	var rec := Recorder.new()
	rec.owner_script = self
	get_tree().root.add_child(rec)
	_next_scenario()


# ------------------------------------------------------------ input helpers

static func inp(mx := 0.0, my := 0.0, flags := "") -> InputState:
	var s := InputState.new()
	s.move = Vector2(mx, my).limit_length(1.0)
	s.fire = "F" in flags
	s.ads = "A" in flags
	s.jump = "J" in flags
	s.crouch = "C" in flags
	s.sprint = "S" in flags
	s.reload = "R" in flags
	return s


static func look(lx: float, ly: float, base: InputState = null) -> InputState:
	var s := base if base else InputState.new()
	s.look = Vector2(lx, ly)
	return s


## Segment list [[ticks, InputState], ...] -> per-tick Callable.
static func segs(list: Array) -> Callable:
	return func(t: int, _p: BeanPawn) -> InputState:
		var acc := 0
		for seg in list:
			acc += int(seg[0])
			if t < acc:
				return (seg[1] as InputState).copy()
		return InputState.new()


const DIAG := 0.70710678118


func _add(sname: String, pos: Vector3, yaw: float, ticks: int, fn: Callable, extra := {}) -> void:
	scenarios.append({"name": sname, "pos": pos, "yaw": yaw, "ticks": ticks, "fn": fn, "extra": extra})


func _build_scenarios() -> void:
	var spawn := Vector3(0, 0.05, 14)

	_add("idle_settle", spawn, 0.0, 30, segs([]))
	_add("walk_forward", spawn, 0.0, 120, segs([[60, inp(0, 1)], [60, inp()]]))
	_add("walk_diagonal", spawn, 0.0, 120, segs([[60, inp(DIAG, DIAG)], [60, inp()]]))
	_add("walk_reverse", spawn, 0.0, 120, segs([[40, inp(0, 1)], [40, inp(0, -1)], [40, inp()]]))
	_add("sprint", spawn, 0.0, 150, segs([[90, inp(0, 1, "S")], [30, inp(0, 1)], [30, inp()]]))
	_add("sprint_weak_forward", spawn, 0.0, 90, segs([[45, inp(0, 0.4, "S")], [45, inp(0, 0.6, "S")]]))
	_add("slide", spawn, 0.0, 180,
		segs([[60, inp(0, 1, "S")], [90, inp(0, 1, "SC")], [30, inp()]]))
	_add("slide_release_early", spawn, 0.0, 150,
		segs([[60, inp(0, 1, "S")], [20, inp(0, 1, "SC")], [70, inp(0, 1, "S")]]))
	_add("slide_steer", spawn, 0.0, 150,
		segs([[60, inp(0, 1, "S")], [60, inp(1, 0, "C")], [30, inp()]]))
	_add("slide_jump", spawn, 0.0, 150,
		segs([[60, inp(0, 1, "S")], [12, inp(0, 1, "SC")], [4, inp(0, 1, "SCJ")], [74, inp(0, 1, "S")]]))
	_add("slide_cooldown", spawn, 0.0, 200,
		segs([[50, inp(0, 1, "S")], [10, inp(0, 1, "SC")], [5, inp(0, 1, "S")], [10, inp(0, 1, "SC")],
			[60, inp(0, 1, "S")], [40, inp(0, 1, "SC")], [25, inp()]]))
	_add("jump_standing", spawn, 0.0, 90, segs([[1, inp(0, 0, "J")], [89, inp()]]))
	_add("jump_held", spawn, 0.0, 120, segs([[60, inp(0, 0, "J")], [60, inp()]]))
	_add("jump_forward_air_control", spawn, 0.0, 120,
		segs([[30, inp(0, 1)], [1, inp(0, 1, "J")], [20, inp(1, 0)], [69, inp()]]))
	_add("jump_sprint_carry", spawn, 0.0, 120,
		segs([[50, inp(0, 1, "S")], [2, inp(0, 1, "SJ")], [68, inp(0, 1, "S")]]))
	_add("jump_buffer", spawn, 0.0, 120,
		segs([[1, inp(0, 0, "J")], [33, inp()], [2, inp(0, 0, "J")], [84, inp()]]))
	_add("crouch_hold", spawn, 0.0, 150,
		segs([[60, inp(0, 0, "C")], [60, inp(0, 1, "C")], [30, inp()]]))
	_add("crouch_jump_tuck", spawn, 0.0, 120,
		segs([[1, inp(0, 0, "J")], [10, inp()], [60, inp(0, 0, "C")], [49, inp()]]))
	_add("look_turns", spawn, 0.0, 180, segs([
		[30, look(0.5, 0.0)], [30, look(-1.0, 0.0)], [60, look(0.0, 1.0)], [30, look(0.3, -1.0)],
		[30, look(0.0, 0.0, inp(0, 1))]]))
	# Level features
	_add("wall_slide", Vector3(17, 0.05, 0), 0.0, 150, segs([[150, inp(DIAG, DIAG)]]))
	_add("crawlspace_crouch", Vector3(10, 0.05, 0), PI, 300,
		segs([[40, inp(0, 0, "C")], [90, inp(0, 1, "C")], [40, inp()], [130, inp(0, 1)]]))
	_add("crawlspace_blocked", Vector3(10, 0.05, 0), PI, 120, segs([[120, inp(0, 1)]]))
	_add("crawlspace_slide", Vector3(10, 0.05, -6), PI, 150,
		segs([[50, inp(0, 1, "S")], [60, inp(0, 1, "SC")], [40, inp(0, 1)]]))
	_add("ramp_up", Vector3(12, 0.05, -1), 0.0, 180, segs([[180, inp(0, 1)]]))
	_add("ramp_down", Vector3(12, 0.85, -12), PI, 150, segs([[150, inp(0, 1)]]))
	_add("ramp_sprint_jump", Vector3(12, 0.05, 0), 0.0, 150,
		segs([[45, inp(0, 1, "S")], [2, inp(0, 1, "SJ")], [103, inp(0, 1, "S")]]))
	_add("crate_crouch_jump", Vector3(6, 0.05, -2.5), 0.0, 120,
		segs([[15, inp(0, 1)], [1, inp(0, 1, "J")], [8, inp(0, 1)], [40, inp(0, 1, "C")], [56, inp()]]))
	_add("crate_blocked", Vector3(6, 0.05, -2.5), 0.0, 90, segs([[90, inp(0, 1)]]))
	_add("low_cover_jump", Vector3(-6, 0.05, -1), 0.0, 120,
		segs([[20, inp(0, 1)], [1, inp(0, 1, "J")], [99, inp(0, 1)]]))
	# Platform edge: walk off, jump on the 3rd airborne tick (coyote time).
	_add("ledge_drop", Vector3(12, 0.85, -12), -PI * 0.5, 90, segs([[90, inp(0, 1)]]))
	# air[0] = airborne ticks after leaving the edge, air[1] = 1 once grounded after spawn.
	var air := [0, 0]
	_add("ledge_coyote_jump", Vector3(12, 0.85, -12), -PI * 0.5, 120,
		func(t: int, p: BeanPawn) -> InputState:
			if p.is_on_floor():
				air[1] = 1
			elif t > 0 and air[1] == 1:
				air[0] += 1
			return inp(0, 1, "J" if air[0] == 3 else ""))
	# Other pawn in the way.
	_add("pawn_block", spawn, 0.0, 120, segs([[120, inp(0, 1)]]),
		{"blocker": Vector3(0, 0.05, 11.5)})
	# Death + respawn (2 s timer). Teleported first so respawn moves it back.
	_add("death_respawn", spawn, 0.0, 200, segs([[20, inp(0, 1)], [180, look(0.2, 0.0, inp(0, 1, "J"))]]),
		{"kill_at": 30})


# ------------------------------------------------------------ run loop

func _next_scenario() -> void:
	if pawn:
		pawn.queue_free()
		pawn = null
	for n in get_tree().root.get_children():
		if n.name == "Blocker":
			n.queue_free()
	if current >= 0:
		_flush()
	current += 1
	if current >= scenarios.size():
		print("[trace] wrote %d scenarios to %s" % [scenarios.size(), out_dir])
		get_tree().quit(0)
		return
	var sc: Dictionary = scenarios[current]
	tick = 0
	events = []
	lines = PackedStringArray()

	if sc.extra.has("blocker"):
		var b := BeanPawn.new()
		b.name = "Blocker"
		b.position = sc.extra.blocker
		b.add_child(InputSource.new())
		get_tree().root.add_child(b)

	pawn = BeanPawn.new()
	pawn.name = "Trace_" + sc.name
	pawn.position = sc.pos
	pawn.rotation.y = sc.yaw
	source = TraceSource.new()
	source.fn = sc.fn
	pawn.add_child(source)
	get_tree().root.add_child(pawn)
	pawn.set_spawn(pawn.global_transform)
	pawn.jumped.connect(func(): events.append({"jumped": true}))
	pawn.landed.connect(func(v): events.append({"landed": v}))
	pawn.slide_started.connect(func(): events.append({"slide_started": true}))
	pawn.died.connect(func(): events.append({"died": true}))
	pawn.respawned.connect(func(): events.append({"respawned": true}))

	var header := {
		"format": "godot_trace", "version": FORMAT_VERSION, "scenario": sc.name,
		"engine": Engine.get_version_info().string,
		"physics_engine": ProjectSettings.get_setting("physics/3d/physics_engine"),
		"tick_rate": Engine.physics_ticks_per_second,
		"spawn": {"pos": _v3(sc.pos), "yaw": sc.yaw},
		"extra": _jsonable(sc.extra),
		"tuning": Tuning.values,
		"pawn": {"radius": BeanPawn.RADIUS, "eye_from_top": BeanPawn.EYE_FROM_TOP,
			"floor_snap": pawn.floor_snap_length, "floor_max_angle": pawn.floor_max_angle,
			"safe_margin": pawn.safe_margin, "max_slides": pawn.max_slides,
			"floor_stop_on_slope": pawn.floor_stop_on_slope,
			"floor_constant_speed": pawn.floor_constant_speed,
			"floor_block_on_wall": pawn.floor_block_on_wall},
		"record": "one line per physics tick: input applied this tick, state after the tick",
	}
	lines.append(JSON.stringify(header, "", true, true))
	lines.append(JSON.stringify({"tick": -1, "state": _state()}, "", true, true))


func after_tick() -> void:
	if pawn == null or not pawn.is_inside_tree():
		return
	if not pawn.is_node_ready() or source.tick == 0:
		return   # pawn not simulated yet this frame
	var sc: Dictionary = scenarios[current]
	if sc.extra.has("kill_at") and tick == int(sc.extra.kill_at):
		pawn.global_position = Vector3(-15, 0.05, -15)
		events.append({"teleported": _v3(pawn.global_position)})
		pawn.health.take_damage(10000.0)
	if source.tick - 1 != tick:
		push_error("[trace] %s: source tick %d != recorded tick %d" % [sc.name, source.tick - 1, tick])
	var row := {
		"tick": tick,
		"input": pawn.current_input.to_array(),
		"state": _state(),
		"events": events,
	}
	lines.append(JSON.stringify(row, "", true, true))
	events = []
	tick += 1
	if tick >= int(sc.ticks):
		_next_scenario()


func _state() -> Dictionary:
	var p := pawn.global_position
	var v := pawn.velocity
	return {
		"pos": _v3(p), "vel": _v3(v),
		"yaw": pawn.yaw, "pitch": pawn.pitch,
		"crouch": pawn.crouch_amount, "height": pawn.get_height(),
		"floor": pawn.is_on_floor(), "wall": pawn.is_on_wall(), "ceiling": pawn.is_on_ceiling(),
		"floor_normal": _v3(pawn.get_floor_normal()) if pawn.is_on_floor() else null,
		"sprinting": pawn.is_sprinting, "sliding": pawn.is_sliding, "dead": pawn.is_dead(),
		"move_state": pawn.movement_state(),
		"slide_time": pawn._slide_time, "slide_cooldown": pawn._slide_cooldown,
		"coyote": pawn._coyote, "jump_buffer": pawn._jump_buffer, "air_time": pawn._air_time,
		"hp": pawn.health.current,
	}


func _flush() -> void:
	var sc: Dictionary = scenarios[current]
	var path := out_dir.path_join("%s.jsonl" % sc.name)
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		push_error("cannot write " + path)
		return
	f.store_string("\n".join(lines) + "\n")
	f.close()


static func _v3(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


static func _jsonable(d: Dictionary) -> Dictionary:
	var o := {}
	for k in d:
		o[k] = _v3(d[k]) if d[k] is Vector3 else d[k]
	return o
