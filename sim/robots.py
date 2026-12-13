"""Robot agents. Each robot carries its own microphone + ASR and camera + dirt/obstacle detector,
plans its own path with A* / WHCA* on the console's shared map, respects shoppers' social safety
distance, tracks battery/water/dustbin, and talks to the console only through the bus."""
from __future__ import annotations

import math

from .mapping import lidar_scan, make_rng
from .pathfinding import astar, chebyshev, coop_search, global_search, neighbors4, neighbors8
from .perception import view_cells

ROLE_LABEL = {"sweeper": "掃地機", "mopper": "拖地機", "arm": "障礙排除機"}
DRAIN = {"move": 0.12, "work": 0.2, "idle": 0.01}  # % per tick: a full charge lasts about 7 minutes of driving
HANDLE_TICKS = 4  # time for the arm to grasp or set down an obstacle
DUSTBIN_PER_CELL = 5.0  # % dustbin fill per swept dirt cell


class Robot:
    def __init__(self, sim, rid, role, cell, battery, asr, detector, patience):
        self.sim, self.id, self.role = sim, rid, role
        self.pos = self.dock = cell
        self.heading = -math.pi / 2  # grid frame (x east, y south): parked facing north, as in Webots
        self.view = set()            # cells the camera saw this tick
        self.battery = float(battery)
        self.water = 100.0 if role == "mopper" else None
        self.dustbin = 0.0 if role == "sweeper" else None
        self.asr, self.detector = asr, detector
        self.patience = patience  # ticks to wait for another robot before routing around it
        self.state = "idle"
        self.mode = "park"        # None | "park" (go home and wait) | "charge" (go home, unavailable until full)
        self.control_mode = "auto"  # "auto" | "teleop" (manual operator takeover with safety interlock)
        self.teleop_vel = (0.0, 0.0)  # optional (v, w) for Webots physics manual driving
        self.follow_target = None  # sweeper id when mopper is in tandem-follow mode
        self.yield_info = None     # {"reason": "robot"|"person", "other": id, "until": tick}
        self.last_search_explored = []
        self.last_search_stats = {"algo": "astar", "expanded": 0, "ms": 0.0}
        self.search_expansions = 0
        self.search_count = 0
        self.task = None
        self.path = []
        self.local_blocked = set()
        self.reported_dirt = {}   # cell -> label last sent to the console
        self.reported_obs = set()  # (obstacle id, cell)
        self.action, self.busy = None, 0
        self.carrying = None
        self.wait = 0
        self.odometer = 0
        self.yield_count = 0
        self.active_ticks = 0
        self.battery_used = 0.0
        self.wet_wheels = 0       # secondary contamination tracking if sweeper drives over wet spill
        self.fault = None         # None | "stuck" | "offline" | "sensor" | "battery_drain"
        self.scan_ends = []       # last lidar sweep, for the dashboard
        self._lidar_rng = make_rng(sim.seed, rid)

    # ------------------------------------------------------------------ comms
    def send(self, topic, **payload):
        self.sim.bus.send(self.id, "console", topic, payload)

    def hear(self, audio):
        """Microphone -> on-board ASR -> text to the console, tagged with where the robot is."""
        text = self.asr.transcribe(audio)
        self.send("voice_text", text=text, cell=self.pos, zone=self.sim.console.zone_of(self.pos))
        return text

    def status(self):
        return {
            "pos": self.pos,
            "battery": round(self.battery, 1),
            "water": None if self.water is None else round(self.water, 1),
            "dustbin": None if self.dustbin is None else round(self.dustbin, 1),
            "state": self.state,
            "mode": self.mode,
            "control_mode": self.control_mode,
            "follow_target": self.follow_target,
            "task": self.task["id"] if self.task else None,
            "carrying": self.carrying.id if self.carrying else None,
            "fault": self.fault,
        }

    def teleop_move(self, dx, dy):
        """Move one grid cell manually when in TELEOP mode (respects walls, obstacles, robots, people)."""
        if self.control_mode != "teleop" or self.fault in ("offline", "stuck"):
            return False, "機器人不在 TELEOP 手動模式或處於異常狀態"
        dx = max(-1, min(1, int(dx)))
        dy = max(-1, min(1, int(dy)))
        if dx == 0 and dy == 0:
            self.teleop_vel = (0.0, 0.0)
            return True, "原地停止"
        nxt = (self.pos[0] + dx, self.pos[1] + dy)
        self.heading = math.atan2(dy, dx)
        if not self.sim.world.in_bounds(nxt) or self.sim.world.blocked(nxt):
            return False, "前方有牆壁或障礙物"
        if self.sim.try_move(self, nxt):
            self.path = []
            self.odometer += 1
            self.state = "teleop"
            self._drain("move")
            if self.sim.reservations:
                self.sim.reservations.reserve_path(self.id, self.pos, [], self.sim.tick, hold=2)
            self._check_wheel_tracking()
            return True, f"移動至 {nxt}"
        return False, "前方有其他機器人或顧客，安全避讓禁止碰撞"

    def teleop_action(self):
        """Manual work trigger in TELEOP mode: clean adjacent dirt, or grasp/place adjacent obstacle."""
        if self.control_mode != "teleop" or self.fault in ("offline", "stuck"):
            return False, "機器人不在 TELEOP 手動模式"
        if self.role in ("sweeper", "mopper"):
            cleaned = self._clean_here()
            if cleaned:
                self._drain("work")
                return True, f"手動清理 {len(cleaned)} 格"
            return False, "周圍沒有適合本機清理的髒污"
        # Arm robot: grasp nearby movable obstacle or place carried obstacle on an adjacent free cell
        w = self.sim.world
        if self.carrying:
            cands = [n for n in neighbors4(self.pos) if w.is_floor(n) and not w.blocked(n) and n not in self.sim.occupied]
            if not cands:
                return False, "周圍沒有可放置障礙物的空位"
            drop = cands[0]
            oid = self.carrying.id
            w.place(oid, drop)
            self.carrying = None
            self.sim.console.known_obstacles[oid] = {
                "cell": drop, "kind": w.obstacles[oid].kind,
                "movable": w.obstacles[oid].movable, "stored": drop in w.drop_cells,
            }
            self.sim.console._refresh_no_go()
            self._drain("work")
            return True, f"已放下障礙物至 {drop}"
        for n in neighbors8(self.pos):
            oid = w.obstacle_cells.get(n)
            if oid is not None and w.obstacles[oid].movable:
                self.carrying = w.pick(oid)
                self.local_blocked.discard(n)
                self.sim.console.known_obstacles.pop(oid, None)
                self.sim.console._refresh_no_go()
                self._drain("work")
                return True, f"已夾起 {n} 的障礙物"
        return False, "周圍沒有可夾取的障礙物"

    def _on_message(self, m):
        if m.topic == "assign":
            self.task = dict(m.payload["task"])
            self.task["waypoints"] = [tuple(w) for w in self.task.get("waypoints", [])]
            self.task.setdefault("phase", "approach")
            self.mode, self.path, self.wait = None, [], 0
        elif m.topic == "cancel":
            if self.task and self.task["id"] == m.payload["task"] and not self.carrying:
                self.task, self.path = None, []
        elif m.topic == "dock":
            if not self.carrying:
                self.task, self.path, self.mode = None, [], "charge"
        elif m.topic == "hold":  # stop where you are (an arm still sets down what it is carrying)
            if not self.carrying:
                self.task, self.path, self.mode = None, [], None
        elif m.topic == "park":
            if not self.task and self.mode != "charge":
                self.mode = "park"

    # ------------------------------------------------------------------ main loop
    def step(self):
        if self.fault == "offline":
            # Radio/power offline: neither receives messages nor sends heartbeats
            self.state = "fault"
            self.path = []
            return
        for m in self.sim.bus.receive(self.id):
            self._on_message(m)
        if self.fault == "stuck":
            self.state = "fault"
            self._drain("idle")
            if self.sim.reservations:
                self.sim.reservations.reserve_path(self.id, self.pos, [], self.sim.tick, hold=2)
            self.send("status", **self.status())
            return
        self._perceive()
        if self.sim.lidar:
            self._scan()
        if self.yield_info and self.sim.tick > self.yield_info.get("until", 0):
            self.yield_info = None
        if self.control_mode == "teleop":
            self.state = "teleop"
            self.follow_target = None
            self.path = []
            self._drain("idle")
            if self.sim.reservations:
                self.sim.reservations.reserve_path(self.id, self.pos, [], self.sim.tick, hold=2)
            self.send("status", **self.status())
            return
        if self.busy:
            self._work_tick()
            self.active_ticks += 1
        elif self.mode and self.pos == self.dock:
            self.follow_target = None
            self._at_dock()
        else:
            goal = self._goal()
            if goal is None:
                # Tandem sweeper-mopper follow mode: shadow an active sweeper & mop fresh wet residue
                tandem_goal = self._tandem_goal()
                if tandem_goal is not None:
                    cleaned = self._clean_here()
                    if cleaned:
                        self.busy, self.action, self.state = len(cleaned), "clean", "cleaning"
                        self.active_ticks += 1
                    elif self.pos in tandem_goal:
                        self.state = "idle"
                        self._drain("idle")
                        if self.sim.reservations:
                            self.sim.reservations.reserve_path(self.id, self.pos, [], self.sim.tick, hold=1)
                    else:
                        self._move_toward(tandem_goal)
                        if self.state == "moving":
                            self.active_ticks += 1
                else:
                    self.follow_target = None
                    self.state = "idle"
                    self._drain("idle")
                    if self.sim.reservations:
                        self.sim.reservations.reserve_path(self.id, self.pos, [], self.sim.tick, hold=1)
            elif self.pos in goal:
                self._arrive()
                self.active_ticks += 1
            else:
                self._move_toward(goal)
                if self.state in ("moving", "cleaning", "grasping", "placing"):
                    self.active_ticks += 1
        self.send("status", **self.status())

    def _drain(self, kind):
        mult = 4.0 if self.fault == "battery_drain" else 1.0
        used = DRAIN[kind] * mult
        prev = self.battery
        self.battery = max(0.0, self.battery - used)
        self.battery_used += prev - self.battery

    # ------------------------------------------------------------------ perception
    def _perceive(self):
        w = self.sim.world
        in_view = []
        obs_in_view = []
        self.view = view_cells(w, self.pos, self.heading)
        if self.fault == "sensor":
            return  # degraded camera/vision sensor sees nothing until repaired
        for c in self.view:
            d = w.dirt.get(c)
            if d:
                in_view.append(d)
            else:
                self.reported_dirt.pop(c, None)
            oid = w.obstacle_cells.get(c)
            if oid:
                obs_in_view.append(w.obstacles[oid])
            else:
                self.local_blocked.discard(c)

        # Dirt & obstacle detection: Webots YOLO (multi-class or dirt-only) vs 2D SimDetector
        if self.sim.detect_source:
            raw_dets = self.sim.detect_source(self) or []
            dirt_dets = [d for d in raw_dets if getattr(d, "category", "dirt") == "dirt"]
            vis_obs = [d for d in raw_dets if getattr(d, "category", "dirt") == "obstacle"]
        else:
            dirt_dets = self.detector.detect(self.pos, in_view)
            vis_obs = self.detector.detect_obstacles(self.pos, obs_in_view) if self.sim.visual_obstacles else []

        # Report obstacles: if visual obstacle mode is active (7-class YOLO or 2D visual_obstacles),
        # match projected detections to obstacles; otherwise report obstacles seen in camera view.
        if self.sim.visual_obstacles and (vis_obs or self.sim.detect_source):
            for od in vis_obs:
                oid = w.obstacle_cells.get(od.cell)
                if oid is None:
                    # Allow 1-cell projection tolerance when matching to a real obstacle
                    oid = next((w.obstacle_cells[n] for n in neighbors8(od.cell) if n in w.obstacle_cells), None)
                if oid is not None:
                    o = w.obstacles[oid]
                    cell = o.cell
                    self.local_blocked.add(cell)
                    if (oid, cell) not in self.reported_obs:
                        self.reported_obs.add((oid, cell))
                        self.send("obstacle_detected", oid=oid, cell=cell, kind=od.label if od.near else o.kind,
                                  movable=o.movable, stored=o.stored)
        else:
            for o in obs_in_view:
                c = o.cell
                if c is None:
                    continue
                self.local_blocked.add(c)
                if (o.id, c) not in self.reported_obs:
                    self.reported_obs.add((o.id, c))
                    self.send("obstacle_detected", oid=o.id, cell=c, kind=o.kind,
                              movable=o.movable, stored=o.stored)

        # Close look: console believes there is dirt right next to me, but there is none -> withdraw
        absent = [c for c in [self.pos] + neighbors8(self.pos)
                  if c in self.sim.console.known_dirt and c not in w.dirt]
        if absent:
            self.send("no_dirt", cells=absent)
        for det in dirt_dets:
            if self.reported_dirt.get(det.cell) != det.label:
                self.reported_dirt[det.cell] = det.label
                self.send("dirt_detected", cell=det.cell, label=det.label,
                          conf=det.confidence, near=det.near)

    def _scan(self):
        """Lidar sweep -> free and hit cells to the console, which fuses every robot's scans into one map."""
        if self.sim.scan_source:  # Webots: the robot's real 3D lidar
            scan = self.sim.scan_source(self)
            if scan is None:
                return  # no new sweep since the last tick
            free, hits, self.scan_ends = scan
        else:                     # 2D simulation: ray casting on the grid
            free, hits, self.scan_ends = lidar_scan(self.sim.world, self.pos, self._lidar_rng)
        self.send("scan", free=list(free), hits=list(hits))

    # ------------------------------------------------------------------ goals and motion
    def _goal(self):
        if self.mode:
            return {self.dock}
        t = self.task
        if not t:
            return None
        if t["kind"] == "clear":
            if t["phase"] == "approach":
                o = self.sim.world.obstacles.get(t["obstacle_id"])
                if not o or o.cell is None or o.cell != tuple(t["target"]):
                    self._finish(note="障礙物已不在原位")
                    return None
                goals = {n for n in neighbors4(o.cell) if self._passable(n)}
                return goals or None
            return {tuple(t["drop"])}
        while t["waypoints"] and t["kind"] != "patrol" and self._covered(t["waypoints"][0]):
            t["waypoints"].pop(0)  # spot already cleaned while passing
        if not t["waypoints"]:
            self._finish()
            return None
        return {t["waypoints"][0]}

    def _covered(self, cell):
        # only spot tasks: their waypoints are the dirt cells themselves; zone waypoints are sweep centres
        return (chebyshev(cell, self.pos) <= 1 and self.task["kind"] in ("sweep", "mop")
                and not self.task.get("zone") and not self._dirty_for_me(cell))

    def _dirty_for_me(self, cell):
        d = self.sim.world.dirt.get(cell)
        if not d:
            return False
        return d.kind in ("dry", "mixed") if self.role == "sweeper" else d.kind == "wet"

    def _known_blocked(self, c):
        con = self.sim.console
        if c in self.local_blocked or c in con.no_go_core:
            return True
        # Temporary custom forbidden zones (construction/safety cordon) block all robots unless already inside
        if c in con.custom_no_go and c != self.pos:
            return True
        return False

    def _passable(self, c):
        # plan only on what the shared map knows is floor (unknown space and walls are off limits)
        return self.sim.console.map.is_free(c) and not self._known_blocked(c)

    def _hazard_cost(self, c):
        cost = 0
        con = self.sim.console
        if self.role != "arm" and c in con.no_go_buffer:
            cost += 8
        # Freshly mopped slippery floor: non-moppers softly avoid while drying
        if self.role != "mopper" and self.sim.world.is_wet_floor(c, self.sim.tick):
            cost += 6
        # Social safety buffer around shoppers
        if self.sim.people.enabled:
            for p in self.sim.people.people:
                dist = chebyshev(c, p.pos)
                if dist == 0:
                    cost += 25
                elif dist == 1:
                    cost += 10
        return cost

    def _tandem_goal(self):
        """Tandem leader-follower cleaning: when enabled, idle mopper trails an active sweeper."""
        con = self.sim.console
        if (self.role != "mopper" or not getattr(con, "tandem_follow", False)
                or self.mode is not None or self.task is not None
                or self.id in con.held or self.id in con.faulted
                or con.phase == "exploring"):
            return None
        if self.battery < 30 or (self.water is not None and self.water < 20):
            return None
        # Prefer a sweeper actively sweeping/patrolling out on the floor (especially near mixed/wet dirt)
        candidates = [
            r for r in self.sim.robots
            if r.role == "sweeper" and r.fault is None and r.control_mode == "auto"
            and r.mode is None and r.task is not None and r.pos != r.dock
        ]
        if not candidates:
            return None
        leader = min(candidates, key=lambda r: (
            0 if r.task and r.task.get("kind") == "sweep" else 1,
            abs(r.pos[0] - self.pos[0]) + abs(r.pos[1] - self.pos[1]),
        ))
        self.follow_target = leader.id
        # Opportunistically clean any adjacent wet cell right beside us
        if any(self._dirty_for_me(c) for c in [self.pos] + neighbors8(self.pos)):
            return {self.pos}
        # Otherwise target passable ring 2..3 cells behind/around leader
        dist = chebyshev(self.pos, leader.pos)
        if 2 <= dist <= 3:
            return {self.pos}
        ring = {
            (leader.pos[0] + dx, leader.pos[1] + dy)
            for dx in range(-3, 4) for dy in range(-3, 4)
            if 2 <= max(abs(dx), abs(dy)) <= 3
            and self._passable((leader.pos[0] + dx, leader.pos[1] + dy))
        }
        return ring or None

    def _replan(self, goal, avoid_robots=False):
        others = {r.pos for r in self.sim.robots if r is not self} if avoid_robots else set()
        people_cells = self.sim.people.cells() if self.sim.people.enabled else set()

        def can_walk(c):
            return self._passable(c) and c not in others and c not in people_cells

        algo = getattr(self.sim, "global_planner", "astar")
        track = bool(getattr(self.sim, "track_search", False))
        if self.sim.path_planner == "whca" and self.sim.reservations is not None:
            path, stats = coop_search(
                self.pos, goal, can_walk, self.sim.reservations, self.id,
                self.sim.tick, extra_cost=self._hazard_cost, algo=algo, track_explored=track,
            )
            if path is not None:
                self.sim.reservations.reserve_path(self.id, self.pos, path, self.sim.tick)
        else:
            path, stats = global_search(
                self.pos, goal, can_walk, extra_cost=self._hazard_cost, algo=algo, track_explored=track,
            )
        self.last_search_stats = {"algo": stats["algo"], "expanded": stats["expanded"], "ms": stats["ms"]}
        self.last_search_explored = stats["explored"] if track else []
        if stats["expanded"] > 0:
            self.search_expansions += stats["expanded"]
            self.search_count += 1
        return path

    def _move_toward(self, goal):
        need_replan = (not self.path or self.path[-1] not in goal
                       or (self.path[0] != self.pos and not self._passable(self.path[0])))
        if not need_replan and self.sim.path_planner == "whca" and self.sim.reservations is not None:
            # Check if a higher-priority robot newly reserved our next spacetime step
            if self.sim.reservations.conflict(self.id, self.pos, self.path[0], self.sim.tick):
                need_replan = True
        if need_replan:
            self.path = self._replan(goal)
            if self.path is None:
                self.path = []
                self._unreachable()
                return
        if not self.path:
            return
        nxt = self.path[0]
        # Explicit WHCA* wait-in-place step
        if nxt == self.pos:
            self.path.pop(0)
            self.state = "waiting"
            self.yield_count += 1
            near_peer = next((r.id for r in self.sim.robots if r is not self and chebyshev(r.pos, self.pos) <= 2), None)
            self.yield_info = {"reason": "robot", "other": near_peer or "他車", "until": self.sim.tick + 4}
            self._drain("idle")
            if self.sim.reservations:
                self.sim.reservations.reserve_path(self.id, self.pos, self.path, self.sim.tick)
            return
        here = self.pos
        # Respect shoppers: never collide with a person
        if self.sim.people.enabled and nxt in self.sim.people.cells():
            self.wait += 1
            self.state = "waiting"
            self.sim.people.person_yields += 1
            who_p = next((p.id for p in self.sim.people.people if p.pos == nxt), "顧客")
            self.yield_info = {"reason": "person", "other": who_p, "until": self.sim.tick + 4}
            self._drain("idle")
            if self.wait >= 2:
                detour = self._replan(goal, avoid_robots=True)
                if detour:
                    self.path = detour
                self.wait = 0
            return
        if self.sim.try_move(self, nxt):
            self.heading = math.atan2(nxt[1] - here[1], nxt[0] - here[0])
            self.path.pop(0)
            self.wait = 0
            self.odometer += 1
            self.state = "moving"
            self._drain("move")
            if self.sim.reservations:
                self.sim.reservations.reserve_path(self.id, self.pos, self.path, self.sim.tick)
            self._check_wheel_tracking()
            return
        self.wait += 1
        self.state = "waiting"
        self.yield_count += 1
        blocker = next((r.id for r in self.sim.robots if r.pos == nxt), None)
        if blocker:
            self.yield_info = {"reason": "robot", "other": blocker, "until": self.sim.tick + 4}
        self._drain("idle")
        if self.wait >= self.patience:
            detour = self._replan(goal, avoid_robots=True)
            if detour:
                self.path = detour
                self.send("yield", to=blocker, cell=nxt)
            self.wait = 0

    def _check_wheel_tracking(self):
        """Secondary contamination: sweeper driving over uncleaned wet dirt can track liquid nearby."""
        if self.role != "sweeper" or not self.sim.physics.get("track_contamination", False):
            return
        w = self.sim.world
        d = w.dirt.get(self.pos)
        if d and d.kind == "wet":
            self.wet_wheels = 1
            return
        if self.wet_wheels > 0 and self.pos not in w.dirt and self.pos not in w.docks:
            self.wet_wheels -= 1
            if len(w.dirt) < self.sim.events.max_dirt:
                w.add_dirt(self.pos, "wet", tick=self.sim.tick)

    def _unreachable(self):
        t = self.task
        if self.mode or not t:
            return
        if t["kind"] == "clear":
            self.send("skipped", task=t["id"], cell=t["target"])
            self.task = None
        elif t["waypoints"]:
            cell = t["waypoints"].pop(0)
            self.send("skipped", task=t["id"], cell=cell)
            self.send("progress", task=t["id"], waypoints=t["waypoints"])

    # ------------------------------------------------------------------ work
    def _arrive(self):
        t = self.task
        if t["kind"] == "clear":
            self.action = "grasp" if t["phase"] == "approach" else "place"
            self.busy = HANDLE_TICKS
            self.state = "grasping" if self.action == "grasp" else "placing"
            return
        t["waypoints"].pop(0)
        do_clean = t["kind"] in ("sweep", "mop", "patrol") or (t["kind"] == "goto" and t.get("clean_around"))
        cleaned = self._clean_here() if do_clean else []
        self.send("progress", task=t["id"], waypoints=t["waypoints"])
        if cleaned:
            self.busy, self.action, self.state = len(cleaned), "clean", "cleaning"

    def _clean_here(self):
        w = self.sim.world
        done, residue = [], []
        if self.role == "arm":
            return done
        dry_ticks = int(self.sim.physics.get("wet_dry_ticks", 0))
        for c in [self.pos] + neighbors8(self.pos):
            d = w.dirt.get(c)
            if not d:
                continue
            if self.role == "sweeper" and d.kind == "dry" and (self.dustbin is None or self.dustbin < 99.0):
                created = d.created
                del w.dirt[c]
                if self.dustbin is not None:
                    self.dustbin = min(100.0, self.dustbin + DUSTBIN_PER_CELL)
                done.append((c, created))
            elif self.role == "sweeper" and d.kind == "mixed" and (self.dustbin is None or self.dustbin < 99.0):
                d.kind = "wet"  # solids swept up, liquid left behind for the mopper
                if self.dustbin is not None:
                    self.dustbin = min(100.0, self.dustbin + DUSTBIN_PER_CELL)
                residue.append(c)
            elif self.role == "mopper" and d.kind == "wet" and self.water >= 2:
                created = d.created
                del w.dirt[c]
                self.water -= 2
                if dry_ticks > 0:
                    w.mark_wet_floor(c, self.sim.tick + dry_ticks)
                done.append((c, created))
        if done:
            self.send("dirt_cleaned", cells=[c for c, _ in done], created=[cr for _, cr in done])
        if residue:
            self.send("residue", cells=residue)
        return [c for c, _ in done] + residue

    def _work_tick(self):
        self.busy -= 1
        self._drain("work")
        if self.busy:
            return
        t, w = self.task, self.sim.world
        if t is None:  # task was withdrawn (sent home) mid-grasp
            self.action, self.state = None, "moving"
            return
        if self.action == "grasp":
            o = w.obstacles.get(t["obstacle_id"])
            if o and o.cell and chebyshev(o.cell, self.pos) <= 1:
                self.carrying = w.pick(o.id)
                self.local_blocked.discard(tuple(t["target"]))
                self.send("picked", task=t["id"], oid=o.id)
                t["phase"] = "carry"
                self.path = []
            else:
                self._finish(note="障礙物已不在原位")
        elif self.action == "place":
            drop = tuple(t["drop"])
            if w.blocked(drop):  # someone put something there meanwhile: use the nearest free drop cell
                free = [c for c in w.drop_cells if not w.blocked(c)]
                if free:
                    t["drop"] = min(free, key=lambda c: chebyshev(c, self.pos))
                self.action, self.path, self.state = None, [], "moving"
                return
            w.place(self.carrying.id, drop)
            self.send("placed", task=t["id"], oid=self.carrying.id, cell=drop)
            self.carrying = None
            self._finish()
        self.action = None
        if self.state in ("cleaning", "grasping", "placing"):
            self.state = "moving"

    def _finish(self, note=""):
        if self.task:
            self.send("done", task=self.task["id"], note=note)
        self.task, self.path = None, []

    def _at_dock(self):
        self.battery = min(100.0, self.battery + 2.0)
        if self.water is not None:
            self.water = min(100.0, self.water + 5.0)
        if self.dustbin is not None:
            self.dustbin = max(0.0, self.dustbin - 20.0)
        full = (self.battery >= 95
                and (self.water is None or self.water >= 95)
                and (self.dustbin is None or self.dustbin <= 5))
        if self.mode == "charge" and full:
            self.mode = "park"
            self.send("charged")
        self.state = "charging" if self.mode == "charge" or not full else "idle"
