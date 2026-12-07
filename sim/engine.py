"""Simulation clock: steps the console, shoppers, random events, and every robot,
and coordinates multi-robot movement via WHCA* spacetime reservations + single-cell lock."""
from __future__ import annotations

import os

from .asr import make_asr
from .bus import Bus
from .console import Console
from .events import RandomEvents
from .pathfinding import ReservationTable
from .people import CrowdManager
from .perception import make_detector
from .planner import make_planner
from .robots import ROLE_LABEL
from .world import (
    CELL_M, DIRT_KINDS, OBSTACLE_KINDS, World,
    available_layouts, load_default_scenario,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICK_S = 0.5  # simulated seconds per tick (robots move one 0.5 m cell per tick = 1 m/s)

DEFAULT_FLEET = [  # stepping order = right-of-way order
    {"id": "A1", "role": "arm", "battery": 90},
    {"id": "M1", "role": "mopper", "battery": 85},
    {"id": "S1", "role": "sweeper", "battery": 95},
    {"id": "S2", "role": "sweeper", "battery": 32},
]


class Simulation:
    def __init__(self, cfg=None, remap=False, layout=None):
        from .robots import Robot

        self.cfg = cfg or {}
        simcfg = self.cfg.get("sim", {})
        self.seed = simcfg.get("seed", 7)
        layout_name = layout or simcfg.get("layout", "supermarket")
        self.world = World(layout=layout_name)
        if simcfg.get("scenario", "default") == "default":
            load_default_scenario(self.world)

        # Physics options (off in bare Simulation() for deterministic unit tests; configured in config.toml)
        pcfg = self.cfg.get("physics", {})
        self.physics = {
            "wet_dry_ticks": int(pcfg.get("wet_dry_ticks", 0)),
            "liquid_spread": bool(pcfg.get("liquid_spread", False)),
            "spread_interval_ticks": int(pcfg.get("spread_interval_ticks", 140)),
            "track_contamination": bool(pcfg.get("track_contamination", False)),
        }

        # Wireless link (latency + optional packet loss / jitter / weak zones)
        ccfg = self.cfg.get("comms", {})
        self.bus = Bus(
            latency=simcfg.get("latency_ticks", 1),
            drop_rate=ccfg.get("drop_rate", 0.0),
            jitter=ccfg.get("jitter_ticks", 0),
            weak_zones=ccfg.get("weak_zones", []),
            weak_drop_rate=ccfg.get("weak_drop_rate", 0.25),
            seed=self.seed,
        )
        self.tick = 0

        # Dispatch & MAPF policies
        dcfg = self.cfg.get("dispatch", {})
        self.path_planner = dcfg.get("path_planner", "whca")  # whca | reactive
        self.reservations = ReservationTable(horizon=int(dcfg.get("whca_horizon", 12))) if self.path_planner == "whca" else None

        self.console = Console(self, make_planner(self.cfg.get("planner", {})), dispatch_cfg=dcfg)
        asr = make_asr(self.cfg.get("asr", {}))
        det_cfg = self.cfg.get("detector", {})
        detector = make_detector(det_cfg, self.seed)
        self.visual_obstacles = bool(det_cfg.get("visual_obstacles", False))

        fleet = self.cfg.get("robots") or DEFAULT_FLEET
        self.robots = []
        for i, spec in enumerate(fleet):
            dock = self.world.docks[i % len(self.world.docks)]
            self.robots.append(Robot(self, spec["id"], spec["role"], dock, spec["battery"],
                                     asr, detector, patience=max(2, 2 * (len(fleet) - i))))
        self.bus.zone_lookup = lambda rid: self.world.zone_of(self.robot(rid).pos) if self.robot(rid) else ""

        self.people = CrowdManager(self, self.cfg.get("people", {}))
        self.events = RandomEvents(self, self.cfg.get("events", {}))  # litter and spills while open
        self.occupied = {r.pos for r in self.robots}
        self.reserved = set()
        self.collisions = 0
        self.person_collisions = 0

        # [mapping] mode: given = known map; auto = load saved map or survey; explore = always survey
        mcfg = self.cfg.get("mapping", {})
        mode = mcfg.get("mode", "given")
        self.lidar = mode != "given"
        self.scan_source = None    # set by the Webots bridge: robot -> (free, hits, ends) from 3D lidar
        self.detect_source = None  # set by the Webots bridge: robot -> YOLO detections on map cells, or None
        default_map_file = "maps/supermarket.json" if self.world.layout_name == "supermarket" else f"maps/{self.world.layout_name}.json"
        map_file = os.path.join(ROOT, mcfg.get("file", default_map_file) if self.world.layout_name == "supermarket" else default_map_file)
        manual = mcfg.get("manual_zones", [])
        if mode == "auto" and os.path.exists(map_file) and not remap:
            self.console.load_map(map_file, manual)
        elif mode in ("auto", "explore"):
            self.console.start_mapping(map_file, manual)

    def robot(self, rid):
        return next((r for r in self.robots if r.id == rid), None)

    def set_path_planner(self, mode):
        self.path_planner = "whca" if mode == "whca" else "reactive"
        self.reservations = ReservationTable(horizon=12) if self.path_planner == "whca" else None

    def set_fault(self, rid, fault):
        r = self.robot(rid)
        if not r:
            return False
        if fault not in (None, "", "none", "stuck", "offline", "sensor", "battery_drain"):
            return False
        r.fault = None if fault in (None, "", "none") else fault
        if r.fault is None:
            r.state = "idle"
            if rid in self.console.faulted:
                old = self.console.faulted.pop(rid)
                self.console.last_seen[rid] = self.tick
                self.console._log("fault", f"{rid} 故障（{old}）已手動修復，重新加入排程")
        else:
            label = {"stuck": "底盤卡死", "offline": "通訊斷線", "sensor": "鏡頭感測異常", "battery_drain": "電池異常耗電"}[r.fault]
            self.console._log("fault", f"注入故障：{rid} → {label}")
            if r.fault == "stuck":
                self.console._mark_faulted(rid, "stuck")
        return True

    def edit_wall(self, cell, is_wall):
        """Map editor: add or remove an interior wall and update the shared occupancy map."""
        cell = tuple(cell)
        if is_wall and (cell in self.occupied or cell in self.people.cells()):
            return False
        if not self.world.set_wall(cell, is_wall):
            return False
        if is_wall:
            self.console.map.mark_wall([cell])
            self.console.known_dirt.pop(cell, None)
        else:
            self.console.map.mark_free([cell])
        return True

    def step(self):
        self.tick += 1
        self.bus.tick = self.tick
        self.world.prune_wet_floor(self.tick)
        if self.reservations is not None:
            self.reservations.prune(self.tick)
        self.people.step()
        self.events.step()
        self.console.step()
        self.reserved = set()
        for r in self.robots:
            r.step()
        if len({r.pos for r in self.robots}) < len(self.robots):
            self.collisions += 1
        if self.people.enabled and (self.occupied & self.people.cells()):
            self.person_collisions += 1

    def try_move(self, robot, cell):
        """Cell reservation: one robot per cell, first come (= higher right of way) first served."""
        if (cell in self.occupied or cell in self.reserved or self.world.blocked(cell)
                or (self.people.enabled and cell in self.people.cells())):
            return False
        self.occupied.discard(robot.pos)
        robot.pos = cell
        self.occupied.add(cell)
        self.reserved.add(cell)
        return True

    # ------------------------------------------------------------------ operator actions
    def hear(self, text, rid="S1"):
        r = self.robot(rid) or self.robots[0]
        return r.id, r.hear(text)

    def spawn(self, kind, sub, cell):
        cell = tuple(cell)
        if cell in self.occupied:
            return False
        if kind == "dirt":
            return self.world.add_dirt(cell, sub, tick=self.tick)
        if kind == "obstacle":
            return self.world.add_obstacle(cell, sub, tick=self.tick) is not None
        if kind == "person":
            return self.people.spawn_manual(cell, sub or "shopper")
        if kind == "wall":
            return self.edit_wall(cell, sub == "add")
        return False

    # ------------------------------------------------------------------ views
    def map_info(self):
        w = self.world
        return {
            "w": w.w, "h": w.h, "cell_m": CELL_M,
            "layout": w.layout_name, "layout_label": w.layout_label,
            "layouts": available_layouts(),
            "walls": sorted(w.walls),
            "zones": [{"name": n, "rect": list(r)} for n, (r, _) in w.zones.items()],
            "docks": w.docks, "drop_cells": w.drop_cells,
            "fleet": [{"id": r.id, "role": r.role, "label": ROLE_LABEL[r.role]} for r in self.robots],
            "dirt_kinds": DIRT_KINDS, "obstacle_kinds": OBSTACLE_KINDS,
            "floor_cells": sum(1 for x in range(w.w) for y in range(w.h) if w.is_floor((x, y))),
        }

    def snapshot(self):
        w, c = self.world, self.console
        open_tasks = sorted((t for t in c.tasks.values() if t.status in ("pending", "assigned")),
                            key=lambda t: (t.status != "assigned", -t.priority, t.created))
        recent = sorted((t for t in c.tasks.values() if t.status == "done" and t.kind != "patrol"),
                        key=lambda t: t.created)[-6:]
        return {
            "tick": self.tick,
            "time_s": round(self.tick * TICK_S, 1),
            "robots": [{
                "id": r.id, "role": r.role, "label": ROLE_LABEL[r.role], "x": r.pos[0], "y": r.pos[1],
                "battery": round(r.battery, 1),
                "water": None if r.water is None else round(r.water, 1),
                "dustbin": None if r.dustbin is None else round(r.dustbin, 1),
                "state": r.state, "mode": r.mode, "task": r.task["id"] if r.task else None,
                "carrying": r.carrying.kind if r.carrying else None, "path": r.path[:40],
                "scan": [[round(x, 1), round(y, 1)] for x, y in r.scan_ends[::2]] if self.lidar else [],
                "dock": r.dock, "heading": round(r.heading, 3), "view": sorted(r.view),
                "odometer_m": round(r.odometer * CELL_M, 1), "held": r.id in c.held,
                "fault": r.fault or c.faulted.get(r.id),
            } for r in self.robots],
            "people": self.people.snapshot(),
            "crowd_zones": self.people.crowd_by_zone(),
            "dirt": [{"x": d.cell[0], "y": d.cell[1], "kind": d.kind,
                      "known": c.known_dirt.get(d.cell, {}).get("label")} for d in w.dirt.values()],
            "wet_floor": [[cell[0], cell[1], until - self.tick]
                          for cell, until in w.wet_floor.items() if until > self.tick],
            "obstacles": [{"id": o.id, "x": o.cell[0], "y": o.cell[1], "kind": o.kind,
                           "known": o.id in c.known_obstacles, "stored": o.stored}
                          for o in w.obstacles.values() if o.cell],
            "no_go_core": sorted(c.no_go_core),
            "no_go_buffer": sorted(c.no_go_buffer),
            "custom_no_go": sorted(c.custom_no_go),
            "heatmap": [[cell[0], cell[1], cnt] for cell, cnt in c.heatmap.items()],
            "zone_heat": dict(c.zone_dirt_hits),
            "tasks": [{"id": t.id, "kind": t.kind, "role": t.role, "status": t.status, "assignee": t.assignee,
                       "title": t.title, "priority": t.priority, "remaining": len(t.waypoints),
                       "depends_on": t.depends_on, "source": t.source, "pinned": t.pinned}
                      for t in open_tasks + recent],
            "scheduled": [{"id": s["id"], "zone": s["zone"], "mode": s["mode"],
                           "in_s": round(max(0, s["due_tick"] - self.tick) * TICK_S, 1)}
                          for s in c.scheduled],
            "log": list(c.log)[-140:],
            "chat": list(c.chat),
            "backends": {"planner": c.planner.name, "asr": self.robots[0].asr.name,
                         "detector": "yolo（Webots 鏡頭）" if self.detect_source else self.robots[0].detector.name},
            "policies": {
                "patrol": c.patrol_policy,
                "dispatch": c.dispatch_policy,
                "path": self.path_planner,
                "people": self.people.enabled,
                "crowd_avoid": c.crowd_avoid,
                "liquid_spread": self.physics["liquid_spread"],
                "wet_dry": self.physics["wet_dry_ticks"] > 0,
            },
            "held": sorted(c.held),
            "avoid": sorted(c.avoid_kinds),
            "faulted": dict(c.faulted),
            "thinking": len(c._plans),
            "map": c.map_view(),
            "kpi": c.kpi_summary(),
            "telemetry": list(c.telemetry),
            "stats": {
                **c.stats,
                "dirt_left": len(w.dirt),
                "dirt_known": len(c.known_dirt),
                "collisions": self.collisions,
                "person_collisions": self.person_collisions,
                "events": {"on": self.events.enabled, "count": self.events.count, "spread": self.events.spread_count},
                "people_count": len(self.people.people),
                "messages": self.bus.sent,
                "dropped_messages": self.bus.dropped,
            },
        }
