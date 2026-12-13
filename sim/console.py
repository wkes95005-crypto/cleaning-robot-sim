"""Central console (中控台), running on the laptop.

It owns the shared map (dirt, obstacles, custom zones, temporary no-go areas, learned dirt heatmap)
and the task board, sends voice commands (with multi-turn context) to the LLM planner, dispatches
tasks using real-path / urgency / energy-aware costing and adaptive hotspot patrol, monitors robot
heartbeats for fault recovery, and collects MTTD/MTTR KPI telemetry.
"""
from __future__ import annotations

import itertools
import json
import math
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .agent import AgentController
from .mapping import OccupancyMap, bfs_distances
from .pathfinding import chebyshev, neighbors8
from .robots import ROLE_LABEL
from .world import (
    CELL_M, DIRT_KINDS, OBSTACLE_KINDS, ZONES,
    coverage_waypoints, rect_cells, resolve_zone,
)

LOW_BATTERY = 20     # send home to charge below this
READY_BATTERY = 30   # don't hand out new work below this
LOW_WATER = 10
HIGH_DUSTBIN = 90    # send sweeper home to empty dustbin at/above this
READY_DUSTBIN = 80
CHECKED_CLEAN_TICKS = 600  # after a close look found no dirt, ignore far-away reports there for 5 minutes
EXPLORE_LIMIT = 2400  # ticks (20 minutes): stop exploring even if some frontier is never reached
HEARTBEAT_TIMEOUT = 15  # ticks without status -> robot considered offline
MODE_LABEL = {"sweep": "掃地", "mop": "拖地", "sweep_then_mop": "先掃後拖"}
SLIP_HAZARD_ZONES = {"入口", "收銀區", "生鮮區"}


@dataclass
class Task:
    id: str
    kind: str        # sweep | mop | patrol | clear | explore
    role: str        # which robot type can do it
    priority: int    # 3 requested obstacle removal / urgent, 2 voice command / found obstacle, 1 spot clean, 0 patrol
    title: str = ""
    waypoints: list = field(default_factory=list)
    zone: str | None = None          # set for zone tasks: they cover every dirt cell in the zone
    cells: set = field(default_factory=set)  # dirt cells a spot task was created for
    depends_on: list = field(default_factory=list)
    status: str = "pending"          # pending | assigned | done | cancelled
    assignee: str | None = None
    source: str = "auto"             # auto | voice
    obstacle_id: int | None = None
    target: tuple | None = None
    drop: tuple | None = None
    created: int = 0
    hold_until: int = 0              # don't retry before this tick (target was unreachable)
    pinned: str | None = None        # only this robot may take it (a command spoken to that robot)
    clean_around: bool = False       # for goto tasks: clean adjacent dirt upon arrival

    def payload(self):
        return {"id": self.id, "kind": self.kind, "waypoints": list(self.waypoints), "zone": self.zone,
                "obstacle_id": self.obstacle_id, "target": self.target, "drop": self.drop,
                "clean_around": self.clean_around}

    def covers(self, cell, zone_of):
        if self.zone and self.kind in ("sweep", "mop"):
            return zone_of(cell) == self.zone
        return cell in self.cells


def clusters(cells, gap=3):
    """Group dirt cells that are within `gap` of each other into one spot task."""
    groups = []
    for c in sorted(cells):
        near = [g for g in groups if any(chebyshev(c, o) <= gap for o in g)]
        merged = [c] + [o for g in near for o in g]
        groups = [g for g in groups if g not in near] + [merged]
    return [sorted(g) for g in groups]


def nearest_first(start, cells):
    rest, out, cur = list(cells), [], start
    while rest:
        nxt = min(rest, key=lambda c: abs(c[0] - cur[0]) + abs(c[1] - cur[1]))
        rest.remove(nxt)
        out.append(nxt)
        cur = nxt
    return out


class Console:
    def __init__(self, sim, planner, dispatch_cfg=None, planner_cfg=None):
        dcfg = dispatch_cfg or {}
        self.sim = sim
        self.planner = planner
        self.dispatch_policy = dcfg.get("cost_policy", "smart")       # smart | manhattan
        self.patrol_policy = dcfg.get("patrol_policy", "adaptive")    # adaptive | round_robin
        self.crowd_avoid = bool(dcfg.get("crowd_avoid", True))
        self.tandem_follow = bool(dcfg.get("tandem_follow", False))   # M1 trails active sweeper
        self.self_heal = bool(dcfg.get("self_heal", True))            # autonomous closed-loop recovery

        self.tasks = {}
        self._ids = itertools.count(1)
        self.known_dirt = {}        # cell -> {"label", "conf"}
        self.known_obstacles = {}   # obstacle id -> {"cell", "kind", "movable", "stored"}
        self.no_go_core = set()     # obstacle cells: nobody drives through
        self.no_go_buffer = set()   # around hazards (e.g. cables): cleaning robots strongly avoid
        self.avoid_kinds = {"cable"}
        self.forbidden_zones = {}   # name -> rect (temporary construction/safety cordons)
        self.custom_no_go = set()   # cells inside any forbidden_zones
        self.custom_zones = set()   # user-defined extra zone names beyond layout defaults

        self.status = {}
        self.last_seen = {}         # rid -> tick of last status received
        self.faulted = {}           # rid -> reason ("offline" | "stuck" | "sensor" | ...)
        self.log = deque(maxlen=500)
        self.unreachable = {}       # cell -> tick before which it is not retried
        self.held = set()           # robots told to stop / go home; they get no work until told again
        self.chat = deque(maxlen=300)  # per-robot conversation shown on the dashboard
        self.dialog_pending = {}    # rid -> pending clarification dict from previous turn
        self.scheduled = []         # delayed voice commands waiting for due_tick
        self._sched_ids = itertools.count(1)

        self.auto_patrol = True
        self._patrol_next = 0
        self._sent = {}             # (robot, topic) -> tick, to avoid repeating dock / park orders
        self._last_yield = {}
        self._recent_yield_ticks = deque(maxlen=60)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._plans = []            # (future, robot id, zone, cell) while the LLM is thinking
        self.drop_reserved = set()
        self.stats = {"cleaned": 0, "obstacles_cleared": 0, "commands": 0, "fault_recoveries": 0, "self_heals": 0}
        inferred_pcfg = dict(planner_cfg or {})
        if "backend" not in inferred_pcfg:
            inferred_pcfg["backend"] = "rule" if getattr(planner, "synchronous", True) else "ollama"
        if "model" not in inferred_pcfg and hasattr(planner, "model"):
            inferred_pcfg["model"] = planner.model
        if "url" not in inferred_pcfg and hasattr(planner, "url"):
            inferred_pcfg["url"] = planner.url
        self.agent = AgentController(self, inferred_pcfg)

        # Learned dirt heatmap & adaptive patrol stats
        self.heatmap = {}           # cell -> int sighting count
        self.zone_dirt_hits = {}    # zone -> int dirt cells discovered
        self.zone_patrol_visits = {}  # zone -> int patrols started
        self.zone_last_patrol = {}  # zone -> last tick patrolled
        self.total_patrols = 0

        # KPI tracking (MTTD, MTTR, telemetry history for dashboard charts)
        self.mttd_samples = []      # detection delay in ticks
        self.mttr_samples = []      # resolution (clean) delay in ticks
        self.telemetry = deque(maxlen=300)

        # Shared map: default finished survey from the active world layout
        self.map = OccupancyMap.from_world(sim.world)
        self.zones = {name: rect for name, (rect, _) in sim.world.zones.items()}
        self.pending_zones = []     # zones an operator still has to draw on the finished map
        self.phase = "given"        # given | exploring | done
        self.map_file = None
        self._zone_map = None
        self._explore_start = 0
        self._no_frontier = 0
        self._milestone = 0
        self.closure = 0.0
        self.frontier_cells = []
        self.manual_zones = []
        self.checked_clean = {}     # cell -> tick until which far-away dirt reports there are ignored
        self._explore_logged = {}

    # ------------------------------------------------------------------ helpers
    @property
    def tick(self):
        return self.sim.tick

    def _log(self, cat, text):
        self.log.append({"tick": self.tick, "cat": cat, "text": text})

    def _send(self, rid, topic, **payload):
        self.sim.bus.send("console", rid, topic, payload)

    def _new_task(self, **kw):
        t = Task(id=f"T{next(self._ids):03d}", created=self.tick, **kw)
        self.tasks[t.id] = t
        return t

    def _where(self, cell):
        return f"{self.zone_of(cell)}{tuple(cell)}"

    # ------------------------------------------------------------------ zones on the shared map
    def zone_of(self, c):
        if self._zone_map is None:
            self._zone_map = {}
            base = list(self.sim.world.zones)
            ordered = [n for n in base if n in self.zones] + [n for n in self.zones if n not in base]
            for name in ordered:
                for cell in rect_cells(*self.zones[name]):
                    self._zone_map.setdefault(cell, name)
        return self._zone_map.get(tuple(c), "通道")

    def zone_cells(self, name):
        if name not in self.zones:
            return []
        return [c for c in rect_cells(*self.zones[name]) if self.zone_of(c) == name and self.map.is_free(c)]

    def current_task(self, rid):
        return next((t for t in self.tasks.values() if t.status == "assigned" and t.assignee == rid), None)

    def _once(self, rid, topic, every=5):
        """True if `topic` wasn't sent to `rid` in the last `every` ticks (status reports lag by a tick)."""
        last = self._sent.get((rid, topic), -999)
        if self.tick - last < every:
            return False
        self._sent[(rid, topic)] = self.tick
        return True

    # ------------------------------------------------------------------ main loop
    def step(self):
        for m in self.sim.bus.receive("console"):
            getattr(self, "_on_" + m.topic)(m.sender, **m.payload)
        if self.phase == "exploring":
            self._explore()
        self._collect_plans()
        self._process_scheduled()
        self._check_heartbeats()
        self._check_energy()
        if self.phase != "exploring":
            if self.tick % 5 == 0:
                self._reconcile()
            self._dispatch()
        self._park_idle()
        if self.tick % 4 == 0:
            self._record_telemetry()

    def _record_telemetry(self):
        avg_bat = sum(r.battery for r in self.sim.robots) / max(1, len(self.sim.robots))
        self.telemetry.append({
            "t": round(self.tick * 0.5, 1),
            "dirt_left": len(self.sim.world.dirt),
            "dirt_known": len(self.known_dirt),
            "cleaned": self.stats["cleaned"],
            "avg_battery": round(avg_bat, 1),
            "people": len(self.sim.people.people),
        })

    # ------------------------------------------------------------------ messages from robots
    def _on_status(self, rid, **st):
        self.status[rid] = st
        self.last_seen[rid] = self.tick
        fault = st.get("fault")
        if fault in ("stuck", "offline"):
            if rid not in self.faulted:
                self._mark_faulted(rid, fault)
        elif rid in self.faulted and fault is None:
            old = self.faulted.pop(rid)
            self._log("fault", f"{rid} 故障（{old}）已排除，恢復上線")
        if self.phase != "given":
            self.map.mark_free([tuple(st["pos"])])  # where a robot stands is floor

    def _on_scan(self, rid, free, hits):
        hits = [tuple(h) for h in hits]
        if self.phase != "exploring":
            hits = [h for h in hits if not self.map.is_free(h)]
        self.map.update(map(tuple, free), hits)

    def _on_voice_text(self, rid, text, cell, zone):
        self.stats["commands"] += 1
        self.chat.append({"tick": self.tick, "robot": rid, "from": "user", "text": text})
        self._log("voice", f"{rid} 麥克風收音，機上 ASR 轉文字：「{text}」（位置：{zone}）")
        self.agent.submit(rid, text, tuple(cell), zone, source="voice")

    def _on_dirt_detected(self, rid, cell, label, conf, near):
        cell = tuple(cell)
        if not self.sim.world.in_bounds(cell) or self.map.is_occupied(cell):
            return  # projected off the map or onto a wall or shelf
        if not near and self.tick < self.checked_clean.get(cell, -1):
            return  # someone looked here up close and it was clean
        old = self.known_dirt.get(cell)
        if old and old["label"] == label:
            old["conf"] = max(old["conf"], conf)
            return
        if old and conf < old["conf"] and not (near and conf >= 0.8):
            return
        self.known_dirt[cell] = {"label": label, "conf": conf}
        if old:
            self._log("vision", f"{rid} 近距離複判 {self._where(cell)}：{DIRT_KINDS[old['label']]} → "
                                f"{DIRT_KINDS[label]}（信心 {conf:.2f}）")
        else:
            # First time console discovers dirt here: update heatmap and MTTD
            self.heatmap[cell] = self.heatmap.get(cell, 0) + 1
            z = self.zone_of(cell)
            self.zone_dirt_hits[z] = self.zone_dirt_hits.get(z, 0) + 1
            truth = self.sim.world.dirt.get(cell)
            if truth and truth.detected is None:
                truth.detected = self.tick
                self.mttd_samples.append(max(0, self.tick - truth.created))
            self._log("vision", f"{rid} 偵測到{DIRT_KINDS[label]} @ {self._where(cell)}（信心 {conf:.2f}）")

    def _on_no_dirt(self, rid, cells):
        gone = [tuple(c) for c in cells if tuple(c) in self.known_dirt]
        for c in gone:
            self.checked_clean[c] = self.tick + CHECKED_CLEAN_TICKS
        for c in gone:
            self.known_dirt.pop(c)
            for t in self.tasks.values():
                t.cells.discard(c)
        if gone:
            self._log("vision", f"{rid} 近距離確認 {self._where(gone[0])} 等 {len(gone)} 格沒有髒污，撤銷先前的偵測")

    def _on_residue(self, rid, cells):
        for c in map(tuple, cells):
            self.known_dirt[c] = {"label": "wet", "conf": 0.95}
        self._log("clean", f"{rid} 掃起碎片，留下 {len(cells)} 格液體殘留 → 轉給拖地機")

    def _on_dirt_cleaned(self, rid, cells, created=None):
        created = created or []
        for idx, c in enumerate(map(tuple, cells)):
            self.known_dirt.pop(c, None)
            self.stats["cleaned"] += 1
            if idx < len(created):
                self.mttr_samples.append(max(0, self.tick - created[idx]))
            for t in self.tasks.values():
                t.cells.discard(c)
        self._log("clean", f"{rid} 清除 {len(cells)} 格（{self._where(cells[0])}）")

    def _on_obstacle_detected(self, rid, oid, cell, kind, movable, stored):
        cell = tuple(cell)
        old = self.known_obstacles.get(oid)
        if old and old["cell"] == cell and old["stored"] == stored:
            return
        self.known_obstacles[oid] = {"cell": cell, "kind": kind, "movable": movable, "stored": stored}
        self._refresh_no_go()
        if stored:
            return
        extra = "，周圍加大避讓" if kind in self.avoid_kinds else ""
        fixed = "" if movable else "；不可移動，只能繞行"
        self._log("obstacle", f"{rid} 發現{OBSTACLE_KINDS[kind]} @ {self._where(cell)}，標記禁區{extra}{fixed}")
        if movable:
            self._ensure_clear_task(oid, priority=2)

    def _on_picked(self, rid, task, oid):
        o = self.known_obstacles.pop(oid, None)
        self._refresh_no_go()
        self.unreachable.clear()  # paths may be open again
        for t in self.tasks.values():
            t.hold_until = 0
        if o:
            self._log("obstacle", f"{rid} 夾起{OBSTACLE_KINDS[o['kind']]}，解除 {self._where(o['cell'])} 禁區")

    def _on_placed(self, rid, task, oid, cell):
        o = self.sim.world.obstacles[oid]
        self.known_obstacles[oid] = {"cell": tuple(cell), "kind": o.kind, "movable": o.movable, "stored": True}
        self._refresh_no_go()
        t = self.tasks.get(task)
        if t:
            self.drop_reserved.discard(t.drop)
        self.stats["obstacles_cleared"] += 1
        self._log("obstacle", f"{rid} 把{OBSTACLE_KINDS[o.kind]}放到倉儲區 {tuple(cell)}")

    def _on_progress(self, rid, task, waypoints):
        t = self.tasks.get(task)
        if t:
            t.waypoints = [tuple(w) for w in waypoints]

    def _on_done(self, rid, task, note=""):
        t = self.tasks.get(task)
        if not t or t.status != "assigned":
            return
        t.status = "done"
        if t.kind == "clear" and note:
            self.drop_reserved.discard(t.drop)
        if t.kind not in ("patrol", "explore"):
            self._log("dispatch", f"{rid} 完成 {t.id}：{t.title}" + (f"（{note}）" if note else ""))

    def _on_skipped(self, rid, task, cell):
        cell = tuple(cell)
        self.unreachable[cell] = self.tick + 150
        t = self.tasks.get(task)
        if not t:
            return
        t.cells.discard(cell)
        if t.kind == "clear":
            t.status, t.assignee, t.hold_until = "pending", None, self.tick + 150
        self._log("dispatch", f"{rid} 到不了 {self._where(cell)}，先跳過，路線改變後再試")
        # Closed-loop self-healing: if a nearby movable obstacle blocks the target, dispatch A1 urgently
        if self.self_heal and t.kind in ("sweep", "mop", "goto"):
            target_z = self.zone_of(cell)
            blocker_oid = None
            best_d = 999
            for oid, o in self.known_obstacles.items():
                if o["stored"] or not o["movable"]:
                    continue
                d = chebyshev(tuple(o["cell"]), cell)
                if d <= 5 or self.zone_of(o["cell"]) == target_z:
                    if d < best_d:
                        best_d, blocker_oid = d, oid
            if blocker_oid is not None:
                cid = self._ensure_clear_task(blocker_oid, priority=3)
                if cid:
                    self.stats["self_heals"] += 1
                    msg = f"偵測到 {rid} 無法抵達 {self._where(cell)}，閉環自癒已優先派發 {cid} 請 A1 搬除擋路障礙"
                    self._log("dispatch", f"🩹 [閉環自癒] {msg}")
                    self.agent.record_self_heal("受阻障礙自癒派工", msg, robot=rid)

    def _on_yield(self, rid, to, cell):
        self._recent_yield_ticks.append(self.tick)
        if self.tick - self._last_yield.get(rid, -999) > 20:
            self._last_yield[rid] = self.tick
            self._log("conflict", f"{rid} 在 {tuple(cell)} 前遇到 {to}，依優先序讓行並改走替代路徑")
        # Closed-loop self-healing: auto-upgrade reactive avoidance -> WHCA* on repeated aisle deadlocks
        if self.self_heal and self.sim.path_planner == "reactive":
            recent_n = sum(1 for tk in self._recent_yield_ticks if self.tick - tk <= 60)
            if recent_n >= 6:
                self.sim.set_path_planner("whca")
                self._recent_yield_ticks.clear()
                self.stats["self_heals"] += 1
                msg = f"短時間內累積 {recent_n} 次讓行衝突，閉環自癒已自動將多機避碰升級為 WHCA* 時空協同"
                self._log("conflict", f"🩹 [閉環自癒] {msg}")
                self.agent.record_self_heal("避碰演算法自動升級", msg, robot=rid)

    def _on_charged(self, rid):
        st = self.status.get(rid, {})
        extra = f"、集塵盒 {st.get('dustbin', 0):.0f}%" if st.get("dustbin") is not None else ""
        self._log("energy", f"{rid} 補給完成（電量 {st.get('battery', '?')}%{extra}），回到可派工狀態")

    # ------------------------------------------------------------------ shared map & no-go
    def _refresh_no_go(self):
        self.no_go_core = {tuple(o["cell"]) for o in self.known_obstacles.values()}
        buf = set()
        for o in self.known_obstacles.values():
            if o["kind"] in self.avoid_kinds and not o["stored"]:
                buf |= {n for n in neighbors8(tuple(o["cell"])) if self.map.is_free(n)}
        self.no_go_buffer = buf - self.no_go_core
        c_nogo = set()
        for rect in self.forbidden_zones.values():
            for c in rect_cells(*rect):
                if self.map.is_free(c):
                    c_nogo.add(c)
        self.custom_no_go = c_nogo

    def add_forbidden_rect(self, name, rect):
        x0, y0, x1, y1 = rect
        self.forbidden_zones[name] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self._refresh_no_go()
        self._log("obstacle", f"設定臨時禁區「{name}」{self.forbidden_zones[name]}，全體機器人自動繞避")
        return True

    def remove_forbidden_rect(self, name):
        if name in self.forbidden_zones:
            del self.forbidden_zones[name]
            self._refresh_no_go()
            self._log("obstacle", f"解除臨時禁區「{name}」")
            return True
        return False

    # ------------------------------------------------------------------ fault & heartbeat watchdog
    def _mark_faulted(self, rid, reason):
        self.faulted[rid] = reason
        label = {"offline": "通訊斷線逾時", "stuck": "底盤卡死異常", "sensor": "感測器異常"}.get(reason, reason)
        t = self._release(rid)
        if t and t.pinned == rid:
            t.pinned = None  # allow another healthy robot to take over!
        if t:
            self.stats["fault_recoveries"] += 1
            self._log("fault", f"{rid} 發生「{label}」，釋放任務 {t.id}（{t.title}）交由健康機器人接手")
        else:
            self._log("fault", f"{rid} 發生「{label}」，暫停派工直到排除")

    def _check_heartbeats(self):
        if self.tick < HEARTBEAT_TIMEOUT + 2:
            return
        for r in self.sim.robots:
            last = self.last_seen.get(r.id)
            if last is None:
                continue
            if self.tick - last > HEARTBEAT_TIMEOUT and r.id not in self.faulted:
                self._mark_faulted(r.id, "offline")

    # ------------------------------------------------------------------ planning & multi-turn dialog
    def _collect_plans(self):
        still = []
        for fut, rid, zone, cell in self._plans:
            if fut.done():
                try:
                    self._apply_plan(fut.result(), rid, zone, cell)
                except Exception as e:
                    self._log("llm", f"規劃失敗：{e}")
            else:
                still.append((fut, rid, zone, cell))
        self._plans = still

    def _process_scheduled(self):
        if not self.scheduled:
            return
        due, later = [], []
        for item in self.scheduled:
            if self.tick >= item["due_tick"]:
                due.append(item)
            else:
                later.append(item)
        self.scheduled = later
        for item in due:
            self._log("dispatch", f"預約任務 {item['id']} 時間到：開始執行 {item['zone']} {MODE_LABEL[item['mode']]}")
            plan = {"steps": [{"action": "clean_zone", "zone": item["zone"], "mode": item["mode"]}],
                    "parallel": False, "who": item["who"]}
            self._apply_plan(plan, item["rid"], item["heard_zone"], item["heard_cell"])

    def _apply_plan(self, plan, rid, heard_zone, heard_cell=None, emit_chat=True):
        """Turn a plan into tasks or status replies. Supports multi-turn clarification & scheduling."""
        note = plan.get("note")
        self._log("llm", f"{self.planner.name} → {json.dumps(plan['steps'], ensure_ascii=False)}"
                         + (f"（who={plan.get('who', 'self')}）" if plan.get("who") == "all" else "")
                         + (f"（{note}）" if note else ""))
        if not plan["steps"]:
            self._log("llm", "聽不懂這句指令，沒有產生任務")
            reply = "抱歉，我聽不懂這句指令，可以換個說法嗎？"
            if emit_chat:
                self._say(rid, reply)
            return reply

        # Clear any old pending clarification unless this plan asks a new one
        if not any(s["action"] == "clarify" for s in plan["steps"]):
            self.dialog_pending.pop(rid, None)

        pin = None if plan.get("who") == "all" else rid
        everyone = [r.id for r in self.sim.robots]
        replies, prev = [], []
        pure_query_or_clarify = all(s["action"] in ("query_status", "clarify") for s in plan["steps"])

        for s in plan["steps"]:
            a = s["action"]
            if a == "clarify":
                self.dialog_pending[rid] = s
                replies.append(s.get("question") or "請問是指哪一個區域？")
            elif a == "query_status":
                replies.append(self._answer_query(s.get("topic", "summary"), s.get("zone")))
            elif a == "cancel_task":
                replies.append(self._cancel_tasks(s.get("zone"), pin))
            elif a == "forbid_zone":
                z = s.get("zone") or heard_zone
                if z in self.zones:
                    self.add_forbidden_rect(z, self.zones[z])
                    replies.append(f"已將{z}設為臨時禁區，全體機器人會繞開")
                else:
                    replies.append("我不確定要把哪個區域設為禁區")
            elif a == "unforbid_zone":
                z = s.get("zone") or heard_zone
                if z and self.remove_forbidden_rect(z):
                    replies.append(f"已解除{z}的臨時禁區")
                else:
                    replies.append(f"{z or '該區'}目前沒有設定臨時禁區")
            elif a == "schedule":
                z = s.get("zone") or heard_zone
                delay_s = int(s.get("delay_s", 30))
                sid = f"S{next(self._sched_ids):02d}"
                self.scheduled.append({
                    "id": sid, "due_tick": self.tick + max(1, int(round(delay_s / 0.5))),
                    "rid": rid, "zone": z, "mode": s.get("mode", "sweep_then_mop"),
                    "who": plan.get("who", "self"), "heard_zone": heard_zone, "heard_cell": heard_cell,
                })
                label_t = f"{delay_s // 60} 分鐘" if delay_s >= 60 and delay_s % 60 == 0 else f"{delay_s} 秒"
                self._log("dispatch", f"排程 {sid}：{label_t}後執行 {z} {MODE_LABEL[s.get('mode', 'sweep_then_mop')]}")
                replies.append(f"已排程在 {label_t}後執行{z}{MODE_LABEL[s.get('mode', 'sweep_then_mop')]}")
            elif a == "prioritize":
                z = s.get("zone") or heard_zone
                if z in self.zones:
                    boosted = []
                    for t in self.tasks.values():
                        if t.status in ("pending", "assigned") and t.zone == z:
                            t.priority = 3
                            boosted.append(t.id)
                    if boosted:
                        self._log("dispatch", f"{z} 任務 {', '.join(boosted)} 提高為最優先")
                        replies.append(f"已把{z}任務提升為最優先")
                    else:
                        ids, text = self._zone_clean(z, s.get("mode", "sweep_then_mop"), prev, pin, priority_boost=True)
                        replies.append(f"立即優先處理：{text}")
                        if ids and not plan.get("parallel"):
                            prev = ids
                else:
                    replies.append("不確定要優先處理哪個區域")
            elif a == "avoid":
                kind = s.get("object")
                if kind in OBSTACLE_KINDS:
                    self.avoid_kinds.add(kind)
                    self._refresh_no_go()
                    self._log("llm", f"新增避讓規則：所有機器人遠離{OBSTACLE_KINDS[kind]}")
                    replies.append(f"大家都會避開{OBSTACLE_KINDS[kind]}")
                else:
                    self._log("llm", f"不認得要避開的物體「{kind}」，略過")
                    replies.append("但我不認得要避開的東西")
            elif a == "dock":
                for r in ([pin] if pin else everyone):
                    self._hold(r, go_home=True)
                self._log("dispatch", f"{pin or '全體'}回充電站待命；未完成任務留在任務黑板")
                replies.append("我回充電站待命" if pin else "已通知全體回充電站待命")
            elif a == "stop":
                for r in ([pin] if pin else everyone):
                    self._hold(r)
                self._log("dispatch", f"{pin or '全體'}原地停下待命")
                replies.append("我原地停下" if pin else "已通知全體原地停下")
            elif a == "resume":
                self.held -= {pin} if pin else set(everyone)
                self._log("dispatch", f"{pin or '全體'}恢復工作")
                replies.append("我繼續工作" if pin else "全體恢復工作")
            else:
                zone = s.get("zone") or heard_zone
                if a == "clean_zone" and zone not in self.zones and not s.get("zone") and heard_cell:
                    area = self._area_around(heard_cell)
                    if area:
                        if pin:
                            self.held.discard(pin)
                        ids, text = self._zone_clean("這附近", s["mode"], prev, pin, area=area)
                        replies.append(text)
                        if ids and not plan.get("parallel"):
                            prev = ids
                        continue
                if zone in self.sim.world.zones and zone not in self.zones:
                    self._log("llm", f"地圖上還沒有標註{zone}，略過這一步")
                    replies.append(f"但地圖上還沒有{zone}" + ("，要等建圖完成" if self.phase == "exploring"
                                                             else "，請先在地圖上標註"))
                    continue
                if zone not in self.zones:
                    self._log("llm", f"指令沒有可用的區域（{zone}），略過這一步")
                    replies.append("但我不確定是哪個區域")
                    continue
                if pin:
                    self.held.discard(pin)
                else:
                    self.held.clear()
                if a == "clean_zone":
                    ids, text = self._zone_clean(zone, s["mode"], prev, pin)
                else:
                    ids, text = self._clear_request(zone, prev, pin)
                replies.append(text)
                if ids and not plan.get("parallel"):
                    prev = ids

        if self.phase == "exploring" and any(s["action"] in ("clean_zone", "clear_obstacles") for s in plan["steps"]):
            replies.append("地圖建好後就開始")
        prefix = "" if pure_query_or_clarify else "收到，"
        end = "" if (pure_query_or_clarify and replies and replies[-1].endswith("？")) else "。"
        full_reply = prefix + "；".join(replies) + end
        if emit_chat:
            self._say(rid, full_reply)
        return full_reply

    def _answer_query(self, topic, zone=None):
        if topic == "energy":
            parts = []
            for r in self.sim.robots:
                info = f"{r.id} 電量{r.battery:.0f}%"
                if r.water is not None:
                    info += f"/水箱{r.water:.0f}%"
                if r.dustbin is not None:
                    info += f"/集塵盒{r.dustbin:.0f}%"
                if r.id in self.faulted:
                    info += f"（異常:{self.faulted[r.id]}）"
                parts.append(info)
            return "目前機隊能源狀態：" + "、".join(parts)
        if topic == "dirt":
            if zone:
                n = sum(1 for c in self.known_dirt if self.zone_of(c) == zone)
                return f"{zone}目前已知有 {n} 格髒污待清理" if n else f"{zone}目前沒有發現髒污"
            by_z = {}
            for c in self.known_dirt:
                z = self.zone_of(c)
                by_z[z] = by_z.get(z, 0) + 1
            if not by_z:
                return f"目前沒有已知待清理的髒污（累計已清 {self.stats['cleaned']} 格）"
            top = sorted(by_z.items(), key=lambda p: -p[1])
            desc = "、".join(f"{z}{n}格" for z, n in top[:5])
            return f"目前已知待清髒污共 {len(self.known_dirt)} 格，集中在：{desc}"
        if topic == "tasks":
            active = [t for t in self.tasks.values() if t.status == "assigned"]
            pending = [t for t in self.tasks.values() if t.status == "pending"]
            if not active and not pending:
                return "目前沒有進行中或排隊的任務"
            desc = "、".join(f"{t.assignee}:{t.title}" for t in active[:4])
            return f"進行中 {len(active)} 件（{desc}），排隊中 {len(pending)} 件"
        if topic == "crowd":
            if not self.sim.people.enabled:
                return "目前尚未開啟顧客模擬，場上沒有行人"
            by_z = self.sim.people.crowd_by_zone()
            if not by_z:
                return "目前賣場內沒有顧客"
            top = sorted(by_z.items(), key=lambda p: -p[1])
            return "目前場上共 " + str(len(self.sim.people.people)) + " 位顧客，分佈：" + "、".join(f"{z}{n}人" for z, n in top[:4])
        # summary
        mttd = self.kpi_summary()["mttd_s"]
        mttr = self.kpi_summary()["mttr_s"]
        m_str = f"，平均發現 {mttd:.1f} 秒／清除 {mttr:.1f} 秒" if mttr is not None else ""
        return (f"累計已清 {self.stats['cleaned']} 格髒污、搬除 {self.stats['obstacles_cleared']} 件障礙，"
                f"目前已知待清 {len(self.known_dirt)} 格{m_str}")

    def _cancel_tasks(self, zone, pin):
        cancelled = []
        for t in self.tasks.values():
            if t.status not in ("pending", "assigned") or t.kind == "explore":
                continue
            if zone and t.zone != zone:
                continue
            if not zone and pin and t.assignee != pin and t.pinned != pin:
                continue
            if t.kind == "clear" and t.assignee and self.status.get(t.assignee, {}).get("carrying"):
                continue  # don't drop carried box mid-air
            if t.assignee:
                self._send(t.assignee, "cancel", task=t.id)
            if t.kind == "clear" and t.drop:
                self.drop_reserved.discard(t.drop)
            t.status, t.assignee = "cancelled", None
            cancelled.append(t.id)
        if not cancelled:
            return f"目前沒有可取消的{zone or ''}任務"
        self._log("dispatch", f"已取消任務：{', '.join(cancelled)}")
        return f"已取消{zone or ''}的 {len(cancelled)} 項任務（{', '.join(cancelled)}）"

    def _say(self, rid, text, meta=None):
        # Replace immediate pending placeholder bubble for the same robot when final answer arrives
        if meta and not meta.get("pending") and self.chat:
            for i in range(len(self.chat) - 1, max(-1, len(self.chat) - 6), -1):
                m = self.chat[i]
                if m["robot"] == rid and m["from"] == "robot" and (m.get("meta") or {}).get("pending"):
                    del self.chat[i]
                    break
        entry = {"tick": self.tick, "robot": rid, "from": "robot", "text": text}
        if meta:
            entry["meta"] = meta
        self.chat.append(entry)

    def create_goto_task(self, rid, cell, clean_around=False):
        r = self.sim.robot(rid)
        zone = self.zone_of(cell)
        title = f"前往座標 {tuple(cell)}（{zone}{'・清理周圍' if clean_around else ''}）"
        t = self._new_task(
            kind="goto",
            role=r.role,
            priority=3,
            waypoints=[tuple(cell)],
            pinned=rid,
            source="voice",
            clean_around=clean_around,
            title=title,
        )
        self._log("dispatch", f"建立 {t.id} → {rid}：{title}")
        return t.id

    def apply_policy_updates(self, data):
        """Unified live policy/algorithm switcher shared by HTTP API and AI Agent tools."""
        applied = {}
        sim = self.sim
        if not isinstance(data, dict):
            return applied
        patrol = data.get("patrol") if "patrol" in data else data.get("patrol_policy")
        if patrol is not None:
            self.patrol_policy = "adaptive" if patrol == "adaptive" else "round_robin"
            applied["patrol_policy"] = self.patrol_policy
            self._log("dispatch", f"切換巡邏策略：{self.patrol_policy}")
        dispatch = data.get("dispatch") if "dispatch" in data else data.get("dispatch_policy")
        if dispatch is not None:
            self.dispatch_policy = "smart" if dispatch == "smart" else "manhattan"
            applied["dispatch_policy"] = self.dispatch_policy
            self._log("dispatch", f"切換派工策略：{self.dispatch_policy}")
        path = data.get("path") if "path" in data else data.get("path_planner")
        if path is not None:
            sim.set_path_planner(path)
            applied["path_planner"] = sim.path_planner
            self._log("dispatch", f"切換路徑協調：{sim.path_planner}")
        gplan = data.get("global_planner")
        if gplan is not None and sim.set_global_planner(gplan):
            applied["global_planner"] = sim.global_planner
            self._log("dispatch", f"切換全域規劃器：{sim.global_planner}")
        lctrl = data.get("local_controller")
        if lctrl is not None and sim.set_local_controller(lctrl):
            applied["local_controller"] = sim.local_controller
            self._log("dispatch", f"切換區域控制器：{sim.local_controller}")
        if "tandem_follow" in data:
            self.tandem_follow = bool(data["tandem_follow"])
            if not self.tandem_follow:
                for r in sim.robots:
                    r.follow_target = None
            applied["tandem_follow"] = self.tandem_follow
            self._log("dispatch", f"掃拖編隊跟隨模式：{'開啟' if self.tandem_follow else '關閉'}")
        if "self_heal" in data:
            self.self_heal = bool(data["self_heal"])
            applied["self_heal"] = self.self_heal
            self._log("dispatch", f"異常閉環自癒：{'開啟' if self.self_heal else '關閉'}")
        if "track_search" in data:
            sim.track_search = bool(data["track_search"])
            applied["track_search"] = sim.track_search
        if "people" in data:
            sim.people.enabled = bool(data["people"])
            if not sim.people.enabled:
                sim.people.clear()
            applied["people"] = sim.people.enabled
        if "crowd_avoid" in data:
            self.crowd_avoid = bool(data["crowd_avoid"])
            applied["crowd_avoid"] = self.crowd_avoid
        if "liquid_spread" in data:
            sim.physics["liquid_spread"] = bool(data["liquid_spread"])
            applied["liquid_spread"] = sim.physics["liquid_spread"]
        if "wet_dry" in data:
            sim.physics["wet_dry_ticks"] = 30 if data["wet_dry"] else 0
            applied["wet_dry"] = sim.physics["wet_dry_ticks"] > 0
        if "drop_rate" in data:
            sim.bus.drop_rate = max(0.0, min(0.5, float(data["drop_rate"])))
            applied["drop_rate"] = sim.bus.drop_rate
        return applied

    def agent_snapshot(self):
        snap = self.agent.status_snapshot()
        snap["traces"] = self.agent.traces_snapshot()
        return snap

    def agent_events_snapshot(self):
        return self.agent.events_snapshot()

    def _role_held(self, role):
        ids = [r.id for r in self.sim.robots if r.role == role]
        return ids and all(i in self.held for i in ids)

    def _release(self, rid):
        """Take the robot's current task back onto the board (patrols are simply dropped)."""
        t = self.current_task(rid)
        if not t or (t.kind == "clear" and self.status.get(rid, {}).get("carrying")):
            return None
        t.status, t.assignee = ("cancelled" if t.kind == "patrol" else "pending"), None
        self._send(rid, "cancel", task=t.id)
        return t

    def _hold(self, rid, go_home=False):
        self.held.add(rid)
        self._release(rid)
        self._send(rid, "dock" if go_home else "hold")

    def _area_around(self, cell, radius=2):
        """Floor cells within `radius` (Chebyshev) of a cell, for "clean here" outside any zone."""
        x0, y0 = cell
        return [(x, y) for x in range(x0 - radius, x0 + radius + 1) for y in range(y0 - radius, y0 + radius + 1)
                if self.map.is_free((x, y)) and (x, y) not in self.no_go_core and (x, y) not in self.custom_no_go]

    def _zone_clean(self, zone, mode, deps, pin=None, area=None, priority_boost=False):
        """Clean a whole zone, or with `area` just those cells (then `zone` is only the label)."""
        cells = area or [c for c in self.zone_cells(zone) if c not in self.no_go_core and c not in self.custom_no_go]
        scope = {"zone": None, "cells": set(area)} if area else {"zone": zone}
        role = self.sim.robot(pin).role if pin else None
        n_sweepers = sum(r.role == "sweeper" for r in self.sim.robots)
        sweep_ids, ids, said = [], [], []
        if role == "arm":
            said.append("我是障礙排除機，清潔交給其他機器人")
        elif role == "mopper" and mode == "sweep":
            said.append("我是拖地機")
        elif role == "sweeper" and mode == "mop":
            said.append("我是掃地機")
        if mode in ("sweep", "sweep_then_mop"):
            if role == "sweeper":  # the robot that was spoken to does the whole zone itself
                t = self._new_task(kind="sweep", role="sweeper", priority=3, **scope, source="voice",
                                   waypoints=coverage_waypoints(cells), depends_on=list(deps), pinned=pin,
                                   title=f"掃地：{zone}（指定 {pin}）")
                sweep_ids.append(t.id)
                said.append(f"我去掃{zone}")
            else:
                parts = [cells] if len(cells) < 60 or n_sweepers < 2 else self._split(cells, n_sweepers)
                for i, part in enumerate(parts):
                    suffix = f"（第 {i + 1}/{len(parts)} 段）" if len(parts) > 1 else ""
                    t = self._new_task(kind="sweep", role="sweeper", priority=3 if priority_boost else 2,
                                       **scope, source="voice",
                                       waypoints=coverage_waypoints(part), depends_on=list(deps),
                                       title=f"掃地：{zone}{suffix}")
                    sweep_ids.append(t.id)
                said.append(f"{zone}掃地交給掃地機" + ("分段同時作業" if len(parts) > 1 else ""))
        if mode in ("mop", "sweep_then_mop"):
            mine = role == "mopper"
            t = self._new_task(kind="mop", role="mopper", priority=3 if (mine or priority_boost) else 2,
                               **scope, source="voice",
                               waypoints=coverage_waypoints(cells), depends_on=list(deps) + sweep_ids,
                               pinned=pin if mine else None,
                               title=f"拖地：{zone}" + (f"（指定 {pin}）" if mine else "")
                                     + ("（等掃地完成）" if sweep_ids else ""))
            ids.append(t.id)
            wait = "，等掃完再拖" if sweep_ids else ""
            said.append((f"我去拖{zone}" if mine else f"{zone}拖地交給拖地機") + wait)
        for r in ("sweeper", "mopper"):
            if r != role and self._role_held(r) and (r == "sweeper" and sweep_ids or r == "mopper" and ids):
                said.append(f"不過{'掃地機' if r == 'sweeper' else '拖地機'}目前待命中，恢復後才會執行")
        ids = sweep_ids + ids
        dep = f"，等 {', '.join(deps)} 完成後開始" if deps else ""
        self._log("dispatch", f"建立 {', '.join(ids)}：{zone} {MODE_LABEL[mode]}"
                              + (f"，指定 {pin} 執行" if role in ("sweeper", "mopper") else "")
                              + (f"，{len(sweep_ids)} 台掃地機分段同時作業" if len(sweep_ids) > 1 else "") + dep)
        return ids, "，".join(said)

    @staticmethod
    def _split(cells, n):
        cells = sorted(cells)
        k = -(-len(cells) // n)
        return [cells[i:i + k] for i in range(0, len(cells), k)]

    def _clear_request(self, zone, deps, pin=None):
        mine = pin if pin and self.sim.robot(pin).role == "arm" else None
        ids, fixed = [], set()
        for oid, o in self.known_obstacles.items():
            if o["stored"] or self.zone_of(o["cell"]) != zone:
                continue
            if not o["movable"]:
                fixed.add(OBSTACLE_KINDS[o["kind"]])
                continue
            tid = self._ensure_clear_task(oid, priority=3, deps=deps, pinned=mine)
            if tid:
                ids.append(tid)
        keep = f"；{'、'.join(sorted(fixed))}不能移動，大家會繞開" if fixed else ""
        if fixed:
            self._log("dispatch", f"{zone}的{'、'.join(sorted(fixed))}屬於不可移動障礙，不派搬移，只繞行")
        if ids:
            self._log("dispatch", f"{zone} 的搬移任務 {', '.join(ids)} 提高為最優先")
            return ids, (f"我去搬開{zone}的障礙物" if mine else f"已請障礙排除機搬開{zone}的障礙物") + keep
        if fixed:
            return [], f"{zone}只有{'、'.join(sorted(fixed))}，不能移動，大家會繞開"
        t = self._new_task(kind="patrol", role="arm", priority=1, zone=zone, source="voice", pinned=mine,
                           waypoints=coverage_waypoints([c for c in self.zone_cells(zone)
                                                         if c not in self.no_go_core and c not in self.custom_no_go], 4),
                           depends_on=list(deps), title=f"搜尋障礙物：{zone}")
        self._log("dispatch", f"{zone} 目前沒有已知障礙物，建立 {t.id} 讓障礙排除機先去巡查")
        return [t.id], (f"{zone}目前沒有已知障礙物，我先去巡查" if mine
                        else f"{zone}目前沒有已知障礙物，已請障礙排除機去巡查")

    def _ensure_clear_task(self, oid, priority, deps=(), pinned=None):
        for t in self.tasks.values():
            if t.kind == "clear" and t.obstacle_id == oid and t.status in ("pending", "assigned"):
                t.priority = max(t.priority, priority)
                t.pinned = t.pinned or pinned
                return t.id
        o = self.known_obstacles[oid]
        free = [c for c in self.sim.world.drop_cells
                if c not in self.drop_reserved and not self.sim.world.blocked(c)]
        if not free:
            self._log("obstacle", "倉儲區放置點已滿，無法再派搬移任務")
            return None
        drop = free[0]
        self.drop_reserved.add(drop)
        t = self._new_task(kind="clear", role="arm", priority=priority, obstacle_id=oid, pinned=pinned,
                           target=tuple(o["cell"]), drop=drop, depends_on=list(deps),
                           title=f"搬移{OBSTACLE_KINDS[o['kind']]} {tuple(o['cell'])} → 倉儲區")
        self._log("dispatch", f"建立 {t.id}：障礙排除機把{OBSTACLE_KINDS[o['kind']]}搬到倉儲區")
        return t.id

    # ------------------------------------------------------------------ task board & smart dispatch
    def _reconcile(self):
        """Every known dirt cell must be covered by an open task of the right robot type."""
        zone_of = self.zone_of
        open_tasks = [t for t in self.tasks.values()
                      if t.status in ("pending", "assigned") and t.kind in ("sweep", "mop")]
        loose = {"sweeper": [], "mopper": []}
        for cell, info in self.known_dirt.items():
            if self.unreachable.get(cell, 0) > self.tick or cell in self.no_go_core or cell in self.custom_no_go:
                continue
            role = "mopper" if info["label"] == "wet" else "sweeper"
            if not any(t.role == role and t.covers(cell, zone_of) for t in open_tasks):
                loose[role].append(cell)
        for role, cells in loose.items():
            for group in clusters(cells):
                kind = "sweep" if role == "sweeper" else "mop"
                zone = zone_of(group[0])
                # Slip-hazard urgency: wet spills at entrance/checkouts/fresh food bump priority slightly
                slip = (kind == "mop" and zone in SLIP_HAZARD_ZONES and self.dispatch_policy == "smart")
                t = self._new_task(kind=kind, role=role, priority=1, waypoints=group, cells=set(group),
                                   title=f"定點{MODE_LABEL[kind]}：{zone} {len(group)} 處" + ("（防滑優先）" if slip else ""))
                self._log("dispatch", f"建立 {t.id}：{t.title}")

    def _ready(self, rid):
        st = self.status.get(rid)
        if rid in self.held or rid in self.faulted or not st or st["mode"] == "charge" or st["carrying"]:
            return False
        if st.get("control_mode") == "teleop":
            return False
        if st.get("fault") in ("stuck", "offline"):
            return False
        if st["battery"] < READY_BATTERY:
            return False
        if st.get("dustbin") is not None and st["dustbin"] >= READY_DUSTBIN:
            return False
        return st["water"] is None or st["water"] >= 2 * LOW_WATER

    def _dispatch(self):
        taken = set()
        crowded = self.sim.people.crowded_zones() if self.crowd_avoid else set()
        pending = [t for t in self.tasks.values()
                   if t.status == "pending" and t.hold_until <= self.tick
                   and all(self.tasks[d].status in ("done", "cancelled") for d in t.depends_on)]

        def sort_key(t):
            slip_bonus = 1 if (self.dispatch_policy == "smart" and t.kind == "mop"
                               and t.waypoints and self.zone_of(t.waypoints[0]) in SLIP_HAZARD_ZONES) else 0
            return (-t.priority, -slip_bonus, t.created)

        pending.sort(key=sort_key)

        # Cache BFS distance maps per robot within this tick when using smart real-path costing
        bfs_cache = {}
        passable = lambda c: self.map.is_free(c) and c not in self.no_go_core and c not in self.custom_no_go

        for t in pending:
            first = t.target if t.kind == "clear" else (t.waypoints[0] if t.waypoints else None)
            if first is None:
                t.status = "done"
                continue
            # Defer non-urgent routine cleaning in crowded zones
            tz = t.zone or self.zone_of(first)
            if crowded and t.priority <= 1 and t.source != "voice" and tz in crowded:
                continue

            best = None
            for r in self.sim.robots:
                if r.role != t.role or r.id in taken or not self._ready(r.id):
                    continue
                if t.pinned and r.id != t.pinned:
                    continue
                cur = self.current_task(r.id)
                if cur and not self._can_preempt(cur, t):
                    continue
                st = self.status[r.id]
                pos = tuple(st["pos"])
                if self.dispatch_policy == "smart":
                    if r.id not in bfs_cache:
                        bfs_cache[r.id] = bfs_distances(pos, passable)
                    dist_map = bfs_cache[r.id]
                    if t.kind == "clear":
                        adj = [dist_map[n] for n in neighbors8(first) if n in dist_map]
                        travel = min(adj) if adj else (abs(pos[0] - first[0]) + abs(pos[1] - first[1]) + 20)
                    else:
                        travel = dist_map.get(first, abs(pos[0] - first[0]) + abs(pos[1] - first[1]) + 25)
                    # Energy feasibility check: estimate round-trip battery need
                    est_home = abs(first[0] - r.dock[0]) + abs(first[1] - r.dock[1])
                    est_need = (travel + len(t.waypoints) * 2 + est_home) * 0.14
                    energy_pen = 40.0 if (st["battery"] - est_need) < LOW_BATTERY else (100 - st["battery"]) * 0.25
                    cost = travel + energy_pen
                else:
                    cost = abs(pos[0] - first[0]) + abs(pos[1] - first[1]) + (100 - st["battery"]) * 0.3
                if best is None or cost < best[0]:
                    best = (cost, r, cur)
            if best:
                self._assign(t, best[1], best[2], best[0])
                taken.add(best[1].id)
        if self.auto_patrol:
            self._assign_patrols(taken, crowded)

    @staticmethod
    def _can_preempt(cur, new):
        if cur.kind == "clear" or cur.priority >= new.priority:
            return False
        return cur.kind == "patrol" or new.pinned is not None  # a direct command outranks routine work

    def _assign(self, t, robot, preempted, cost):
        if preempted:
            preempted.status = "pending" if preempted.priority > 0 else "cancelled"
            preempted.assignee = None
            self._send(robot.id, "cancel", task=preempted.id)
            self._log("dispatch", f"{robot.id} 中斷「{preempted.title}」，優先處理 {t.id}")
        pos = tuple(self.status[robot.id]["pos"])
        if t.kind in ("sweep", "mop") and not t.zone:
            t.waypoints = nearest_first(pos, t.waypoints)
        elif t.waypoints and abs(t.waypoints[-1][0] - pos[0]) + abs(t.waypoints[-1][1] - pos[1]) < \
                abs(t.waypoints[0][0] - pos[0]) + abs(t.waypoints[0][1] - pos[1]):
            t.waypoints = t.waypoints[::-1]  # start the sweep from the nearer end
        t.status, t.assignee = "assigned", robot.id
        self._send(robot.id, "assign", task=t.payload())
        if t.kind != "patrol" or t.role == "arm":
            self._log("dispatch", f"派工 {t.id} → {robot.id}（{ROLE_LABEL[robot.role]}）：{t.title}，成本 {cost:.0f}")

    def _assign_patrols(self, taken, crowded=()):
        if any(t.status == "pending" and t.role == "sweeper" for t in self.tasks.values()):
            return
        busy_zones = {t.zone for t in self.tasks.values() if t.status == "assigned" and t.kind == "patrol"}
        patrol = [z for z in self.sim.world.patrol_zones if z in self.zones and z not in self.forbidden_zones]
        # Include any user-defined custom zones in patrol rotation
        for cz in sorted(self.custom_zones):
            if cz in self.zones and cz not in patrol and cz not in self.forbidden_zones:
                patrol.append(cz)
        if not patrol:
            return
        for r in self.sim.robots:
            if r.role != "sweeper" or r.id in taken or not self._ready(r.id) or self.current_task(r.id):
                continue
            avail = [z for z in patrol if z not in busy_zones and (z not in crowded or len(patrol) <= len(crowded))]
            if not avail:
                avail = [z for z in patrol if z not in busy_zones] or patrol
            if self.patrol_policy == "adaptive":
                zone = self._pick_adaptive_patrol_zone(avail, tuple(self.status[r.id]["pos"]))
            else:
                zone = avail[0]
                for _ in range(len(patrol)):
                    cand = patrol[self._patrol_next % len(patrol)]
                    self._patrol_next += 1
                    if cand in avail:
                        zone = cand
                        break
            cells = [c for c in self.zone_cells(zone) if c not in self.no_go_core and c not in self.custom_no_go]
            if not cells:
                continue
            self.total_patrols += 1
            self.zone_patrol_visits[zone] = self.zone_patrol_visits.get(zone, 0) + 1
            self.zone_last_patrol[zone] = self.tick
            t = self._new_task(kind="patrol", role="sweeper", priority=0, zone=zone,
                               waypoints=coverage_waypoints(cells),
                               title=f"{'熱區巡邏' if self.patrol_policy == 'adaptive' else '巡邏清掃'}：{zone}")
            busy_zones.add(zone)
            self._assign(t, r, None, 0)

    def _pick_adaptive_patrol_zone(self, candidates, pos):
        """UCB1 + empirical dirt hotspot rate + staleness + distance tie-breaker."""
        total = max(1, self.total_patrols)
        best_z, best_score = candidates[0], -1e9
        for z in candidates:
            visits = self.zone_patrol_visits.get(z, 0)
            hits = self.zone_dirt_hits.get(z, 0)
            # Empirical dirt-per-visit with mild Laplace prior
            emp_rate = (hits + 0.5) / (visits + 1.0)
            # UCB exploration bonus ensures low-visit zones still get checked
            ucb = 1.6 * math.sqrt(math.log(total + 2.0) / (visits + 1.0))
            # Staleness bonus so no zone is starved forever
            age = (self.tick - self.zone_last_patrol.get(z, -200)) / 180.0
            x0, y0, x1, y1 = self.zones[z]
            dist = abs((x0 + x1) * 0.5 - pos[0]) + abs((y0 + y1) * 0.5 - pos[1])
            score = emp_rate * 1.3 + ucb + min(2.0, age) - dist * 0.015
            if score > best_score:
                best_score, best_z = score, z
        return best_z

    # ------------------------------------------------------------------ energy, dustbin and parking
    def _check_energy(self):
        for r in self.sim.robots:
            st = self.status.get(r.id)
            if (not st or r.id in self.faulted or st["mode"] == "charge"
                    or st["carrying"] or st["state"] in ("grasping", "placing")):
                continue  # let the arm finish what is in its gripper first
            low = st["battery"] < LOW_BATTERY
            dry = st["water"] is not None and st["water"] < LOW_WATER
            full_bin = st.get("dustbin") is not None and st["dustbin"] >= HIGH_DUSTBIN
            if not (low or dry or full_bin) or not self._once(r.id, "dock"):
                continue
            self._send(r.id, "dock")
            why = (f"電量 {st['battery']:.0f}%" if low
                   else f"水箱剩 {st['water']:.0f}%" if dry
                   else f"集塵盒已滿 {st['dustbin']:.0f}%")
            t = self.current_task(r.id)
            if t:
                t.status, t.assignee = ("cancelled" if t.kind == "patrol" else "pending"), None
                if t.pinned == r.id and self.self_heal and t.kind != "patrol":
                    peers = [x for x in self.sim.robots if x.id != r.id and x.role == r.role and self._ready(x.id)]
                    if peers:
                        t.pinned = None
                        self.stats["self_heals"] += 1
                        self.agent.record_self_heal(
                            "低電量任務自癒交接",
                            f"{r.id} {why} 回充，自動解除鎖定並將 {t.id} 交接給健康同型機器人",
                            robot=r.id,
                        )
                kept = "" if t.kind == "patrol" else f"，{t.id} 放回任務黑板由其他機器接手"
            else:
                kept = ""
            self._log("energy", f"{r.id} {why}，返回充電站{kept}")

    def _park_idle(self):
        for r in self.sim.robots:
            st = self.status.get(r.id)
            if (st and r.id not in self.faulted and st["state"] == "idle" and st["mode"] is None
                    and st.get("control_mode", "auto") == "auto"
                    and not st.get("follow_target")
                    and not self.current_task(r.id) and r.id not in self.held
                    and self._once(r.id, "park", every=10)):
                self._send(r.id, "park")

    # ------------------------------------------------------------------ mapping (survey before work)
    def start_mapping(self, map_file, manual_zones):
        """Begin with an empty map: robots explore until no frontier is left, then the map is saved."""
        self.map = OccupancyMap(self.sim.world.w, self.sim.world.h)
        self.zones, self._zone_map = {}, None
        self.phase, self.map_file = "exploring", map_file
        self.manual_zones = [z for z in manual_zones if z in self.sim.world.zones]
        self._explore_start = self.tick
        for r in self.sim.robots:
            self.map.mark_free([r.dock])
        self._log("map", f"開始建圖：{len(self.sim.robots)} 台機器人以光達掃描，地圖從全黑開始；"
                         "建圖期間鏡頭看到的髒污只記錄，建完再清")

    def load_map(self, map_file, manual_zones):
        with open(map_file, encoding="utf-8") as f:
            text = f.read()
        m, zones, data = OccupancyMap.from_json(text)
        if m.w != self.sim.world.w or m.h != self.sim.world.h:
            # Layout dimensions changed; build map from world instead of mismatched file
            self.map = OccupancyMap.from_world(self.sim.world)
            self.zones = {name: rect for name, (rect, _) in self.sim.world.zones.items()}
            self._zone_map = None
            self.phase = "given"
            return
        self.map, self.zones, self._zone_map = m, zones, None
        self.phase, self.map_file = "done", map_file
        self.pending_zones = [z for z in manual_zones if z in self.sim.world.zones and z not in zones]
        self._log("map", f"載入已建好的地圖（{data.get('built', '')}，{data.get('free_m2', '?')} m²）"
                         + (f"；尚待標註：{'、'.join(self.pending_zones)}" if self.pending_zones else ""))

    def _explore(self):
        if self.tick % 2:
            return
        min_unknown = 3 if self.sim.scan_source else 1
        groups = self.map.frontiers(min_unknown=min_unknown)
        self.frontier_cells = [c for g in groups for c in g]
        self.closure = self.map.closure(min_unknown=min_unknown)
        self._report_progress()
        targets = []
        for g in groups:
            cx, cy = sum(c[0] for c in g) / len(g), sum(c[1] for c in g) / len(g)
            targets.append((min(g, key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2), len(g), set(g)))
        busy = {}
        for r in self.sim.robots:
            t = self.current_task(r.id)
            if t and t.kind == "explore":
                if t.waypoints and any(t.waypoints[0] in g for _, _, g in targets):
                    busy[r.id] = t.waypoints[0]
                else:
                    t.status = "done"
                    self._send(r.id, "cancel", task=t.id)
        free_robots = {}
        for r in self.sim.robots:
            cur = self.current_task(r.id)
            if r.id in busy or not self._ready(r.id) or (cur and cur.kind != "explore"):
                continue
            pos = tuple(self.status[r.id]["pos"])
            free_robots[r.id] = bfs_distances(pos, lambda c: self.map.is_free(c) and c not in self.no_go_core)
        reachable_any = any(cell in d for d in free_robots.values() for cell, _, _ in targets)
        while free_robots:
            best = None
            for rid, dist in free_robots.items():
                for cell, size, group in targets:
                    if cell not in dist:
                        continue
                    if any(o in group for o in busy.values()):
                        continue
                    near = sum(1 for o in busy.values() if chebyshev(o, cell) <= 8)
                    score = dist[cell] - 2 * min(size, 12) + 25 * near
                    if best is None or score < best[0]:
                        best = (score, rid, cell, size)
            if not best:
                break
            _, rid, cell, size = best
            dist = free_robots.pop(rid)
            r = self.sim.robot(rid)
            t = self._new_task(kind="explore", role=r.role, priority=0, pinned=rid, waypoints=[cell],
                               title=f"探索未知區域邊界 {cell}")
            t.status, t.assignee = "assigned", rid
            self._send(rid, "assign", task=t.payload())
            busy[rid] = cell
            last = self._explore_logged.get(rid)
            if last is None or chebyshev(last, cell) > 8:
                self._explore_logged[rid] = cell
                self._log("map", f"{rid} 前往未知區域邊界 {self._where_map(cell)}"
                                 f"（{size} 格交界，路程 {dist[cell] * CELL_M:.1f} m）")
        if busy or reachable_any:
            self._no_frontier = 0
        else:
            self._no_frontier += 1
        if self._no_frontier >= 3 or self.tick - self._explore_start > EXPLORE_LIMIT:
            self._finish_mapping(complete=self._no_frontier >= 3)

    def _where_map(self, cell):
        x, y = cell
        w, h = self.sim.world.w, self.sim.world.h
        ns = "北側" if y < h * 0.34 else "南側" if y > h * 0.66 else "中段"
        ew = "西" if x < w * 0.33 else "東" if x > w * 0.66 else "中"
        return f"{ew}{ns} {tuple(cell)}"

    def _report_progress(self):
        pct = int(100 * self.closure)
        if pct >= self._milestone + 25:
            self._milestone = pct // 25 * 25
            self._log("map", f"已建出 {len(self.map.free_cells()) * CELL_M * CELL_M:.0f} m² 地面，"
                             f"邊界封閉度 {pct}%，尚有 {len(self.frontier_cells)} 格探索邊界")

    def _finish_mapping(self, complete=True):
        self.phase = "done"
        self.frontier_cells = []
        for t in self.tasks.values():
            if t.kind == "explore" and t.status in ("pending", "assigned"):
                t.status = "done"
                if t.assignee:
                    self._send(t.assignee, "cancel", task=t.id)
        filled = self.map.tidy()
        if filled:
            self._log("map", f"整理地圖：補上 {filled} 格光達雜訊留下的零星未知格")
        self.zones = {n: r for n, (r, _) in self.sim.world.zones.items() if n not in self.manual_zones}
        self.pending_zones = list(self.manual_zones)
        self._zone_map = None
        secs = (self.tick - self._explore_start) * 0.5
        free_m2 = len(self.map.free_cells()) * CELL_M * CELL_M
        self._log("map", f"建圖{'完成' if complete else '時間到，停止探索'}：{secs / 60:.1f} 分鐘，"
                         f"地面 {free_m2:.0f} m²；已套用 {len(self.zones)} 個區域標註"
                         + (f"，請在地圖上框出：{'、'.join(self.pending_zones)}" if self.pending_zones else ""))
        self._save_map(secs, free_m2)
        for r in self.sim.robots:
            self._send(r.id, "park")
        if self.known_dirt:
            self._log("map", f"建圖期間記錄到 {len(self.known_dirt)} 格髒污，開始派清潔任務")

    def _save_map(self, secs=None, free_m2=None):
        if not self.map_file:
            return
        import os
        import time
        os.makedirs(os.path.dirname(self.map_file), exist_ok=True)
        meta = {"built": time.strftime("%Y-%m-%d %H:%M"),
                "free_m2": round(free_m2 if free_m2 is not None else len(self.map.free_cells()) * CELL_M ** 2)}
        if secs is not None:
            meta["survey_s"] = secs
        with open(self.map_file, "w", encoding="utf-8") as f:
            f.write(self.map.to_json({n: list(r) for n, r in self.zones.items()}, meta))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        shown = os.path.relpath(self.map_file, root) if self.map_file.startswith(root) else self.map_file
        self._log("map", f"地圖已存檔：{shown}")

    def label_zone(self, name, rect, custom=False):
        """An operator draws a zone on the finished map and names it.

        When `custom=False` (default), enforces standard zone names / aliases.
        When `custom=True`, allows arbitrary new zone names and updates ASR prompt dynamically.
        """
        name = str(name or "").strip()
        canonical = name if name in self.sim.world.zones else resolve_zone(name, extra_zones=self.zones)
        if not canonical:
            if not custom or not name:
                options = "、".join(self.pending_zones or self.sim.world.zones)
                return False, f"不認得「{name}」，請用：{options}"
            canonical = name
            self.custom_zones.add(canonical)
        x0, y0, x1, y1 = rect
        rect = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.zones[canonical] = rect
        self._zone_map = None
        if canonical in self.pending_zones:
            self.pending_zones.remove(canonical)
        n = len(self.zone_cells(canonical))
        self._log("map", f"管理員標註{'自訂' if canonical in self.custom_zones else ''}區域「{canonical}」{rect}，"
                         f"{n * CELL_M * CELL_M:.0f} m² 地面"
                         + (f"；尚待標註：{'、'.join(self.pending_zones)}" if self.pending_zones else ""))
        self._save_map()
        if canonical in self.custom_zones:
            self._sync_asr_prompt()
        return True, canonical

    def _sync_asr_prompt(self):
        """Notify local Whisper ASR server about newly added custom zone names (best-effort)."""
        asr = self.sim.robots[0].asr if self.sim.robots else None
        url = getattr(asr, "url", None)
        if not url:
            return
        try:
            body = json.dumps({"zones": list(self.zones)}, ensure_ascii=False).encode()
            req = urllib.request.Request(f"{url}/prompt", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=1.5).read()
        except OSError:
            pass

    def label_pending_zones(self):
        """Demo shortcut: label every zone still waiting for an operator with its standard rectangle."""
        names = list(self.pending_zones)
        for name in names:
            self.label_zone(name, list(self.sim.world.zones[name][0]))
        return names

    def kpi_summary(self):
        mttd = (sum(self.mttd_samples) / len(self.mttd_samples) * 0.5) if self.mttd_samples else None
        mttr = (sum(self.mttr_samples) / len(self.mttr_samples) * 0.5) if self.mttr_samples else None
        total_dist_m = sum(r.odometer for r in self.sim.robots) * CELL_M
        total_bat = sum(r.battery_used for r in self.sim.robots)
        util = (sum(r.active_ticks for r in self.sim.robots) /
                max(1, self.tick * max(1, len(self.sim.robots)))) * 100.0
        yields = sum(r.yield_count for r in self.sim.robots)
        tot_exp = sum(r.search_expansions for r in self.sim.robots)
        tot_cnt = sum(r.search_count for r in self.sim.robots)
        return {
            "mttd_s": round(mttd, 1) if mttd is not None else None,
            "mttr_s": round(mttr, 1) if mttr is not None else None,
            "total_dist_m": round(total_dist_m, 1),
            "utilization_pct": round(util, 1),
            "cleaned_per_pct_bat": round(self.stats["cleaned"] / max(0.1, total_bat), 2),
            "yields": yields,
            "person_yields": self.sim.people.person_yields,
            "avg_search_expanded": round(tot_exp / tot_cnt, 1) if tot_cnt else 0.0,
            "self_heals": self.stats.get("self_heals", 0),
        }

    def map_view(self):
        explored = len(self.map.free_cells()) * CELL_M * CELL_M
        return {
            "phase": self.phase,
            "layout": self.sim.world.layout_name,
            "layout_label": self.sim.world.layout_label,
            "occ": self.map.chars(),
            "frontiers": self.frontier_cells[:600],
            "zones": [{"name": n, "rect": list(r), "custom": n in self.custom_zones} for n, r in self.zones.items()],
            "forbidden_zones": [{"name": n, "rect": list(r)} for n, r in self.forbidden_zones.items()],
            "pending_zones": list(self.pending_zones),
            "free_m2": round(explored),
            "closure": round(self.closure, 3),
            "elapsed_s": (self.tick - self._explore_start) * 0.5 if self.phase == "exploring" else None,
            "file": self.map_file,
        }
