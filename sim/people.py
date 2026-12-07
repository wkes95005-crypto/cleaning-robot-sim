"""Dynamic shoppers and store staff walking through the store.

Shoppers enter near the entrance, browse 2-4 stops across zones, queue briefly at a checkout, and
exit. While moving they:
- avoid walls, obstacles, robots, and freshly mopped wet floors (soft penalty),
- occasionally drop litter or spill drinks (realistic source of dirt),
- track wet footprints onto adjacent floor cells if they step through an uncleaned spill,
- contribute to per-zone crowd density so the console can avoid busy checkout/produce zones.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .pathfinding import astar, neighbors4
from .world import DIRT_KINDS


@dataclass
class Person:
    id: str
    kind: str            # shopper | staff
    pos: tuple
    heading: float = -math.pi / 2
    state: str = "browsing"  # browsing | dwelling | queueing | leaving
    target: tuple | None = None
    path: list = field(default_factory=list)
    dwell: int = 0
    stops_left: int = 2
    wet_shoes: int = 0   # steps remaining that can leave wet footprints after stepping on a spill


class CrowdManager:
    def __init__(self, sim, cfg=None):
        cfg = cfg or {}
        self.sim = sim
        self.enabled = bool(cfg.get("enabled", False))
        self.target_count = int(cfg.get("count", 6))
        self.speed_interval = max(1, int(cfg.get("speed_interval", 2)))
        self.litter_prob = float(cfg.get("litter_prob", 0.06))
        self.crowd_threshold = int(cfg.get("crowd_threshold", 3))
        self.track_wet = bool(cfg.get("track_wet", True))
        self.rng = random.Random(f"{sim.seed}-people")
        self.people: list[Person] = []
        self._next_id = 1
        self.litter_events = 0
        self.footprint_events = 0
        self.person_yields = 0

    def cells(self):
        return {p.pos for p in self.people}

    def crowd_by_zone(self):
        counts = {}
        zof = self.sim.world.zone_of
        for p in self.people:
            z = zof(p.pos)
            counts[z] = counts.get(z, 0) + 1
        return counts

    def crowded_zones(self):
        if not self.enabled:
            return set()
        return {z for z, n in self.crowd_by_zone().items() if n >= self.crowd_threshold}

    def step(self):
        if not self.enabled or self.sim.console.phase == "exploring":
            return
        w = self.sim.world
        # Spawn up to target_count gradually
        if len(self.people) < self.target_count and self.sim.tick % 6 == 0:
            self._spawn_one()
        if self.sim.tick % self.speed_interval != 0:
            return
        occupied_robots = {r.pos for r in self.sim.robots}
        occupied_people = {p.pos for p in self.people}
        leaving_done = []
        for p in self.people:
            if p.dwell > 0:
                p.dwell -= 1
                if p.dwell == 0 and p.state == "dwelling":
                    self._maybe_litter(p)
                    self._pick_next_goal(p)
                continue
            if not p.target or p.pos == p.target:
                if p.state == "leaving":
                    leaving_done.append(p)
                    continue
                if p.state == "queueing":
                    p.dwell = self.rng.randint(6, 12)
                    p.state = "leaving"
                    p.target = self._pick_entrance()
                    p.path = []
                    continue
                p.state = "dwelling"
                p.dwell = self.rng.randint(4, 10)
                continue
            if not p.path or p.path[-1] != p.target or w.blocked(p.path[0]):
                p.path = self._plan(p.pos, p.target, occupied_robots)
                if not p.path:
                    self._pick_next_goal(p)
                    continue
            nxt = p.path[0]
            if nxt in occupied_robots or nxt in occupied_people or w.blocked(nxt):
                # Politely wait or detour
                alt = self._plan(p.pos, p.target, occupied_robots | occupied_people)
                if alt:
                    p.path = alt
                    nxt = p.path[0]
                else:
                    continue
            if nxt not in occupied_robots and nxt not in occupied_people and not w.blocked(nxt):
                occupied_people.discard(p.pos)
                p.heading = math.atan2(nxt[1] - p.pos[1], nxt[0] - p.pos[0])
                p.pos = nxt
                occupied_people.add(nxt)
                p.path.pop(0)
                self._check_footprints(p)
        for p in leaving_done:
            self.people.remove(p)

    def spawn_manual(self, cell, kind="shopper"):
        cell = tuple(cell)
        w = self.sim.world
        if w.blocked(cell) or cell in self.sim.occupied or cell in self.cells():
            return False
        p = Person(id=f"P{self._next_id}", kind=kind, pos=cell, stops_left=self.rng.randint(2, 4))
        self._next_id += 1
        self._pick_next_goal(p)
        self.people.append(p)
        return True

    def clear(self):
        self.people.clear()

    # ------------------------------------------------------------------ helpers
    def _pick_entrance(self):
        w = self.sim.world
        candidates = [c for c in (w.entrances or w.zone_cells("入口")) if not w.blocked(c)]
        if not candidates:
            candidates = [(x, y) for x in range(w.w) for y in range(w.h)
                          if not w.blocked((x, y)) and (x, y) not in w.docks]
        return self.rng.choice(candidates) if candidates else None

    def _spawn_one(self):
        c = self._pick_entrance()
        if not c or c in self.sim.occupied or c in self.cells():
            return
        kind = "staff" if self.rng.random() < 0.15 else "shopper"
        p = Person(id=f"P{self._next_id}", kind=kind, pos=c, stops_left=self.rng.randint(2, 4))
        self._next_id += 1
        self._pick_next_goal(p)
        self.people.append(p)

    def _pick_next_goal(self, p):
        w = self.sim.world
        if p.stops_left <= 0:
            if p.kind == "shopper" and (w.checkout_cells or w.zone_cells("收銀區")):
                p.state = "queueing"
                cands = [c for c in (w.checkout_cells or w.zone_cells("收銀區")) if not w.blocked(c)]
                p.target = self.rng.choice(cands) if cands else self._pick_entrance()
            else:
                p.state = "leaving"
                p.target = self._pick_entrance()
            p.path = []
            return
        p.stops_left -= 1
        p.state = "browsing"
        browse_zones = [z for z in w.zones if z not in ("充電站", "倉儲區", "收銀區", "入口")]
        if p.kind == "staff" and "倉儲區" in w.zones:
            browse_zones.append("倉儲區")
        self.rng.shuffle(browse_zones)
        for z in browse_zones:
            cells = [c for c in w.zone_cells(z) if not w.blocked(c)]
            if cells:
                p.target = self.rng.choice(cells)
                p.path = []
                return
        p.target = self._pick_entrance()
        p.path = []

    def _plan(self, start, goal, avoid):
        w = self.sim.world
        tick = self.sim.tick

        def passable(c):
            return not w.blocked(c) and c not in avoid

        def cost(c):
            return 6 if w.is_wet_floor(c, tick) else 0

        return astar(start, {goal}, passable, extra_cost=cost, limit=2500)

    def _maybe_litter(self, p):
        if p.kind != "shopper" or self.rng.random() >= self.litter_prob:
            return
        w = self.sim.world
        if len(w.dirt) >= self.sim.events.max_dirt:
            return
        cands = [n for n in neighbors4(p.pos) if not w.blocked(n) and n not in w.dirt
                 and n not in w.docks and n not in w.drop_cells and n not in self.sim.occupied]
        if not cands:
            return
        cell = self.rng.choice(cands)
        zone = w.zone_of(cell)
        if zone in ("生鮮區", "冷凍區"):
            kind = self.rng.choices(["wet", "mixed", "dry"], weights=[3, 2, 1])[0]
        else:
            kind = self.rng.choices(["dry", "wet", "mixed"], weights=[4, 2, 1])[0]
        if w.add_dirt(cell, kind, tick=self.sim.tick):
            self.litter_events += 1
            self.sim.console._log("env", f"顧客 {p.id} 在{zone}不小心留下{DIRT_KINDS[kind]} {cell}")

    def _check_footprints(self, p):
        if not self.track_wet or not self.sim.physics.get("track_contamination", False):
            return
        w = self.sim.world
        d = w.dirt.get(p.pos)
        if d and d.kind in ("wet", "mixed"):
            p.wet_shoes = 2
            return
        if p.wet_shoes > 0 and p.pos not in w.dirt and p.pos not in w.docks and p.pos not in w.drop_cells:
            p.wet_shoes -= 1
            if len(w.dirt) < self.sim.events.max_dirt and self.rng.random() < 0.6:
                if w.add_dirt(p.pos, "wet", tick=self.sim.tick):
                    self.footprint_events += 1
                    self.sim.console._log("env", f"顧客 {p.id} 踩到未清液體，在{w.zone_of(p.pos)}{p.pos}留下濕腳印（二次污染）")

    def snapshot(self):
        return [{"id": p.id, "kind": p.kind, "x": p.pos[0], "y": p.pos[1],
                 "heading": round(p.heading, 3), "state": p.state, "wet_shoes": p.wet_shoes}
                for p in self.people]
