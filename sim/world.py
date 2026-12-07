"""Ground truth: a supermarket (or other store layout) floor on a grid, plus the dirt, obstacles,
wet drying surfaces, and layout definitions that are really there.

Robots never plan on this directly. They learn about dirt and obstacles only through their own
camera + detector (and lidar), report it to the console, and plan on the console's shared map.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

W, H = 48, 32
CELL_M = 0.5  # one cell = 0.5 m, so the default supermarket floor is 24 m x 16 m

# name -> ((x0, y0, x1, y1) inclusive, aliases). Overlaps resolve to the first zone listed.
ZONES = {
    "生鮮區": ((1, 1, 15, 7), ["生鮮", "蔬果"]),
    "冷凍區": ((16, 1, 32, 7), ["冷凍", "冷藏"]),
    "倉儲區": ((34, 1, 46, 7), ["倉儲", "倉庫"]),
    "主走道": ((1, 8, 46, 10), ["主走道"]),
    "貨架A區": ((1, 11, 15, 21), ["貨架A", "A區", "A 區"]),
    "中央走道": ((16, 11, 17, 22), ["中央走道"]),
    "貨架B區": ((18, 11, 31, 21), ["貨架B", "B區", "B 區"]),
    "促銷區": ((32, 11, 46, 21), ["促銷", "特賣"]),
    "收銀區": ((18, 23, 40, 29), ["收銀", "結帳", "收銀台"]),
    "入口": ((41, 23, 46, 30), ["入口", "門口", "大門"]),
    "充電站": ((1, 26, 10, 30), ["充電站"]),
}
PATROL_ZONES = ["貨架A區", "貨架B區", "促銷區", "生鮮區", "冷凍區", "收銀區", "主走道", "入口"]

DIRT_KINDS = {"dry": "乾垃圾", "wet": "液體", "mixed": "混合髒污"}
OBSTACLE_KINDS = {"box": "紙箱", "cart": "推車", "cable": "電線", "pallet": "棧板"}
FIXED_KINDS = {"cable"}  # plugged in / in use: never moved by the arm, only avoided

DOCKS = [(2, 30), (4, 30), (6, 30), (8, 30), (10, 30)]
DROP_CELLS = [(x, y) for y in (2, 4, 6) for x in (36, 38, 43, 45)]  # inside the storage room

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUTS_DIR = os.path.join(ROOT, "maps", "layouts")


@dataclass
class Dirt:
    cell: tuple
    kind: str
    created: int = 0       # tick when this dirt appeared (for MTTD / MTTR & liquid spread)
    detected: int | None = None  # first tick the console heard about it


@dataclass
class Obstacle:
    id: int
    cell: tuple | None  # None while an arm is carrying it
    kind: str
    movable: bool = True
    stored: bool = False  # already put away in the storage room
    created: int = 0


def rect_cells(x0, y0, x1, y1):
    return [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def _walls():
    walls = set()
    for x in range(W):
        walls |= {(x, 0), (x, H - 1)}
    for y in range(H):
        walls |= {(0, y), (W - 1, y)}
    walls |= {(33, y) for y in range(1, 9)}  # storage room, door at x = 39..41
    walls |= {(x, 8) for x in range(33, W - 1) if x not in (39, 40, 41)}
    fixtures = [
        (4, 3, 6, 4), (10, 3, 12, 4),                          # fresh-food islands
        (19, 3, 30, 4),                                          # freezer row
        (35, 14, 37, 15), (41, 14, 43, 15), (38, 18, 40, 19),   # promo displays
        (21, 25, 22, 27), (26, 25, 27, 27), (31, 25, 32, 27), (36, 25, 37, 27),  # checkouts
    ]
    for r in fixtures:
        walls |= set(rect_cells(*r))
    for x in (3, 6, 9, 12, 20, 23, 26, 29):  # shelves
        walls |= {(x, y) for y in range(12, 21)}
    return walls


def _convenience_layout():
    """Compact 36x24 (18m x 12m) convenience store with tighter aisles and fast turnover."""
    w, h = 36, 24
    walls = set()
    for x in range(w):
        walls |= {(x, 0), (x, h - 1)}
    for y in range(h):
        walls |= {(0, y), (w - 1, y)}
    # Back storage room at top-right (x=25..34, y=1..6), door at x=29..31
    walls |= {(25, y) for y in range(1, 7)}
    walls |= {(x, 6) for x in range(25, w - 1) if x not in (29, 30, 31)}
    # Drink / cold cases along north wall, shelves in center, counter at bottom-right
    fixtures = [
        (3, 2, 11, 3), (14, 2, 22, 3),         # chilled drinks & fresh food
        (5, 9, 6, 15), (11, 9, 12, 15), (17, 9, 18, 15), (23, 9, 24, 15),  # 4 tight aisles
        (28, 10, 31, 12),                      # promo stand
        (14, 19, 23, 20),                      # checkout counter
    ]
    for r in fixtures:
        walls |= set(rect_cells(*r))
    zones = {
        "生鮮區": ((1, 1, 12, 5), ["生鮮", "蔬果", "便當"]),
        "冷凍區": ((13, 1, 24, 5), ["冷凍", "飲料", "冷藏"]),
        "倉儲區": ((26, 1, 34, 5), ["倉儲", "倉庫"]),
        "主走道": ((1, 6, 34, 8), ["主走道"]),
        "貨架A區": ((1, 9, 13, 17), ["貨架A", "A區", "A 區"]),
        "貨架B區": ((14, 9, 25, 17), ["貨架B", "B區", "B 區"]),
        "促銷區": ((26, 9, 34, 17), ["促銷", "特賣"]),
        "收銀區": ((12, 18, 26, 22), ["收銀", "結帳", "收銀台"]),
        "入口": ((27, 18, 34, 22), ["入口", "門口", "大門"]),
        "充電站": ((1, 19, 10, 22), ["充電站"]),
    }
    docks = [(2, 22), (4, 22), (6, 22), (8, 22), (10, 22)]
    drop_cells = [(x, y) for y in (2, 4) for x in (27, 29, 31, 33)]
    patrol = ["貨架A區", "貨架B區", "促銷區", "生鮮區", "冷凍區", "收銀區", "主走道", "入口"]
    return {
        "name": "convenience",
        "label": "便利超商 (18m × 12m)",
        "w": w,
        "h": h,
        "walls": walls,
        "zones": zones,
        "patrol_zones": patrol,
        "docks": docks,
        "drop_cells": drop_cells,
        "entrances": [(32, 21), (33, 21)],
        "checkout_cells": [(16, 21), (18, 21), (20, 21), (22, 21)],
        "scenario": {
            "dirt": [
                ((4, 12), "dry"), ((9, 13), "dry"), ((15, 11), "dry"), ((29, 14), "dry"),
                ((7, 5), "mixed"), ((8, 5), "mixed"),
                ((18, 18), "wet"), ((31, 20), "wet"), ((32, 20), "wet"),
            ],
            "obstacles": [
                ((15, 13), "box"), ((21, 12), "box"), ((27, 7), "cart"), ((25, 18), "cable"),
            ],
        },
    }


def _warehouse_layout():
    """48x32 (24m x 16m) narrow-aisle hypermarket / warehouse with long racks and pallet bays."""
    w, h = 48, 32
    walls = set()
    for x in range(w):
        walls |= {(x, 0), (x, h - 1)}
    for y in range(h):
        walls |= {(0, y), (w - 1, y)}
    # Storage room at top-right (same footprint so maps/fleet align easily)
    walls |= {(34, y) for y in range(1, 9)}
    walls |= {(x, 8) for x in range(34, w - 1) if x not in (39, 40, 41)}
    # Long narrow warehouse rack rows in horizontal banks with cross aisles
    for y in (4, 7, 13, 16, 19, 22):
        for x in range(4, 15):
            walls.add((x, y))
        for x in range(18, 31):
            walls.add((x, y))
    # Packing / loading islands on east side
    for r in [(36, 12, 39, 14), (42, 12, 44, 14), (36, 18, 39, 20), (22, 26, 24, 28), (29, 26, 31, 28), (36, 26, 38, 28)]:
        walls |= set(rect_cells(*r))
    zones = {
        "生鮮區": ((1, 1, 16, 8), ["生鮮", "北A倉", "蔬果"]),
        "冷凍區": ((17, 1, 33, 8), ["冷凍", "冷鏈", "冷藏"]),
        "倉儲區": ((35, 1, 46, 7), ["倉儲", "倉庫", "暫存區"]),
        "主走道": ((1, 9, 46, 11), ["主走道", "中央通道"]),
        "貨架A區": ((1, 12, 16, 23), ["貨架A", "A區", "A 區"]),
        "中央走道": ((16, 12, 17, 24), ["中央走道"]),
        "貨架B區": ((18, 12, 33, 23), ["貨架B", "B區", "B 區"]),
        "促銷區": ((34, 12, 46, 23), ["促銷", "理貨區", "特賣"]),
        "收銀區": ((18, 24, 40, 30), ["收銀", "結帳", "出貨口"]),
        "入口": ((41, 24, 46, 30), ["入口", "門口", "大門"]),
        "充電站": ((1, 26, 12, 30), ["充電站"]),
    }
    docks = [(2, 30), (4, 30), (6, 30), (8, 30), (10, 30)]
    drop_cells = [(x, y) for y in (2, 4, 6) for x in (36, 38, 43, 45)]
    patrol = ["貨架A區", "貨架B區", "促銷區", "生鮮區", "冷凍區", "收銀區", "主走道", "入口"]
    return {
        "name": "warehouse",
        "label": "窄走道倉儲賣場 (24m × 16m)",
        "w": w,
        "h": h,
        "walls": walls,
        "zones": zones,
        "patrol_zones": patrol,
        "docks": docks,
        "drop_cells": drop_cells,
        "entrances": [(44, 29), (45, 29)],
        "checkout_cells": [(23, 29), (30, 29), (37, 29)],
        "scenario": {
            "dirt": [
                ((7, 5), "dry"), ((10, 14), "dry"), ((23, 14), "dry"), ((27, 17), "dry"),
                ((40, 16), "dry"), ((14, 10), "dry"),
                ((20, 6), "wet"), ((21, 6), "wet"), ((44, 27), "wet"), ((45, 27), "wet"),
                ((8, 2), "mixed"), ((9, 2), "mixed"),
            ],
            "obstacles": [
                ((12, 17), "pallet"), ((24, 20), "box"), ((16, 15), "cart"), ((34, 25), "cable"),
            ],
        },
    }


def _supermarket_layout():
    return {
        "name": "supermarket",
        "label": "標準賣場 (24m × 16m)",
        "w": W,
        "h": H,
        "walls": _walls(),
        "zones": ZONES,
        "patrol_zones": list(PATROL_ZONES),
        "docks": list(DOCKS),
        "drop_cells": list(DROP_CELLS),
        "entrances": [(44, 29), (45, 29), (43, 29)],
        "checkout_cells": [(20, 26), (25, 26), (30, 26), (35, 26)],
        "scenario": None,  # uses load_default_scenario
    }


BUILTIN_LAYOUTS = {
    "supermarket": _supermarket_layout,
    "convenience": _convenience_layout,
    "warehouse": _warehouse_layout,
}


def available_layouts():
    """List built-in and JSON-saved store layouts."""
    out = []
    for name, fn in BUILTIN_LAYOUTS.items():
        spec = fn()
        out.append({"name": name, "label": spec["label"], "w": spec["w"], "h": spec["h"]})
    if os.path.isdir(LAYOUTS_DIR):
        for fname in sorted(os.listdir(LAYOUTS_DIR)):
            if not fname.endswith(".json"):
                continue
            name = fname[:-5]
            if name in BUILTIN_LAYOUTS:
                continue
            try:
                with open(os.path.join(LAYOUTS_DIR, fname), encoding="utf-8") as f:
                    d = json.load(f)
                out.append({"name": name, "label": d.get("label", name), "w": d["w"], "h": d["h"]})
            except (OSError, KeyError, ValueError):
                pass
    return out


def load_layout_spec(name="supermarket"):
    """Load a layout specification by built-in name or JSON file in maps/layouts/."""
    if isinstance(name, dict):
        return name
    if name in BUILTIN_LAYOUTS:
        return BUILTIN_LAYOUTS[name]()
    path = name if os.path.exists(name) else os.path.join(LAYOUTS_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        walls = {tuple(c) for c in d.get("walls", [])}
        zones = {k: (tuple(v["rect"]), list(v.get("aliases", []))) if isinstance(v, dict) else (tuple(v), [])
                 for k, v in d.get("zones", {}).items()}
        return {
            "name": d.get("name", os.path.splitext(os.path.basename(path))[0]),
            "label": d.get("label", d.get("name", "自訂賣場")),
            "w": int(d["w"]),
            "h": int(d["h"]),
            "walls": walls,
            "zones": zones or ZONES,
            "patrol_zones": list(d.get("patrol_zones") or [z for z in zones if z not in ("倉儲區", "充電站", "中央走道")]),
            "docks": [tuple(c) for c in d.get("docks", DOCKS)],
            "drop_cells": [tuple(c) for c in d.get("drop_cells", DROP_CELLS)],
            "entrances": [tuple(c) for c in d.get("entrances", [])],
            "checkout_cells": [tuple(c) for c in d.get("checkout_cells", [])],
            "scenario": d.get("scenario"),
        }
    return _supermarket_layout()


def _zone_entries(extra_zones=None):
    names = [(name, name) for name in ZONES] + [(a, name) for name, (_, al) in ZONES.items() for a in al]
    if extra_zones:
        for name in extra_zones:
            if name not in ZONES:
                names.append((name, name))
    return sorted(names, key=lambda p: -len(p[0]))


def resolve_zone(text, extra_zones=None):
    """Return the canonical zone name mentioned in `text` (longest alias wins), or None."""
    if not text:
        return None
    for alias, name in _zone_entries(extra_zones):
        if alias in text:
            return name
    return None


def find_zones(text, extra_zones=None):
    """All zones mentioned in `text`, in the order they appear ("促銷區和入口" -> both)."""
    taken, found = set(), []
    for alias, name in _zone_entries(extra_zones):
        start = text.find(alias)
        while start != -1:
            span = set(range(start, start + len(alias)))
            if not span & taken:
                taken |= span
                found.append((start, name))
            start = text.find(alias, start + 1)
    out = []
    for _, name in sorted(found):
        if name not in out:
            out.append(name)
    return out


def coverage_waypoints(cells, stride=3):
    """Boustrophedon sample of `cells` so a robot cleaning a 3x3 footprint at each point covers them."""
    cells = set(cells)
    if not cells:
        return []
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    x0, y0 = min(xs), min(ys)
    off = stride // 2

    def lines(lo, hi):
        vals = list(range(lo + off, hi + 1, stride)) or [lo]
        if vals[-1] + 1 < hi:  # the 3x3 footprint must still reach the last row / column
            vals.append(hi)
        return vals

    out = []
    for i, y in enumerate(lines(y0, max(ys))):
        cols = lines(x0, max(xs))
        for x in (cols if i % 2 == 0 else reversed(cols)):
            # snap to a floor cell of the zone inside this 3x3 patch if the centre is a fixture
            patch = [(x + dx, y + dy) for dy in (0, -1, 1) for dx in (0, -1, 1)]
            hit = next((c for c in patch if c in cells), None)
            if hit and hit not in out:
                out.append(hit)
    return out


class World:
    def __init__(self, layout="supermarket"):
        spec = load_layout_spec(layout)
        self.layout_name = spec["name"]
        self.layout_label = spec["label"]
        self.w = spec["w"]
        self.h = spec["h"]
        self.walls = set(spec["walls"])
        self.zones = dict(spec["zones"])
        self.patrol_zones = list(spec["patrol_zones"])
        self.docks = list(spec["docks"])
        self.drop_cells = list(spec["drop_cells"])
        self.entrances = list(spec.get("entrances") or [])
        self.checkout_cells = list(spec.get("checkout_cells") or [])
        self._layout_scenario = spec.get("scenario")
        self.zone_map = {}
        self._rebuild_zone_map()
        self.dirt = {}            # cell -> Dirt
        self.obstacles = {}       # id -> Obstacle
        self.obstacle_cells = {}  # cell -> id
        self.wet_floor = {}       # cell -> tick until dry (recently mopped slippery floor)
        self._next_oid = 1

    def _rebuild_zone_map(self):
        self.zone_map = {}
        for name, (r, _) in self.zones.items():
            for c in rect_cells(*r):
                if self.is_floor(c):
                    self.zone_map.setdefault(c, name)

    def in_bounds(self, c):
        return 0 <= c[0] < self.w and 0 <= c[1] < self.h

    def is_floor(self, c):
        return self.in_bounds(c) and c not in self.walls

    def blocked(self, c):
        return not self.is_floor(c) or c in self.obstacle_cells

    def zone_of(self, c):
        return self.zone_map.get(c, "通道")

    def zone_cells(self, name):
        return sorted(c for c, z in self.zone_map.items() if z == name)

    def set_wall(self, c, is_wall):
        """Map editor: add or remove an interior wall cell (outer border, docks, drop cells protected)."""
        c = tuple(c)
        if not self.in_bounds(c) or c[0] in (0, self.w - 1) or c[1] in (0, self.h - 1):
            return False
        if is_wall:
            if c in self.docks or c in self.drop_cells or c in self.obstacle_cells:
                return False
            self.dirt.pop(c, None)
            self.wet_floor.pop(c, None)
            self.walls.add(c)
        else:
            self.walls.discard(c)
        self._rebuild_zone_map()
        return True

    def add_dirt(self, c, kind, tick=0):
        if kind not in DIRT_KINDS or self.blocked(c):
            return False
        self.dirt[c] = Dirt(c, kind, created=tick)
        return True

    def add_obstacle(self, c, kind, movable=None, tick=0):
        if kind not in OBSTACLE_KINDS or self.blocked(c) or c in self.dirt:
            return None
        if movable is None:
            movable = kind not in FIXED_KINDS
        o = Obstacle(self._next_oid, c, kind, movable, created=tick)
        self._next_oid += 1
        self.obstacles[o.id] = o
        self.obstacle_cells[c] = o.id
        return o

    def pick(self, oid):
        o = self.obstacles[oid]
        del self.obstacle_cells[o.cell]
        o.cell = None
        return o

    def place(self, oid, c):
        o = self.obstacles[oid]
        o.cell = c
        o.stored = c in self.drop_cells
        self.obstacle_cells[c] = oid
        self.dirt.pop(c, None)
        return o

    def mark_wet_floor(self, c, until_tick):
        if self.is_floor(c):
            self.wet_floor[c] = max(self.wet_floor.get(c, 0), until_tick)

    def is_wet_floor(self, c, tick):
        return self.wet_floor.get(c, -1) > tick

    def prune_wet_floor(self, tick):
        expired = [c for c, until in self.wet_floor.items() if until <= tick]
        for c in expired:
            del self.wet_floor[c]

    def to_layout_dict(self, name=None, label=None):
        return {
            "name": name or self.layout_name,
            "label": label or self.layout_label,
            "w": self.w,
            "h": self.h,
            "walls": [list(c) for c in sorted(self.walls)],
            "zones": {n: {"rect": list(r), "aliases": list(al)} for n, (r, al) in self.zones.items()},
            "patrol_zones": list(self.patrol_zones),
            "docks": [list(c) for c in self.docks],
            "drop_cells": [list(c) for c in self.drop_cells],
            "entrances": [list(c) for c in self.entrances],
            "checkout_cells": [list(c) for c in self.checkout_cells],
        }

    def save_layout(self, name, label=None):
        os.makedirs(LAYOUTS_DIR, exist_ok=True)
        path = os.path.join(LAYOUTS_DIR, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_layout_dict(name, label), f, ensure_ascii=False, indent=1)
        return path

    def summary(self):
        return {"layout": self.layout_name, "zones": list(self.zones),
                "size_m": [self.w * CELL_M, self.h * CELL_M]}


def load_default_scenario(world):
    """A shift at the store: some litter, a few spills, and things left in the aisles."""
    if world._layout_scenario is not None:
        for c, kind in world._layout_scenario.get("dirt", []):
            world.add_dirt(tuple(c), kind)
        for c, kind in world._layout_scenario.get("obstacles", []):
            world.add_obstacle(tuple(c), kind)
        return
    for c in [(4, 15), (5, 17), (8, 14), (24, 13), (25, 18), (39, 17), (44, 12), (13, 9)]:
        world.add_dirt(c, "dry")
    for c in [(8, 6), (9, 6), (8, 7)]:          # dropped juice bottle in fresh food: liquid + shards
        world.add_dirt(c, "mixed")
    for c in [(24, 28), (25, 28), (29, 23)]:    # wet floor at the checkouts
        world.add_dirt(c, "wet")
    for c in [(44, 26), (45, 27)]:              # rain tracked in at the entrance
        world.add_dirt(c, "wet")
    world.add_obstacle((21, 16), "box")         # boxes blocking a shelf aisle in zone B
    world.add_obstacle((22, 16), "box")
    world.add_obstacle((16, 18), "cart")        # abandoned trolley in the central aisle
    world.add_obstacle((34, 23), "cable")       # extension cable in use near the checkouts: avoid, don't move
