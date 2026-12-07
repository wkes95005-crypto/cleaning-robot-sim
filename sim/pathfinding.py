"""A* and Windowed Hierarchical Cooperative A* (WHCA*) on the 4-connected grid."""
from __future__ import annotations

import heapq


def neighbors4(c):
    x, y = c
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def neighbors8(c):
    x, y = c
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def astar(start, goals, passable, extra_cost=None, limit=6000):
    """Shortest path from `start` to any cell in `goals`, excluding `start`; None if unreachable.

    `extra_cost(c)` adds a penalty for entering c, which is how robots keep away from hazards
    without ever being trapped by them.
    """
    goals = set(goals)
    if start in goals:
        return []
    goals = {g for g in goals if passable(g)}
    if not goals:
        return None

    def h(c):
        return min(abs(c[0] - g[0]) + abs(c[1] - g[1]) for g in goals)

    tie = 0
    frontier = [(h(start), tie, start)]
    came = {start: None}
    cost = {start: 0}
    while frontier and len(came) < limit:
        _, _, cur = heapq.heappop(frontier)
        if cur in goals:
            path = []
            while cur != start:
                path.append(cur)
                cur = came[cur]
            return path[::-1]
        for n in neighbors4(cur):
            if not passable(n):
                continue
            g = cost[cur] + 1 + (extra_cost(n) if extra_cost else 0)
            if g < cost.get(n, float("inf")):
                cost[n] = g
                came[n] = cur
                tie += 1
                heapq.heappush(frontier, (g + h(n), tie, n))
    return None


class ReservationTable:
    """Spacetime reservation table (cell, tick) + edge-swap guard for WHCA* multi-robot coordination."""

    def __init__(self, horizon=12):
        self.horizon = horizon
        self.vertex = {}       # (cell, t) -> rid
        self.edge = {}         # (u, v, t) -> rid (robot moves u -> v from t to t+1)
        self._by_robot = {}    # rid -> ([(cell, t)], [(u, v, t)])

    def prune(self, now):
        """Remove entries strictly before `now` so memory stays bounded."""
        old_v = [k for k in self.vertex if k[1] < now]
        for k in old_v:
            del self.vertex[k]
        old_e = [k for k in self.edge if k[2] < now]
        for k in old_e:
            del self.edge[k]
        for rid, (vs, es) in self._by_robot.items():
            self._by_robot[rid] = ([k for k in vs if k[1] >= now], [k for k in es if k[2] >= now])

    def clear_robot(self, rid):
        vs, es = self._by_robot.pop(rid, ([], []))
        for k in vs:
            if self.vertex.get(k) == rid:
                del self.vertex[k]
        for k in es:
            if self.edge.get(k) == rid:
                del self.edge[k]

    def reserve_path(self, rid, start, path, t0, hold=1):
        """Reserve `start` at t0 and up to `horizon` future steps of `path`."""
        self.clear_robot(rid)
        vs, es = [], []
        cur = start
        self.vertex[(cur, t0)] = rid
        vs.append((cur, t0))
        steps = list(path[:self.horizon])
        for i, nxt in enumerate(steps):
            t = t0 + i
            self.vertex[(nxt, t + 1)] = rid
            vs.append((nxt, t + 1))
            if nxt != cur:
                self.edge[(cur, nxt, t)] = rid
                es.append((cur, nxt, t))
            cur = nxt
        last_t = t0 + len(steps)
        for k in range(1, hold + 1):
            self.vertex[(cur, last_t + k)] = rid
            vs.append((cur, last_t + k))
        self._by_robot[rid] = (vs, es)

    def conflict(self, rid, cur, nxt, t):
        """True if moving cur -> nxt from tick `t` to `t+1` conflicts with another robot."""
        v_owner = self.vertex.get((nxt, t + 1))
        if v_owner is not None and v_owner != rid:
            return True
        if nxt != cur:
            e_owner = self.edge.get((nxt, cur, t))  # head-on swap
            if e_owner is not None and e_owner != rid:
                return True
        return False


def coop_astar(start, goals, passable, reservations, rid, t0, extra_cost=None, horizon=None, limit=8000):
    """Windowed Hierarchical Cooperative A* (WHCA*).

    Within `horizon` ticks of `t0`, searches in (cell, dt) spacetime respecting `reservations`
    (allowing wait-in-place or sidestepping in narrow aisles to prevent head-on deadlocks).
    Beyond `horizon`, drops the time dimension to finish quickly like standard A*.
    """
    goals = set(goals)
    if start in goals:
        return []
    goals = {g for g in goals if passable(g)}
    if not goals:
        return None
    if reservations is None:
        return astar(start, goals, passable, extra_cost, limit=limit)
    H = reservations.horizon if horizon is None else horizon

    def h(c):
        return min(abs(c[0] - g[0]) + abs(c[1] - g[1]) for g in goals)

    # State: (cell, dt) where dt in 0..H, and dt = H+1 means "beyond window (spatial only)"
    s0 = (start, 0)
    tie = 0
    frontier = [(h(start), tie, s0)]
    came = {s0: None}
    cost = {s0: 0.0}
    while frontier and len(came) < limit:
        _, _, (cur, dt) = heapq.heappop(frontier)
        if cur in goals:
            path = []
            node = (cur, dt)
            while node != s0:
                path.append(node[0])
                node = came[node]
            return path[::-1]
        in_window = dt < H
        # Candidates: 4 neighbors, plus wait-in-place when inside spacetime window
        cands = list(neighbors4(cur))
        if in_window:
            cands.append(cur)
        for nxt in cands:
            if nxt != cur and not passable(nxt):
                continue
            if in_window and reservations.conflict(rid, cur, nxt, t0 + dt):
                continue
            ndt = (dt + 1) if in_window else (H + 1)
            step_cost = 1.15 if nxt == cur else (1.0 + (extra_cost(nxt) if extra_cost else 0))
            g = cost[(cur, dt)] + step_cost
            ns = (nxt, ndt)
            if g < cost.get(ns, float("inf")):
                cost[ns] = g
                came[ns] = (cur, dt)
                tie += 1
                heapq.heappush(frontier, (g + h(nxt), tie, ns))
    # Fallback to plain spatial A* if spacetime window is temporarily saturated
    return astar(start, goals, passable, extra_cost, limit=limit)
