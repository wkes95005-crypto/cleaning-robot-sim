"""2D Localization: Particle Filter (Monte Carlo Localization) and local 2D Scan Matching.

Used in Webots physics-drive mode (when noisy wheel odometry drifts instead of relying on perfect
GPS) and verifiable directly in pure-Python unit tests against an OccupancyMap.
"""
from __future__ import annotations

import math
import random

from .world import CELL_M


def _wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _beam_hit_score(occ_map, x, y, yaw, ranges, fov, max_range, cell_m=CELL_M, stride=3):
    """Likelihood score for pose (x, y, yaw) given lidar ranges against `occ_map`."""
    w, h = occ_map.w, occ_map.h
    gx0, gy0 = x / cell_m + w / 2, h / 2 - y / cell_m
    rc = (int(math.floor(gx0)), int(math.floor(gy0)))
    if not occ_map.is_free(rc):
        return -1e6  # robot cannot be inside a wall
    n = len(ranges)
    score = 0.0
    hits = 0
    for i in range(0, n, stride):
        r = ranges[i]
        if not (0 < r < max_range - 0.05):
            continue
        hits += 1
        a = yaw + fov / 2 - (i + 0.5) * fov / n
        ex = gx0 + math.cos(a) * (r / cell_m + 0.15)
        ey = gy0 - math.sin(a) * (r / cell_m + 0.15)
        c = (int(math.floor(ex)), int(math.floor(ey)))
        if occ_map.is_occupied(c):
            score += 2.0
        else:
            # Soft likelihood field: partial credit if within 1 cell of an occupied cell
            near_wall = any(occ_map.is_occupied((c[0] + dx, c[1] + dy))
                            for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
            score += 0.5 if near_wall else -1.0
    return score / max(1, hits)


def scan_match_2d(occ_map, pose, ranges, fov, max_range, cell_m=CELL_M,
                  xy_span=0.18, xy_step=0.06, yaw_span=0.10, yaw_step=0.05):
    """Fast local correlative scan matching around an odometry pose estimate (x, y, yaw)."""
    x0, y0, yaw0 = pose
    best_pose = (x0, y0, _wrap_angle(yaw0))
    best_score = _beam_hit_score(occ_map, x0, y0, yaw0, ranges, fov, max_range, cell_m)
    nx = max(1, int(round(xy_span / xy_step)))
    na = max(1, int(round(yaw_span / yaw_step)))
    for ix in range(-nx, nx + 1):
        for iy in range(-nx, nx + 1):
            for ia in range(-na, na + 1):
                if ix == 0 and iy == 0 and ia == 0:
                    continue
                x = x0 + ix * xy_step
                y = y0 + iy * xy_step
                yaw = _wrap_angle(yaw0 + ia * yaw_step)
                s = _beam_hit_score(occ_map, x, y, yaw, ranges, fov, max_range, cell_m)
                # Tiny prior favoring poses close to odometry when scores tie
                s -= 0.05 * (abs(ix) + abs(iy) + abs(ia))
                if s > best_score:
                    best_score = s
                    best_pose = (x, y, yaw)
    return best_pose, best_score


class ParticleFilterLocalizer:
    """Lightweight 2D Monte Carlo Localization (MCL) with systematic resampling."""

    def __init__(self, occ_map, init_pose, n_particles=48, seed=0, init_spread=(0.12, 0.12, 0.08)):
        self.occ_map = occ_map
        self.n = int(n_particles)
        self.rng = random.Random(seed)
        x0, y0, yaw0 = init_pose
        sx, sy, sa = init_spread
        self.particles = [
            [x0 + self.rng.gauss(0, sx), y0 + self.rng.gauss(0, sy), _wrap_angle(yaw0 + self.rng.gauss(0, sa))]
            for _ in range(self.n)
        ]
        self.weights = [1.0 / self.n] * self.n

    def predict(self, ds, dyaw, noise=(0.03, 0.02, 0.025)):
        """Motion update in robot frame: forward displacement `ds` (m) and rotation `dyaw` (rad)."""
        s_fwd, s_lat, s_yaw = noise
        for p in self.particles:
            d_fwd = ds + self.rng.gauss(0, s_fwd * max(0.2, abs(ds) + 0.1))
            d_lat = self.rng.gauss(0, s_lat * max(0.2, abs(ds) + 0.05))
            d_th = dyaw + self.rng.gauss(0, s_yaw * max(0.2, abs(dyaw) + 0.1))
            mid = p[2] + d_th * 0.5
            p[0] += d_fwd * math.cos(mid) - d_lat * math.sin(mid)
            p[1] += d_fwd * math.sin(mid) + d_lat * math.cos(mid)
            p[2] = _wrap_angle(p[2] + d_th)

    def update(self, ranges, fov, max_range, cell_m=CELL_M):
        """Measurement update using a lidar range scan against the occupancy map."""
        scores = [
            _beam_hit_score(self.occ_map, p[0], p[1], p[2], ranges, fov, max_range, cell_m, stride=4)
            for p in self.particles
        ]
        top = max(scores)
        total = 0.0
        for i, s in enumerate(scores):
            w = self.weights[i] * math.exp(max(-30.0, (s - top) * 2.5))
            self.weights[i] = w
            total += w
        if total <= 1e-12:
            self.weights = [1.0 / self.n] * self.n
            return
        self.weights = [w / total for w in self.weights]
        n_eff = 1.0 / sum(w * w for w in self.weights)
        if n_eff < self.n * 0.55:
            self._resample()

    def _resample(self):
        """Systematic resampling with tiny roughening to avoid particle collapse."""
        step = 1.0 / self.n
        r = self.rng.uniform(0.0, step)
        c = self.weights[0]
        i = 0
        out = []
        for m in range(self.n):
            u = r + m * step
            while u > c and i < self.n - 1:
                i += 1
                c += self.weights[i]
            px, py, pth = self.particles[i]
            out.append([
                px + self.rng.gauss(0, 0.015),
                py + self.rng.gauss(0, 0.015),
                _wrap_angle(pth + self.rng.gauss(0, 0.01)),
            ])
        self.particles = out
        self.weights = [1.0 / self.n] * self.n

    def estimate(self):
        x = sum(w * p[0] for w, p in zip(self.weights, self.particles))
        y = sum(w * p[1] for w, p in zip(self.weights, self.particles))
        cs = sum(w * math.cos(p[2]) for w, p in zip(self.weights, self.particles))
        sn = sum(w * math.sin(p[2]) for w, p in zip(self.weights, self.particles))
        return (x, y, math.atan2(sn, cs))

    def error(self, true_pose):
        ex, ey, eth = self.estimate()
        tx, ty, tth = true_pose
        return math.hypot(ex - tx, ey - ty), abs(_wrap_angle(eth - tth))
