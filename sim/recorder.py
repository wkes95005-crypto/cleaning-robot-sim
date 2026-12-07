"""Lightweight simulation recorder & CSV/JSON exporter for timeline replay and report analysis."""
from __future__ import annotations

import csv
import io
import json
from collections import deque


class Recorder:
    """Stores periodic compact snapshots of a running simulation for timeline scrubbing & export."""

    def __init__(self, maxlen=600, every=2, enabled=True):
        self.maxlen = int(maxlen)
        self.every = max(1, int(every))
        self.enabled = bool(enabled)
        self.frames = deque(maxlen=self.maxlen)
        self._last_tick = -999

    def clear(self):
        self.frames.clear()
        self._last_tick = -999

    def maybe_record(self, sim):
        if not self.enabled or sim.tick - self._last_tick < self.every:
            return
        self._last_tick = sim.tick
        snap = sim.snapshot()
        # Trim heavy per-frame fields so 600 frames stay compact (~2-3 MB)
        compact = {
            "tick": snap["tick"],
            "time_s": snap["time_s"],
            "robots": [{k: v for k, v in r.items() if k not in ("view", "scan")} for r in snap["robots"]],
            "people": snap["people"],
            "crowd_zones": snap["crowd_zones"],
            "dirt": snap["dirt"],
            "wet_floor": snap["wet_floor"],
            "obstacles": snap["obstacles"],
            "no_go_core": snap["no_go_core"],
            "no_go_buffer": snap["no_go_buffer"],
            "custom_no_go": snap["custom_no_go"],
            "heatmap": snap["heatmap"],
            "zone_heat": snap["zone_heat"],
            "tasks": snap["tasks"],
            "scheduled": snap["scheduled"],
            "log": snap["log"][-40:],
            "chat": snap["chat"][-40:],
            "backends": snap["backends"],
            "policies": snap["policies"],
            "held": snap["held"],
            "avoid": snap["avoid"],
            "faulted": snap["faulted"],
            "thinking": 0,
            "map": snap["map"],
            "kpi": snap["kpi"],
            "telemetry": snap["telemetry"][-60:],
            "stats": snap["stats"],
        }
        self.frames.append(compact)

    def info(self):
        return {
            "enabled": self.enabled,
            "count": len(self.frames),
            "every": self.every,
            "first_t": self.frames[0]["time_s"] if self.frames else 0.0,
            "last_t": self.frames[-1]["time_s"] if self.frames else 0.0,
        }

    def frame(self, index):
        if not self.frames:
            return None
        idx = max(0, min(len(self.frames) - 1, int(index)))
        return self.frames[idx]

    def export_json(self, map_info):
        return json.dumps({
            "version": 1,
            "map": map_info,
            "frames": list(self.frames),
        }, ensure_ascii=False)

    def load_json(self, data):
        frames = data.get("frames") if isinstance(data, dict) else None
        if not isinstance(frames, list) or not frames:
            return False
        self.frames = deque(frames[-self.maxlen:], maxlen=self.maxlen)
        self._last_tick = self.frames[-1].get("tick", 0)
        return True


def telemetry_to_csv(telemetry, kpi=None):
    """Format telemetry samples as UTF-8 CSV for spreadsheets or report plots."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["time_s", "dirt_left", "dirt_known", "cleaned", "avg_battery", "people"])
    for row in telemetry:
        writer.writerow([
            row.get("t", 0),
            row.get("dirt_left", 0),
            row.get("dirt_known", 0),
            row.get("cleaned", 0),
            row.get("avg_battery", 0),
            row.get("people", 0),
        ])
    if kpi:
        writer.writerow([])
        writer.writerow(["KPI", "Value"])
        for k, v in kpi.items():
            writer.writerow([k, "" if v is None else v])
    return buf.getvalue()
