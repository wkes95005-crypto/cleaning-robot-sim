"""Multi-seed headless strategy benchmark for comparing fleet policies.

Compares:
  1. baseline        : round_robin patrol + manhattan dispatch + reactive single-step avoidance
  2. adaptive_patrol : UCB hotspot adaptive patrol + manhattan dispatch + reactive
  3. smart_dispatch  : UCB adaptive patrol + BFS real-path/urgency/energy dispatch + reactive
  4. full_whca       : UCB adaptive patrol + smart dispatch + WHCA* spacetime reservation MAPF

Usage:
    python3 tools/benchmark.py
    python3 tools/benchmark.py --seeds 5 --ticks 1200 --people --layout supermarket --csv report.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.engine import Simulation  # noqa: E402

POLICIES = [
    ("baseline", {"patrol_policy": "round_robin", "cost_policy": "manhattan", "path_planner": "reactive", "global_planner": "astar", "self_heal": False}),
    ("dijkstra_base", {"patrol_policy": "round_robin", "cost_policy": "manhattan", "path_planner": "reactive", "global_planner": "dijkstra", "self_heal": False}),
    ("adaptive_patrol", {"patrol_policy": "adaptive", "cost_policy": "manhattan", "path_planner": "reactive", "global_planner": "astar", "self_heal": False}),
    ("smart_dispatch", {"patrol_policy": "adaptive", "cost_policy": "smart", "path_planner": "reactive", "global_planner": "astar", "self_heal": False}),
    ("full_whca", {"patrol_policy": "adaptive", "cost_policy": "smart", "path_planner": "whca", "global_planner": "astar", "self_heal": True}),
    ("tandem_whca", {"patrol_policy": "adaptive", "cost_policy": "smart", "path_planner": "whca", "global_planner": "astar", "tandem_follow": True, "self_heal": True}),
]


def run_once(policy_cfg, seed, ticks, layout, people, mean_interval_s):
    cfg = {
        "sim": {"seed": seed, "layout": layout, "scenario": "default"},
        "mapping": {"mode": "given"},
        "events": {"enabled": True, "mean_interval_s": mean_interval_s, "max_dirt": 30, "max_obstacles": 6},
        "people": {"enabled": people, "count": 6, "speed_interval": 2, "litter_prob": 0.05},
        "physics": {"wet_dry_ticks": 30, "liquid_spread": True, "track_contamination": True},
        "dispatch": {**policy_cfg, "crowd_avoid": people},
        "planner": {"backend": "rule"},
    }
    sim = Simulation(cfg)
    for _ in range(ticks):
        sim.step()
    snap = sim.snapshot()
    kpi = snap["kpi"]
    st = snap["stats"]
    return {
        "mttd_s": kpi["mttd_s"] if kpi["mttd_s"] is not None else 0.0,
        "mttr_s": kpi["mttr_s"] if kpi["mttr_s"] is not None else 0.0,
        "cleaned": st["cleaned"],
        "dirt_left": st["dirt_left"],
        "obstacles": st["obstacles_cleared"],
        "dist_m": kpi["total_dist_m"],
        "util_pct": kpi["utilization_pct"],
        "eff": kpi["cleaned_per_pct_bat"],
        "avg_exp": kpi.get("avg_search_expanded", 0.0),
        "yields": kpi["yields"],
        "collisions": st["collisions"] + st["person_collisions"],
    }


def average(rows):
    keys = rows[0].keys()
    return {k: round(sum(r[k] for r in rows) / len(rows), 2) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3, help="Number of random seeds per policy")
    ap.add_argument("--ticks", type=int, default=1000, help="Simulated ticks per run (1 tick = 0.5 s)")
    ap.add_argument("--layout", default="supermarket", choices=["supermarket", "convenience", "warehouse"])
    ap.add_argument("--people", action="store_true", help="Enable dynamic shoppers & crowd avoidance")
    ap.add_argument("--interval", type=float, default=15.0, help="Mean seconds between random dirt/obstacle events")
    ap.add_argument("--csv", metavar="PATH", help="Optional CSV output path")
    ap.add_argument("--json", metavar="PATH", help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Benchmark: layout={args.layout}, ticks={args.ticks} ({args.ticks * 0.5:.0f}s), "
          f"seeds={args.seeds}, people={'on' if args.people else 'off'}\n")
    header = (f"{'Policy':<16} {'MTTD(s)':>8} {'MTTR(s)':>8} {'Cleaned':>8} {'Left':>6} "
              f"{'Obs':>5} {'Dist(m)':>8} {'Util%':>7} {'Eff':>6} {'AvgExp':>7} {'Yield':>7} {'Coll':>5}")
    print(header)
    print("-" * len(header))

    summary = []
    for name, pcfg in POLICIES:
        runs = [run_once(pcfg, seed=100 + i, ticks=args.ticks, layout=args.layout,
                         people=args.people, mean_interval_s=args.interval)
                for i in range(args.seeds)]
        avg = average(runs)
        row = {"policy": name, **avg}
        summary.append(row)
        print(f"{name:<16} {avg['mttd_s']:8.1f} {avg['mttr_s']:8.1f} {avg['cleaned']:8.1f} {avg['dirt_left']:6.1f} "
              f"{avg['obstacles']:5.1f} {avg['dist_m']:8.1f} {avg['util_pct']:7.1f} {avg['eff']:6.2f} "
              f"{avg['avg_exp']:7.1f} {avg['yields']:7.1f} {avg['collisions']:5.1f}")

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"Saved CSV: {args.csv}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": summary}, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON: {args.json}")


if __name__ == "__main__":
    main()
