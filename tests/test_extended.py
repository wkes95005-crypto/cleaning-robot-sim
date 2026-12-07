"""Unit and integration tests for all extended features:
- Multi-layout worlds & map editor save/load
- Dynamic shoppers (crowd avoidance, social yielding, zero person collisions, footprint contamination)
- Cleaning physics (sweeper dustbin emptying, wet floor drying cooldown, liquid spreading)
- WHCA* spacetime reservation MAPF & edge-swap avoidance
- Smart BFS dispatch & UCB adaptive hotspot patrol
- Fault tolerance (offline heartbeat timeout + task takeover, stuck/sensor faults, bus packet loss)
- 2D Localization (ParticleFilterLocalizer & scan_match_2d)
- Multi-class visual perception (dirt + obstacles/cables projection & SimDetector visual obstacles)
- Extended interactive planner (query, cancel, prioritize, schedule, forbid/unforbid, multi-turn clarify, custom zones)
- Recorder, timeline replay, CSV/JSON export, and HTTP server endpoints
"""
import json
import math
import random
import tempfile
import unittest
from http.server import ThreadingHTTPServer
import threading
import urllib.request

from sim.bus import Bus
from sim.engine import Simulation
from sim.localization import ParticleFilterLocalizer, scan_match_2d
from sim.mapping import OccupancyMap
from sim.pathfinding import ReservationTable, coop_astar
from sim.perception import Detection, SimDetector, yolo_detections
from sim.planner import RulePlanner, plan_schema, validate
from sim.recorder import Recorder, telemetry_to_csv
from sim.server import Runner, make_handler
from sim.world import CELL_M, World, available_layouts, load_layout_spec


class MultiLayoutAndEditorTest(unittest.TestCase):
    def test_builtin_layouts_load_and_run(self):
        names = {x["name"] for x in available_layouts()}
        self.assertTrue({"supermarket", "convenience", "warehouse"} <= names)
        for name in ("convenience", "warehouse"):
            sim = Simulation({"sim": {"layout": name}})
            for _ in range(80):
                sim.step()
            self.assertEqual(sim.collisions, 0, name)
            self.assertEqual(sim.world.layout_name, name)

    def test_map_editor_wall_toggle_and_save(self):
        sim = Simulation({"sim": {"layout": "convenience", "scenario": "empty"}})
        c = (8, 7)  # interior main aisle floor
        self.assertTrue(sim.world.is_floor(c))
        self.assertTrue(sim.edit_wall(c, True))
        self.assertFalse(sim.world.is_floor(c))
        self.assertTrue(sim.console.map.is_occupied(c))
        self.assertTrue(sim.edit_wall(c, False))
        self.assertTrue(sim.world.is_floor(c))
        self.assertTrue(sim.console.map.is_free(c))
        d = sim.world.to_layout_dict("custom_test", "測試賣場")
        spec = load_layout_spec({"name": d["name"], "label": d["label"], "w": d["w"], "h": d["h"],
                                 "walls": {tuple(x) for x in d["walls"]},
                                 "zones": {k: (tuple(v["rect"]), v["aliases"]) for k, v in d["zones"].items()},
                                 "patrol_zones": d["patrol_zones"], "docks": [tuple(x) for x in d["docks"]],
                                 "drop_cells": [tuple(x) for x in d["drop_cells"]]})
        w2 = World(spec)
        self.assertEqual((w2.w, w2.h), (sim.world.w, sim.world.h))


class PeopleAndPhysicsTest(unittest.TestCase):
    def test_dynamic_shoppers_move_with_zero_collisions(self):
        sim = Simulation({
            "people": {"enabled": True, "count": 6, "speed_interval": 2, "litter_prob": 0.15, "track_wet": True},
            "physics": {"wet_dry_ticks": 25, "liquid_spread": True, "spread_interval_ticks": 40, "track_contamination": True},
            "events": {"enabled": True, "mean_interval_s": 12},
        })
        for _ in range(300):
            sim.step()
        self.assertEqual(sim.collisions, 0)
        self.assertEqual(sim.person_collisions, 0)
        self.assertGreater(len(sim.people.people), 0)
        self.assertTrue(sim.snapshot()["people"])

    def test_sweeper_dustbin_triggers_dock_and_empties(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        s1 = sim.robot("S1")
        sim.occupied.discard(s1.pos)
        s1.pos = (10, 26)  # out on the floor near docks, not already parked on dock
        sim.occupied.add(s1.pos)
        s1.mode = None
        s1.dustbin = 92.0  # full dustbin
        for _ in range(50):
            sim.step()
        self.assertTrue(any("集塵盒已滿" in e["text"] for e in sim.console.log))
        self.assertLess(s1.dustbin, 10.0)

    def test_mopping_leaves_drying_wet_floor_and_expires(self):
        sim = Simulation({"sim": {"scenario": "empty"}, "physics": {"wet_dry_ticks": 20}})
        m1 = sim.robot("M1")
        spot = (m1.pos[0], m1.pos[1] - 1)
        sim.world.add_dirt(spot, "wet", tick=0)
        for _ in range(25):
            sim.step()
            if spot in sim.world.wet_floor:
                break
        self.assertIn(spot, sim.world.wet_floor)
        for _ in range(25):
            sim.step()
        self.assertNotIn(spot, sim.world.wet_floor)

    def test_unattended_liquid_spreads(self):
        sim = Simulation({"sim": {"scenario": "empty"},
                          "physics": {"liquid_spread": True, "spread_interval_ticks": 20}})
        sim.console.auto_patrol = False
        sim.world.add_dirt((25, 10), "wet", tick=0)
        for _ in range(300):
            sim.step()
            if len(sim.world.dirt) > 1:
                break
        self.assertGreater(len(sim.world.dirt), 1)


class WhcaAndDispatchTest(unittest.TestCase):
    def test_reservation_table_prevents_head_on_swap_and_finds_sidestep(self):
        # Narrow 1-cell corridor with one passing alcove at (3, 1)
        floor = {(x, 0) for x in range(5)} | {(3, 1)}
        res = ReservationTable(horizon=10)
        # Robot A moves right along y=0 from (0,0) to (4,0)
        path_a = [(1, 0), (2, 0), (3, 0), (4, 0)]
        res.reserve_path("A", (0, 0), path_a, t0=0)
        # Robot B starts at (4,0) wanting (0,0) -> must sidestep into alcove (3,1) to let A pass
        path_b = coop_astar((4, 0), {(0, 0)}, lambda c: c in floor, res, "B", t0=0)
        self.assertIsNotNone(path_b)
        self.assertIn((3, 1), path_b)
        self.assertEqual(path_b[-1], (0, 0))
        # Verify no vertex or edge-swap conflict with A
        cur_b = (4, 0)
        for t, nxt_b in enumerate(path_b):
            self.assertFalse(res.conflict("B", cur_b, nxt_b, t))
            cur_b = nxt_b

    def test_adaptive_patrol_learns_hotspot_heatmap(self):
        sim = Simulation({"dispatch": {"patrol_policy": "adaptive", "cost_policy": "smart", "path_planner": "whca"},
                          "events": {"enabled": True, "mean_interval_s": 8}})
        for _ in range(350):
            sim.step()
        self.assertTrue(sim.console.heatmap)
        self.assertTrue(sim.console.zone_dirt_hits)
        self.assertGreater(sim.console.total_patrols, 0)
        kpi = sim.console.kpi_summary()
        self.assertIsNotNone(kpi["mttd_s"])
        self.assertGreater(kpi["total_dist_m"], 0)


class FaultToleranceAndCommsTest(unittest.TestCase):
    def test_offline_heartbeat_watchdog_releases_task_for_takeover(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        sim.hear("去掃貨架A區", "S1")
        for _ in range(15):
            sim.step()
        t = next(x for x in sim.console.tasks.values() if x.zone == "貨架A區" and x.kind == "sweep")
        self.assertEqual(t.assignee, "S1")
        # Inject offline fault on S1 -> watchdog times out, releases pinned task, S2 takes over
        sim.set_fault("S1", "offline")
        for _ in range(35):
            sim.step()
        self.assertIn("S1", sim.console.faulted)
        self.assertEqual(t.assignee, "S2")
        # Repair S1 -> returns to healthy state
        sim.set_fault("S1", "none")
        for _ in range(5):
            sim.step()
        self.assertNotIn("S1", sim.console.faulted)

    def test_degraded_bus_drops_telemetry_but_keeps_reliable_commands(self):
        bus = Bus(latency=1, drop_rate=0.5, jitter=2, seed=42)
        for i in range(100):
            bus.send("S1", "console", "status", {"n": i})
        self.assertGreater(bus.dropped, 10)
        # Reliable topics are never dropped randomly
        for i in range(20):
            ok = bus.send("S1", "console", "voice_text", {"text": "hi"})
            self.assertTrue(ok)


class LocalizationAndMultiClassVisionTest(unittest.TestCase):
    def _synthetic_ranges(self, world, x, y, yaw, n=180, max_r=4.0):
        gx, gy = x / CELL_M + world.w / 2, world.h / 2 - y / CELL_M
        fov = 2 * math.pi
        ranges = []
        for i in range(n):
            a = yaw + fov / 2 - (i + 0.5) * fov / n
            dx, dy, r = math.cos(a), -math.sin(a), -1
            for k in range(1, int(max_r / CELL_M * 32)):
                c = (math.floor(gx + dx * k / 32), math.floor(gy + dy * k / 32))
                if c in world.walls:
                    r = k / 32 * CELL_M
                    break
            ranges.append(r if 0 < r < max_r else -1)
        return ranges, fov

    def test_scan_match_and_particle_filter_reduce_pose_error(self):
        w = World()
        occ = OccupancyMap.from_world(w)
        tx, ty, tyaw = -4.25, 0.25, 0.2  # open aisle near shelves (rich lidar features)
        ranges, fov = self._synthetic_ranges(w, tx, ty, tyaw)
        noisy = (tx + 0.14, ty - 0.12, tyaw + 0.06)
        refined, _ = scan_match_2d(occ, noisy, ranges, fov, 4.0)
        err_before = math.hypot(noisy[0] - tx, noisy[1] - ty)
        err_after = math.hypot(refined[0] - tx, refined[1] - ty)
        self.assertLess(err_after, err_before)

        pf = ParticleFilterLocalizer(occ, noisy, n_particles=60, seed=7, init_spread=(0.2, 0.2, 0.1))
        for _ in range(5):
            pf.predict(0.0, 0.0, noise=(0.01, 0.01, 0.01))
            pf.update(ranges, fov, 4.0)
        pos_err, _ = pf.error((tx, ty, tyaw))
        self.assertLess(pos_err, 0.25)

    def test_multiclass_yolo_projects_dirt_and_obstacles(self):
        det = {
            "size": [320, 240],
            "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "boxes": [
                {"cls": "dry", "conf": 0.91, "xyxy": [140, 150, 180, 190]},
                {"cls": "cable", "conf": 0.85, "xyxy": [20, 165, 80, 185]},
                {"cls": "box", "conf": 0.88, "xyxy": [220, 100, 290, 185]},
            ],
        }
        to_cell = lambda px, py: (int((px + 12.0) // 0.5), int((8.0 - py) // 0.5))
        dirt_only = yolo_detections(det, to_cell, include_obstacles=False)
        all_dets = yolo_detections(det, to_cell, include_obstacles=True)
        self.assertEqual(len(dirt_only), 1)
        self.assertEqual({d.label for d in all_dets}, {"dry", "cable", "box"})
        self.assertTrue(any(d.category == "obstacle" and d.label == "cable" for d in all_dets))

    def test_sim_detector_visual_obstacles(self):
        sim = Simulation({"detector": {"visual_obstacles": True}})
        w = sim.world
        det = SimDetector(seed=1)
        obs = list(w.obstacles.values())
        found = det.detect_obstacles((21, 15), obs)
        self.assertTrue(any(d.label == "box" and d.category == "obstacle" for d in found))


class ExtendedPlannerAndDialogTest(unittest.TestCase):
    def test_query_cancel_schedule_forbid_and_multiturn_clarify(self):
        sim = Simulation({"people": {"enabled": True, "count": 3}})
        # 1. Status queries
        sim.hear("現在哪裡還沒掃？", "S1")
        for _ in range(5):
            sim.step()
        self.assertIn("髒污", sim.console.chat[-1]["text"])

        sim.hear("回報電量跟水箱", "M1")
        for _ in range(5):
            sim.step()
        self.assertIn("電量", sim.console.chat[-1]["text"])

        # 2. Scheduled delayed task (2 seconds = 4 ticks)
        sim.hear("2秒後去拖入口", "M1")
        for _ in range(3):
            sim.step()
        self.assertEqual(len(sim.console.scheduled), 1)
        for _ in range(10):
            sim.step()
        self.assertEqual(len(sim.console.scheduled), 0)
        self.assertTrue(any(t.zone == "入口" and t.kind == "mop" for t in sim.console.tasks.values()))

        # 3. Cancel task
        sim.hear("取消入口的任務", "M1")
        for _ in range(5):
            sim.step()
        self.assertFalse(any(t.zone == "入口" and t.status in ("pending", "assigned")
                             for t in sim.console.tasks.values()))

        # 4. Forbid & unforbid zone
        sim.hear("把促銷區圍起來當施工禁區", "S1")
        for _ in range(5):
            sim.step()
        self.assertIn("促銷區", sim.console.forbidden_zones)
        self.assertTrue(sim.console.custom_no_go)
        sim.hear("解除促銷區禁區", "S1")
        for _ in range(5):
            sim.step()
        self.assertNotIn("促銷區", sim.console.forbidden_zones)

        # 5. Multi-turn clarify -> follow-up zone name
        sim.hear("把那邊拖一下", "M1")
        for _ in range(5):
            sim.step()
        self.assertIn("M1", sim.console.dialog_pending)
        self.assertIn("？", sim.console.chat[-1]["text"])
        sim.hear("生鮮區", "M1")
        for _ in range(5):
            sim.step()
        self.assertNotIn("M1", sim.console.dialog_pending)
        self.assertTrue(any(t.zone == "生鮮區" and t.kind == "mop" for t in sim.console.tasks.values()))

    def test_custom_zone_naming_and_dynamic_schema(self):
        sim = Simulation()
        ok, name = sim.console.label_zone("臨時試吃區", [35, 12, 40, 14], custom=True)
        self.assertTrue(ok)
        self.assertEqual(name, "臨時試吃區")
        schema = plan_schema(["臨時試吃區"])
        self.assertIn("臨時試吃區", schema["properties"]["steps"]["items"]["properties"]["zone"]["enum"])
        plan = RulePlanner().plan("去掃臨時試吃區", {"zones": list(sim.console.zones)})
        self.assertEqual(plan["steps"], [{"action": "clean_zone", "zone": "臨時試吃區", "mode": "sweep"}])


class RecorderAndServerApiTest(unittest.TestCase):
    def test_recorder_export_import_and_csv(self):
        sim = Simulation()
        rec = Recorder(maxlen=50, every=2)
        for _ in range(20):
            sim.step()
            rec.maybe_record(sim)
        self.assertGreaterEqual(rec.info()["count"], 8)
        raw = json.loads(rec.export_json(sim.map_info()))
        rec2 = Recorder()
        self.assertTrue(rec2.load_json(raw))
        self.assertEqual(rec2.info()["count"], rec.info()["count"])
        csv_text = telemetry_to_csv(list(sim.console.telemetry), sim.console.kpi_summary())
        self.assertIn("time_s,dirt_left", csv_text)
        self.assertIn("KPI,Value", csv_text)

    def test_http_api_endpoints(self):
        runner = Runner({"sim": {"scenario": "empty"}, "mapping": {"mode": "given"}})
        runner.paused = True
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(runner))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            get = lambda p: json.loads(urllib.request.urlopen(base + p, timeout=3).read())
            post = lambda p, d: json.loads(urllib.request.urlopen(
                urllib.request.Request(base + p, data=json.dumps(d).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=3).read())
            m = get("/api/map")
            self.assertIn("layouts", m)
            self.assertTrue(post("/api/policy", {"patrol": "round_robin", "people": True})["ok"])
            self.assertTrue(post("/api/fault", {"robot": "S2", "fault": "stuck"})["ok"])
            self.assertTrue(post("/api/nogo", {"action": "add", "name": "測試禁區", "rect": [10, 10, 12, 12]})["ok"])
            self.assertTrue(post("/api/zone", {"name": "咖啡吧", "rect": [14, 10, 16, 12], "custom": True})["ok"])
            st = get("/api/state")
            self.assertEqual(st["policies"]["patrol"], "round_robin")
            self.assertIn("S2", st["faulted"])
            self.assertTrue(any(z["name"] == "咖啡吧" for z in st["map"]["zones"]))
            csv_body = urllib.request.urlopen(base + "/api/export/csv", timeout=3).read().decode("utf-8-sig")
            self.assertIn("time_s", csv_body)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
