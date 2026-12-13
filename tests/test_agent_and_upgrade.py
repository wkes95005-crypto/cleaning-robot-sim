"""Comprehensive unit & integration tests for all newly added Agent, Teleop, Multi-Algorithm,
Tandem Follow, Self-Healing, FIFO Queue, Live Model Switch, and HTTP API capabilities."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

from sim.agent import (
    LLMResponse,
    detect_safety_fast_path,
    split_multi_commands,
)
from sim.engine import Simulation
from sim.pathfinding import astar, dijkstra, global_search, weighted_astar
from sim.server import Runner, make_handler
from sim.world import World


class GlobalPlannersTest(unittest.TestCase):
    def test_astar_dijkstra_wastar_expansion_comparison(self):
        w = World()
        passable = lambda c: not w.blocked(c)
        start, goals = (2, 15), {(38, 15)}

        p_a, s_a = global_search(start, goals, passable, algo="astar", track_explored=True)
        p_d, s_d = global_search(start, goals, passable, algo="dijkstra", track_explored=True)
        p_w, s_w = global_search(start, goals, passable, algo="wastar", track_explored=True)

        self.assertIsNotNone(p_a)
        self.assertIsNotNone(p_d)
        self.assertIsNotNone(p_w)
        self.assertEqual(len(p_a), len(p_d))  # both A* and Dijkstra are optimal
        self.assertGreater(s_d["expanded"], s_a["expanded"])  # Dijkstra explores more nodes than A*
        self.assertLessEqual(s_w["expanded"], s_a["expanded"])  # Weighted A* expands <= A*
        self.assertTrue(s_a["explored"])
        self.assertEqual(astar(start, goals, passable), p_a)
        self.assertEqual(dijkstra(start, goals, passable), p_d)
        self.assertEqual(weighted_astar(start, goals, passable), p_w)

    def test_live_global_planner_switch_and_search_stats_in_kpi(self):
        sim = Simulation({"dispatch": {"global_planner": "dijkstra", "track_search": True}})
        for _ in range(30):
            sim.step()
        snap = sim.snapshot()
        self.assertEqual(snap["policies"]["global_planner"], "dijkstra")
        self.assertGreater(snap["kpi"]["avg_search_expanded"], 0)
        self.assertTrue(sim.set_global_planner("astar"))
        self.assertEqual(sim.snapshot()["policies"]["global_planner"], "astar")


class TeleopAndSafetyInterlockTest(unittest.TestCase):
    def test_auto_mode_blocks_manual_control_and_teleop_releases_task(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        sim.hear("去掃貨架A區", "S1")
        for _ in range(10):
            sim.step()
        t = next(x for x in sim.console.tasks.values() if x.zone == "貨架A區" and x.kind == "sweep")
        self.assertEqual(t.assignee, "S1")

        # Safety interlock: AUTO mode blocks manual move & work
        ok, msg = sim.teleop_move("S1", 0, -1)
        self.assertFalse(ok)
        self.assertIn("防呆鎖定", msg)
        ok_w, _ = sim.teleop_action("S1")
        self.assertFalse(ok_w)

        # Human override into TELEOP releases active task safely
        ok_m, _ = sim.set_control_mode("S1", "teleop")
        self.assertTrue(ok_m)
        self.assertEqual(sim.robot("S1").control_mode, "teleop")
        self.assertIsNone(sim.robot("S1").task)

        # Move manually in TELEOP & manually clean adjacent dry dirt
        s1 = sim.robot("S1")
        old_pos = s1.pos
        # Pick any free neighbor cell
        moved = False
        for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            ok_step, _ = sim.teleop_move("S1", dx, dy)
            if ok_step:
                moved = True
                break
        self.assertTrue(moved)
        self.assertNotEqual(s1.pos, old_pos)

        sim.world.add_dirt(s1.pos, "dry", tick=sim.tick)
        ok_clean, c_msg = sim.teleop_action("S1")
        self.assertTrue(ok_clean, c_msg)
        self.assertNotIn(s1.pos, sim.world.dirt)

        # Return to AUTO re-enables interlock
        ok_back, _ = sim.set_control_mode("S1", "auto")
        self.assertTrue(ok_back)
        ok_locked, _ = sim.teleop_move("S1", 0, -1)
        self.assertFalse(ok_locked)

    def test_click_to_go_arbitrary_cell(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        target = (24, 15)
        sim.world.add_dirt(target, "dry", tick=0)
        ok, msg = sim.goto_cell("S1", target, clean_around=True)
        self.assertTrue(ok, msg)
        for _ in range(120):
            sim.step()
            if target not in sim.world.dirt:
                break
        self.assertNotIn(target, sim.world.dirt)


class SafetyFastPathAndAgentTest(unittest.TestCase):
    def test_safety_fast_path_detection_and_zero_ms_execution(self):
        self.assertEqual(detect_safety_fast_path("急停"), "emergency_stop_all")
        self.assertEqual(detect_safety_fast_path("緊急停止！"), "emergency_stop_all")
        self.assertEqual(detect_safety_fast_path("E-STOP"), "emergency_stop_all")
        self.assertEqual(detect_safety_fast_path("停下來"), "emergency_stop_self")
        self.assertEqual(detect_safety_fast_path("全部取消"), "cancel_all")
        self.assertIsNone(detect_safety_fast_path("先清理生鮮區，然後停下來"))

        sim = Simulation()
        t0 = time.perf_counter()
        sim.hear("急停", "S1")
        for _ in range(3):
            sim.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.assertLess(elapsed_ms, 500)
        self.assertEqual(sim.console.held, {"A1", "M1", "S1", "S2"})
        last = sim.console.chat[-1]
        self.assertTrue(last.get("meta", {}).get("fast_path"))

    def test_split_multi_commands(self):
        cmds = split_multi_commands("1. 開啟掃拖跟隨；\n2. 切到 Dijkstra 全域規劃；3、清理最髒的區域")
        self.assertEqual(cmds, ["開啟掃拖跟隨", "切到 Dijkstra 全域規劃", "清理最髒的區域"])

    def test_rule_sensing_gated_dirtiest_and_policy_voice(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        # Put 4 dirt cells in 冷凍區 and 1 in 入口 -> 冷凍區 is dirtiest
        for c in ((15, 2), (16, 2), (17, 2), (18, 2)):
            sim.world.add_dirt(c, "wet", tick=0)
            sim.console.known_dirt[c] = {"label": "wet", "conf": 0.95}
        sim.world.add_dirt((44, 26), "dry", tick=0)
        sim.console.known_dirt[(44, 26)] = {"label": "dry", "conf": 0.95}

        sim.hear("幫我找目前最髒的區域並去清理", "M1")
        for _ in range(5):
            sim.step()
        self.assertTrue(any(t.zone == "冷凍區" for t in sim.console.tasks.values()))
        last = sim.console.chat[-1]
        mid = last.get("meta", {}).get("mission_id")
        tr = sim.console.agent.traces_snapshot().get(mid)
        self.assertIsNotNone(tr)
        tool_names = [e["action"] for e in tr["events"] if e["type"] == "tool_call"]
        self.assertEqual(tool_names, ["find_dirtiest_zone", "clean_zone"])

        # Voice policy switching
        sim.hear("開啟掃拖跟隨並切換全域規劃為 Dijkstra", "S1")
        for _ in range(5):
            sim.step()
        self.assertTrue(sim.console.tandem_follow)
        self.assertEqual(sim.global_planner, "dijkstra")

    def test_mock_llm_closed_loop_sensing_replan_and_failure_recovery(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        # Put dirt in 生鮮區 and mark 促銷區 as forbidden
        sim.world.add_dirt((4, 3), "dry", tick=0)
        sim.console.known_dirt[(4, 3)] = {"label": "dry", "conf": 0.95}
        sim.console.add_forbidden_rect("促銷區", sim.console.zones["促銷區"])

        # Mock LLM returns speculative wrong guess in Round 1 (after find_dirtiest_zone)
        # Engine MUST interrupt speculative clean_zone, feed back real dirtiest_zone=生鮮區,
        # and Round 2 picks 生鮮區!
        replies = [
            {
                "thought": "先查最髒區域",
                "plan": [
                    {"action": "find_dirtiest_zone", "args": {"kind": "any"}},
                    {"action": "clean_zone", "args": {"zone": "入口", "mode": "sweep"}},  # speculative guess!
                ],
                "reply": "",
            },
            {
                "thought": "觀測結果確認最髒是生鮮區，改派清理生鮮區",
                "plan": [{"action": "clean_zone", "args": {"zone": "生鮮區", "mode": "sweep"}}],
                "reply": "已依即時感測結果派工清掃最髒的生鮮區。",
            },
        ]
        call_idx = [0]

        def fake_chat(messages, schema):
            idx = min(call_idx[0], len(replies) - 1)
            call_idx[0] += 1
            obj = replies[idx]
            return LLMResponse(
                parsed=obj, raw_text=json.dumps(obj, ensure_ascii=False),
                latency_ms=42, prompt_tokens=300, completion_tokens=50, model="mock:4b",
            )

        agent = sim.console.agent
        agent.llm_client.chat_structured = fake_chat
        events = []
        res = agent.engine.run_llm_mission(
            user_text="清理目前最髒的區域",
            rid="S1",
            heard_zone="充電站",
            heard_cell=sim.robot("S1").pos,
            cancel_event=threading.Event(),
            emit=lambda et, f: events.append((et, f)),
            set_state=lambda s, d: None,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(call_idx[0], 2)
        self.assertTrue(any(t.zone == "生鮮區" for t in sim.console.tasks.values()))
        self.assertFalse(any(t.zone == "入口" for t in sim.console.tasks.values()))

        # Failure self-healing re-plan: Round 1 hits forbidden 促銷區 -> Round 2 unforbids & cleans
        replies2 = [
            {"thought": "清理促銷區", "plan": [{"action": "clean_zone", "args": {"zone": "促銷區", "mode": "mop"}}], "reply": ""},
            {
                "thought": "促銷區被禁區封閉，先解除禁區再派工",
                "plan": [
                    {"action": "unforbid_zone", "args": {"zone": "促銷區"}},
                    {"action": "clean_zone", "args": {"zone": "促銷區", "mode": "mop"}},
                ],
                "reply": "已解除促銷區禁區並派拖地機清理。",
            },
        ]
        call_idx[0] = 0
        agent.llm_client.chat_structured = lambda msgs, sc: (
            LLMResponse(
                parsed=replies2[min(call_idx[0], 1)],
                raw_text=json.dumps(replies2[min(call_idx[0], 1)], ensure_ascii=False),
                latency_ms=35, prompt_tokens=280, completion_tokens=40, model="mock:4b",
            )
            if not call_idx.__setitem__(0, call_idx[0] + 1) else None
        )
        res2 = agent.engine.run_llm_mission(
            user_text="去拖促銷區",
            rid="M1",
            heard_zone="充電站",
            heard_cell=sim.robot("M1").pos,
            cancel_event=threading.Event(),
            emit=lambda et, f: None,
            set_state=lambda s, d: None,
        )
        self.assertTrue(res2["ok"])
        self.assertNotIn("促銷區", sim.console.forbidden_zones)
        self.assertTrue(any(t.zone == "促銷區" and t.kind == "mop" for t in sim.console.tasks.values()))

    def test_fifo_batch_queue_and_live_model_switch_with_resume(self):
        sim = Simulation({"sim": {"scenario": "empty"}})
        agent = sim.console.agent
        # Enqueue 3 commands in FIFO batch under rule mode -> strictly sequential
        r = sim.robot("S1")
        agent.submit("S1", "開啟掃拖跟隨；切到 Dijkstra 全域規劃；把促銷區圍起來當施工禁區", r.pos, "充電站", force_batch=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = agent.status_snapshot()
            if st["active_command"] is None and st["queue_length"] == 0 and st["completed_count"] >= 3:
                break
            time.sleep(0.05)
        self.assertTrue(sim.console.tandem_follow)
        self.assertEqual(sim.global_planner, "dijkstra")
        self.assertIn("促銷區", sim.console.forbidden_zones)

        # Mock Ollama model switch: rule -> mock_a -> mock_b verifies unload + warmup
        unloaded, warmed = [], []
        agent.llm_client.check_health = lambda timeout=3.0: {
            "online": True, "provider": "ollama", "base_url": "http://mock",
            "model": agent.llm_client.model, "model_available": True,
            "available_models": ["gemma3:4b", "llama3.2:3b"], "error": "",
        }
        agent.llm_client.unload = lambda m=None: (unloaded.append(m), True)[1]
        agent.llm_client.warmup = lambda system_prompt=None: (warmed.append(agent.llm_client.model), {"ok": True, "warmup_ms": 12})[1]

        # Test mid-flight pause-and-resume across model switch (gemma3:4b -> llama3.2:3b)
        started_slow = threading.Event()
        seen_models = []

        def slow_or_fast_chat(messages, schema):
            m = agent.llm_client.model
            seen_models.append(m)
            if m == "gemma3:4b":
                started_slow.set()
                time.sleep(0.5)
                obj = {"thought": "慢模型", "plan": [], "reply": "慢模型完成"}
            else:
                obj = {
                    "thought": "由新模型接續執行",
                    "plan": [{"action": "unforbid_zone", "args": {"zone": "促銷區"}}],
                    "reply": "已由 llama3.2:3b 接續解除促銷區禁區！",
                }
            return LLMResponse(
                parsed=obj, raw_text=json.dumps(obj, ensure_ascii=False),
                latency_ms=20, prompt_tokens=150, completion_tokens=30, model=m,
            )

        agent.llm_client.chat_structured = slow_or_fast_chat
        res1 = agent.switch_model("gemma3:4b", background=False)
        self.assertTrue(res1["ok"])
        self.assertEqual(agent.active_model, "gemma3:4b")
        self.assertIn("gemma3:4b", warmed)

        # Submit task while gemma3:4b is active, then switch to llama3.2:3b mid-flight
        agent.submit("S1", "解除促銷區禁區", r.pos, "充電站", force_batch=True)
        self.assertTrue(started_slow.wait(timeout=3.0))
        res2 = agent.switch_model("llama3.2:3b", background=False)
        self.assertTrue(res2["ok"])
        self.assertEqual(agent.active_model, "llama3.2:3b")
        self.assertIn("gemma3:4b", unloaded)
        self.assertIn("llama3.2:3b", warmed)
        # Wait for llama3.2:3b to auto-resume and finish the interrupted task
        deadline2 = time.monotonic() + 5.0
        while time.monotonic() < deadline2:
            if "促銷區" not in sim.console.forbidden_zones:
                break
            time.sleep(0.05)
        self.assertNotIn("促銷區", sim.console.forbidden_zones)
        self.assertIn("llama3.2:3b", seen_models)

        res3 = agent.switch_model("rule", background=False)
        self.assertTrue(res3["ok"])
        self.assertIn("llama3.2:3b", unloaded)


class AutonomousSelfHealingAndTandemTest(unittest.TestCase):
    def test_reactive_congestion_auto_upgrades_to_whca(self):
        sim = Simulation({"dispatch": {"path_planner": "reactive", "self_heal": True}})
        self.assertEqual(sim.path_planner, "reactive")
        # Simulate 6 yield bursts within 60 ticks
        for _ in range(6):
            sim.tick += 2
            sim.console._on_yield("S2", "S1", (20, 15))
        self.assertEqual(sim.path_planner, "whca")
        self.assertGreaterEqual(sim.console.stats["self_heals"], 1)
        self.assertTrue(any(e["type"] == "self_heal" for e in sim.console.agent_events_snapshot()))

    def test_unreachable_dirt_triggers_urgent_obstacle_clear_self_heal(self):
        sim = Simulation({"sim": {"scenario": "empty"}, "dispatch": {"self_heal": True}})
        obs = sim.world.add_obstacle((21, 16), "box")
        oid = obs.id
        sim.console.known_obstacles[oid] = {"cell": (21, 16), "kind": "box", "movable": True, "stored": False}
        t = sim.console._new_task(kind="sweep", role="sweeper", priority=1, waypoints=[(21, 15)], cells={(21, 15)}, title="test")
        sim.console._on_skipped("S1", t.id, (21, 15))
        self.assertGreaterEqual(sim.console.stats["self_heals"], 1)
        clear_tasks = [x for x in sim.console.tasks.values() if x.kind == "clear" and x.obstacle_id == oid]
        self.assertTrue(clear_tasks and clear_tasks[0].priority == 3)

    def test_tandem_sweeper_mopper_follow_mode(self):
        sim = Simulation({
            "sim": {"scenario": "default"},
            "dispatch": {"tandem_follow": True, "path_planner": "whca"},
        })
        followed = False
        for _ in range(250):
            sim.step()
            if sim.robot("M1").follow_target in ("S1", "S2"):
                followed = True
        self.assertTrue(followed, "M1 should enter tandem follow behind an active sweeper")
        self.assertEqual(sim.collisions, 0)


class ExtendedHttpEndpointsTest(unittest.TestCase):
    def test_health_models_queue_teleop_goto_policy_endpoints(self):
        runner = Runner({"sim": {"scenario": "empty"}, "planner": {"backend": "rule"}})
        runner.paused = True
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(runner))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        def req(path, body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            r = urllib.request.Request(
                f"{base}{path}", data=data,
                headers={"Content-Type": "application/json"} if data else {},
                method="POST" if data is not None else "GET",
            )
            try:
                with urllib.request.urlopen(r, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        try:
            code, h = req("/api/health")
            self.assertEqual(code, 200)
            self.assertTrue(h["ok"])
            self.assertEqual(h["agent"]["model"], "rule")

            code, m = req("/api/agent/models")
            self.assertEqual(code, 200)
            self.assertEqual(m["model"], "rule")

            # Teleop safety interlock rejects move in AUTO mode with HTTP 409
            code, resp = req("/api/teleop", {"action": "move", "robot": "S1", "dx": 0, "dy": -1})
            self.assertEqual(code, 409)
            self.assertTrue(resp.get("locked"))

            # Switch to TELEOP -> move succeeds
            code, resp = req("/api/teleop", {"action": "mode", "robot": "S1", "mode": "teleop"})
            self.assertEqual(code, 200)
            self.assertTrue(resp["ok"])

            # E-STOP always succeeds (200)
            code, resp = req("/api/teleop", {"action": "estop"})
            self.assertEqual(code, 200)
            self.assertTrue(resp["ok"])

            # Click-to-Go
            code, resp = req("/api/goto", {"robot": "S1", "x": 24, "y": 15, "clean_around": True})
            self.assertEqual(code, 200)
            self.assertTrue(resp["ok"])

            # Extended Policy updates
            code, resp = req("/api/policy", {
                "global_planner": "dijkstra",
                "local_controller": "dwb",
                "tandem_follow": True,
                "self_heal": True,
                "track_search": True,
            })
            self.assertEqual(code, 200)
            self.assertEqual(resp["applied"]["global_planner"], "dijkstra")
            self.assertEqual(resp["applied"]["local_controller"], "dwb")
            self.assertTrue(resp["applied"]["tandem_follow"])

            # Queue API (config + clear + abort)
            code, resp = req("/api/agent/queue", {"action": "config", "auto_clear_context": True})
            self.assertEqual(code, 200)
            code, resp = req("/api/agent/queue", {"action": "abort"})
            self.assertEqual(code, 200)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
