"""Local web server for the dashboard: runs the simulation in a background thread, records frames
for timeline replay, serves JSON/CSV/camera endpoints, and exposes policy/fault/layout controls."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .asr import start_service
from .engine import Simulation
from .recorder import Recorder, telemetry_to_csv

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.tps = float(cfg.get("sim", {}).get("ticks_per_second", 6))
        self.paused = False
        self.layout = cfg.get("sim", {}).get("layout", "supermarket")
        self.sim = Simulation(cfg, layout=self.layout)
        self.recorder = Recorder(maxlen=600, every=2, enabled=True)
        self.recorder.maybe_record(self.sim)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            if not self.paused:
                with self.lock:
                    self.sim.step()
                    self.recorder.maybe_record(self.sim)
            time.sleep(1.0 / max(self.tps, 0.5))

    def reset(self, remap=False, layout=None):
        with self.lock:
            if layout:
                self.layout = layout
            self.sim = Simulation(self.cfg, remap=remap, layout=self.layout)
            self.recorder.clear()
            self.recorder.maybe_record(self.sim)


def make_handler(runner):
    # Ensure Webots Bridge objects without a recorder attribute still work seamlessly
    if not hasattr(runner, "recorder"):
        runner.recorder = Recorder(maxlen=600, every=2, enabled=True)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(WEB_DIR), **kw)

        def log_message(self, *args):
            pass

        def end_headers(self):
            if not self.path.startswith("/api/"):  # dashboard files: always check for a newer version
                self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _download(self, body_bytes, mime, filename):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _camera(self, rid, fps):
            """Latest JPEG from a robot's camera (Webots only). Asking for it keeps that camera on."""
            frames = getattr(runner, "frames_dir", None)
            if not frames:
                return self._json({"ok": False, "error": "no cameras in this simulator"}, 404)
            if not runner.sim.robot(rid):
                return self._json({"ok": False, "error": "unknown robot"}, 404)
            with open(os.path.join(frames, f"{rid}.want"), "w") as f:
                f.write(str(fps))
            try:
                with open(os.path.join(frames, f"{rid}.jpg"), "rb") as f:
                    mtime = os.fstat(f.fileno()).st_mtime_ns
                    body = f.read()
            except OSError:
                return self._json({"ok": False, "error": "no frame yet"}, 404)
            det = self._detections(frames, rid, mtime)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("X-Detections", json.dumps(det) if det else "off")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @staticmethod
        def _detections(frames, rid, mtime):
            """YOLO boxes for exactly this frame (the worker needs a few ms, so wait briefly for it)."""
            path = os.path.join(frames, f"{rid}.det.json")
            for _ in range(10):
                try:
                    if time.time() - os.path.getmtime(path) > 5:
                        return None
                    with open(path) as f:
                        det = json.load(f)
                except (OSError, ValueError):
                    return None
                if det.get("frame") == mtime:
                    return det
                time.sleep(0.01)
            return {**det, "stale": True}

        def _scene(self):
            """Latest picture of the whole Webots 3D view. Asking for it keeps the export on."""
            frames = getattr(runner, "frames_dir", None)
            if not frames:
                return self._json({"ok": False, "error": "no 3D view in this simulator"}, 404)
            with open(os.path.join(frames, "_scene.want"), "w") as f:
                f.write("1")
            try:
                with open(os.path.join(frames, "_scene.jpg"), "rb") as f:
                    body = f.read()
            except OSError:
                return self._json({"ok": False, "error": "no frame yet"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/scene.jpg":
                return self._scene()
            cam = re.fullmatch(r"/api/camera/(\w+)\.jpg", url.path)
            if cam:
                fps = float(parse_qs(url.query).get("fps", ["2"])[0])
                return self._camera(cam.group(1), max(0.5, min(15.0, fps)))
            if url.path == "/api/map":
                with runner.lock:
                    info = runner.sim.map_info()
                info["cameras"] = bool(getattr(runner, "frames_dir", None))
                info["asr_audio"] = bool(getattr(runner.sim.robots[0].asr, "audio", False))
                return self._json(info)
            if url.path == "/api/state":
                with runner.lock:
                    snap = runner.sim.snapshot()
                    rec = runner.recorder.info()
                snap.update(paused=runner.paused, tps=runner.tps, replay=rec)
                return self._json(snap)
            if url.path == "/api/replay/frame":
                idx = int(parse_qs(url.query).get("i", ["0"])[0])
                with runner.lock:
                    fr = runner.recorder.frame(idx)
                    rec = runner.recorder.info()
                if fr is None:
                    return self._json({"ok": False, "error": "no frames recorded"}, 404)
                return self._json({**fr, "paused": True, "tps": runner.tps, "replay": rec, "replay_index": idx})
            if url.path == "/api/replay/export":
                with runner.lock:
                    body = runner.recorder.export_json(runner.sim.map_info()).encode("utf-8")
                return self._download(body, "application/json; charset=utf-8", "cleansim_replay.json")
            if url.path == "/api/export/csv":
                with runner.lock:
                    csv_text = telemetry_to_csv(list(runner.sim.console.telemetry), runner.sim.console.kpi_summary())
                return self._download(csv_text.encode("utf-8-sig"), "text/csv; charset=utf-8", "cleansim_telemetry.csv")
            return super().do_GET()

        def _voice(self, rid):
            audio = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            with runner.lock:
                robot = runner.sim.robot(rid) or runner.sim.robots[0]
            if not getattr(robot.asr, "audio", False):
                return self._json({"ok": False, "error": "asr backend is not whisper"}, 409)
            t0 = time.perf_counter()
            try:
                text = robot.asr.transcribe(audio)
            except OSError:
                return self._json({"ok": False, "error": "Whisper 服務沒有回應"}, 503)
            ms = round((time.perf_counter() - t0) * 1000)
            if not text:
                return self._json({"ok": True, "robot": robot.id, "text": "", "ms": ms})
            with runner.lock:
                rid, heard = runner.sim.hear(text, robot.id)
            return self._json({"ok": True, "robot": rid, "text": heard, "ms": ms})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/api/voice":
                return self._voice(parse_qs(url.query).get("robot", ["S1"])[0])
            data = self._body()
            if url.path == "/api/command":
                text = (data.get("text") or "").strip()
                if not text:
                    return self._json({"ok": False, "error": "empty"}, 400)
                with runner.lock:
                    rid, heard = runner.sim.hear(text, data.get("robot") or "S1")
                return self._json({"ok": True, "robot": rid, "text": heard})
            if url.path == "/api/zone" and data.get("auto"):
                with runner.lock:
                    names = runner.sim.console.label_pending_zones()
                return self._json({"ok": True, "labelled": names})
            if url.path == "/api/zone":
                with runner.lock:
                    ok, msg = runner.sim.console.label_zone(
                        str(data.get("name", "")).strip(),
                        [int(v) for v in data["rect"]],
                        custom=bool(data.get("custom", False)),
                    )
                return self._json({"ok": ok, "message": msg})
            if url.path == "/api/nogo":
                action = data.get("action", "add")
                name = str(data.get("name", "臨時禁區")).strip() or "臨時禁區"
                with runner.lock:
                    if action == "remove":
                        ok = runner.sim.console.remove_forbidden_rect(name)
                    else:
                        ok = runner.sim.console.add_forbidden_rect(name, [int(v) for v in data["rect"]])
                return self._json({"ok": ok, "name": name})
            if url.path == "/api/spawn":
                with runner.lock:
                    ok = runner.sim.spawn(data.get("kind"), data.get("type"), (int(data["x"]), int(data["y"])))
                return self._json({"ok": ok})
            if url.path == "/api/fault":
                with runner.lock:
                    ok = runner.sim.set_fault(data.get("robot"), data.get("fault"))
                return self._json({"ok": ok})
            if url.path == "/api/policy":
                with runner.lock:
                    sim = runner.sim
                    if "patrol" in data:
                        sim.console.patrol_policy = "adaptive" if data["patrol"] == "adaptive" else "round_robin"
                        sim.console._log("dispatch", f"切換巡邏策略：{sim.console.patrol_policy}")
                    if "dispatch" in data:
                        sim.console.dispatch_policy = "smart" if data["dispatch"] == "smart" else "manhattan"
                        sim.console._log("dispatch", f"切換派工策略：{sim.console.dispatch_policy}")
                    if "path" in data:
                        sim.set_path_planner(data["path"])
                        sim.console._log("dispatch", f"切換路徑協調：{sim.path_planner}")
                    if "people" in data:
                        sim.people.enabled = bool(data["people"])
                        if not sim.people.enabled:
                            sim.people.clear()
                    if "crowd_avoid" in data:
                        sim.console.crowd_avoid = bool(data["crowd_avoid"])
                    if "liquid_spread" in data:
                        sim.physics["liquid_spread"] = bool(data["liquid_spread"])
                    if "wet_dry" in data:
                        sim.physics["wet_dry_ticks"] = 30 if data["wet_dry"] else 0
                    if "drop_rate" in data:
                        sim.bus.drop_rate = max(0.0, min(0.5, float(data["drop_rate"])))
                return self._json({"ok": True})
            if url.path == "/api/layout":
                action = data.get("action", "switch")
                if action == "save":
                    name = re.sub(r"[^\w\-]", "_", str(data.get("name", "custom")).strip()) or "custom"
                    label = str(data.get("label") or name).strip()
                    with runner.lock:
                        path = runner.sim.world.save_layout(name, label)
                        info = runner.sim.map_info()
                    return self._json({"ok": True, "path": path, "map": info})
                layout = str(data.get("layout", "supermarket")).strip()
                runner.reset(remap=bool(data.get("remap", False)), layout=layout)
                with runner.lock:
                    info = runner.sim.map_info()
                return self._json({"ok": True, "map": info})
            if url.path == "/api/replay/import":
                with runner.lock:
                    ok = runner.recorder.load_json(data)
                    rec = runner.recorder.info()
                return self._json({"ok": ok, "replay": rec})
            if url.path == "/api/replay/control":
                with runner.lock:
                    if "enabled" in data:
                        runner.recorder.enabled = bool(data["enabled"])
                    if data.get("clear"):
                        runner.recorder.clear()
                    rec = runner.recorder.info()
                return self._json({"ok": True, "replay": rec})
            if url.path == "/api/control":
                action = data.get("action")
                if action == "pause":
                    runner.paused = True
                elif action == "resume":
                    runner.paused = False
                elif action == "speed":
                    runner.tps = min(40.0, max(0.5, float(data.get("value", 6))))
                elif action == "step":
                    with runner.lock:
                        runner.sim.step()
                        runner.recorder.maybe_record(runner.sim)
                elif action == "reset":
                    runner.reset()
                elif action == "remap":  # survey again from an empty map
                    runner.reset(remap=True)
                elif action == "events":  # random litter / spills / obstacles on or off; "fire" = one now
                    with runner.lock:
                        if data.get("fire"):
                            return self._json({"ok": True, "event": runner.sim.events.fire()})
                        runner.sim.events.enabled = bool(data.get("on"))
                return self._json({"ok": True, "paused": runner.paused, "tps": runner.tps})
            return self._json({"ok": False, "error": "not found"}, 404)

    return Handler


def serve(cfg, host="127.0.0.1", port=8780):
    start_service(cfg.get("asr", {}))
    runner = Runner(cfg)
    httpd = ThreadingHTTPServer((host, port), make_handler(runner))
    print(f"清潔機器人調度模擬器：http://{host}:{port}")
    httpd.serve_forever()
