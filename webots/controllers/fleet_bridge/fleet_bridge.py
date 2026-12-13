"""Console in Webots: the FLEET supervisor runs the same console, planner and robot agents as the 2D
simulator, and mirrors them (plus dynamic shoppers) into the 3D scene.

Supports:
- CLEANSIM_DRIVE_MODE=kinematic (default): smooth cell-to-cell digital twin motion.
- CLEANSIM_DRIVE_MODE=physics: radios target waypoints to robots over channel 8 so their real wheel
  motors + scan-matching localization drive through the store!
- Auto-activates multi-class visual obstacle/cable detection when YOLO weights contain obstacle classes.
- Timeline replay recording + CSV/JSON export on the Webots dashboard (default http://127.0.0.1:8781).
"""
import atexit
import json
import math
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from controller import Supervisor  # noqa: E402
from layout import (  # noqa: E402
    FRAMES_DIR, OBSTACLE_LOOK, ROOT,
    cell_to_xy, dirt_node, obstacle_node, parse_dirt_def, person_node, xy_to_cell,
)
from run import load_config  # noqa: E402
from sim.asr import exit_on_sigterm, start_service  # noqa: E402
from sim.engine import Simulation  # noqa: E402
from sim.mapping import scan_from_ranges  # noqa: E402
from sim.perception import OBSTACLE_LABELS, yolo_detections  # noqa: E402
from sim.recorder import Recorder  # noqa: E402
from sim.server import make_handler  # noqa: E402

PORT = int(os.environ.get("CLEANSIM_PORT", "8781"))
SNAP_DIR = os.environ.get("CLEANSIM_SNAP_DIR")
QUIT_AT = float(os.environ.get("CLEANSIM_QUIT_AT", "0"))
DRIVE_MODE = os.environ.get("CLEANSIM_DRIVE_MODE", "kinematic")


class Bridge:
    """Same interface the dashboard server expects (lock, sim, paused, tps, recorder, reset)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.paused = False
        self.tps = 4.0
        self.layout = cfg.get("sim", {}).get("layout", "supermarket")
        self.sim = Simulation(cfg, layout=self.layout)
        self.sim.console.agent.bind_sim_lock(self.lock)
        self.recorder = Recorder(maxlen=600, every=2, enabled=True)
        self.frames_dir = os.environ.get("CLEANSIM_FRAMES", FRAMES_DIR)
        os.makedirs(self.frames_dir, exist_ok=True)

    def reset(self, remap=False, layout=None):
        with self.lock:
            if layout:
                self.layout = layout
            self.sim = Simulation(self.cfg, remap=remap, layout=self.layout)
            self.sim.console.agent.bind_sim_lock(self.lock)
            self.recorder.clear()


cfg = load_config(os.path.join(ROOT, "config.toml"))
start_service(cfg.get("asr", {}))
bridge = Bridge(cfg)
server = None
bound_port = PORT
for cand in range(PORT, PORT + 11):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", cand), make_handler(bridge))
        bound_port = cand
        break
    except OSError:
        continue
if server is None:
    raise RuntimeError(f"無法綁定 Webots 儀表板埠號 ({PORT}~{PORT + 10})")
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"[fleet] console running ({DRIVE_MODE} mode), dashboard at http://127.0.0.1:{bound_port}")

DETECT_FPS = 2
yolo_py = os.path.join(ROOT, ".venv-yolo", "bin", "python")
yolo = None
if os.path.exists(yolo_py) and os.path.exists(os.path.join(ROOT, "weights", "dirt_yolov8n.pt")):
    yolo = subprocess.Popen([yolo_py, os.path.join(ROOT, "webots", "yolo_worker.py")],
                            env={**os.environ, "CLEANSIM_FRAMES": bridge.frames_dir})
    atexit.register(yolo.terminate)
    detect_flag = os.path.join(bridge.frames_dir, "_detect_fps")
    with open(detect_flag, "w") as f:
        f.write(str(DETECT_FPS))
    atexit.register(lambda: os.path.exists(detect_flag) and os.remove(detect_flag))
    exit_on_sigterm()
    print("[fleet] YOLO detector started")
else:
    print("[fleet] no YOLO weights yet: run dataset_maker and webots/train_yolo.py to enable detection boxes")

sup = Supervisor()
dt = int(sup.getBasicTimeStep())
root = sup.getRoot().getField("children")

receiver = sup.getDevice("lidar receiver")
receiver.enable(dt)
cmd_tx = sup.getDevice("cmd emitter")
latest_scan = {}
pose_log = {}
LIDAR_DEBUG = os.environ.get("CLEANSIM_LIDAR_LOG")
debug_out = open(LIDAR_DEBUG, "w") if LIDAR_DEBUG else None


def receive_scans():
    while receiver.getQueueLength() > 0:
        msg = json.loads(receiver.getString())
        receiver.nextPacket()
        latest_scan[msg["id"]] = msg
        if debug_out:
            debug_out.write(json.dumps({"msg": msg, "poses": {k: v[-40:] for k, v in pose_log.items()}}) + "\n")


used_frame = {}


def detect_source(robot):
    """YOLO boxes on this robot's newest camera frame (dirt + obstacles if weights include them)."""
    path = os.path.join(bridge.frames_dir, f"{robot.id}.det.json")
    try:
        with open(path) as f:
            det = json.load(f)
    except (OSError, ValueError):
        return None
    if det.get("frame") == used_frame.get(robot.id):
        return None
    used_frame[robot.id] = det.get("frame")
    classes = set(det.get("classes") or ())
    has_obs = bool(classes & set(OBSTACLE_LABELS))
    if has_obs:
        bridge.sim.visual_obstacles = True
    return yolo_detections(det, xy_to_cell, include_obstacles=has_obs)


def scan_source(robot):
    m = latest_scan.pop(robot.id, None)
    if m is None:
        return None
    others = [log[-1] for rid, log in pose_log.items() if rid != robot.id and log]
    # Also filter moving shoppers from static occupancy map
    people_xy = [cell_to_xy(p.pos) for p in bridge.sim.people.people]

    def on_dynamic(px, py):
        if any((px - o[1]) ** 2 + (py - o[2]) ** 2 < 0.3 ** 2 for o in others):
            return True
        return any((px - qx) ** 2 + (py - qy) ** 2 < 0.3 ** 2 for qx, qy in people_xy)

    return scan_from_ranges(m["x"], m["y"], m["yaw"], m["ranges"], m["fov"], m["max"], dynamic=on_dynamic)


def scene_dirt():
    out = {}
    for i in range(root.getCount()):
        node = root.getMFNode(i)
        name = node.getDef()
        if name.startswith("DIRT_"):
            cell, kind = parse_dirt_def(name)
            out[cell] = (kind, node)
    return out


def sync_scene(sim):
    """Mirror 3D dirt, obstacles, and dynamic shoppers to match the console's world."""
    want = {c: d.kind for c, d in sim.world.dirt.items()}
    for cell, (kind, node) in scene_dirt().items():
        if want.get(cell) != kind:
            node.remove()
    have = scene_dirt()
    for cell, kind in want.items():
        if cell not in have:
            root.importMFNodeFromString(-1, dirt_node(cell, kind))
    for o in sim.world.obstacles.values():
        if sup.getFromDef(f"OBS_{o.id}") is None:
            root.importMFNodeFromString(-1, obstacle_node(o.id, o.kind, o.cell or (0, 0)))
        if o.cell:
            x, y = cell_to_xy(o.cell)
            z = 0.001 if o.kind == "cable" else OBSTACLE_LOOK[o.kind][2] / 2
            sup.getFromDef(f"OBS_{o.id}").getField("translation").setSFVec3f([x, y, z])
    want_people = {p.id: p for p in sim.people.people}
    for pid, p in want_people.items():
        x, y = cell_to_xy(p.pos)
        node = sup.getFromDef(f"PERSON_{pid}")
        if node is None:
            root.importMFNodeFromString(-1, person_node(pid, p.kind, x, y, -p.heading))
        else:
            node.getField("translation").setSFVec3f([x, y, 0.0])
            node.getField("rotation").setSFRotation([0, 0, 1, -p.heading])
    for i in range(root.getCount() - 1, -1, -1):
        name = root.getMFNode(i).getDef()
        if name.startswith("OBS_") and int(name[4:]) not in sim.world.obstacles:
            root.getMFNode(i).remove()
        elif name.startswith("PERSON_") and name[7:] not in want_people:
            root.getMFNode(i).remove()


SCENE_PERIOD = 0.5
scene_want = os.path.join(bridge.frames_dir, "_scene.want")
scene_tmp = os.path.join(bridge.frames_dir, "_scene.tmp.jpg")
scene_jpg = os.path.join(bridge.frames_dir, "_scene.jpg")
scene_pending, scene_last = False, 0.0


def export_scene():
    global scene_pending, scene_last
    if scene_pending and os.path.exists(scene_tmp):
        os.replace(scene_tmp, scene_jpg)
        scene_pending = False
    now = time.time()
    if scene_pending or now - scene_last < SCENE_PERIOD:
        return
    try:
        if now - os.path.getmtime(scene_want) > 3:
            return
    except OSError:
        return
    sup.exportImage(scene_tmp, 80)
    scene_pending, scene_last = True, now


current, prev, heading, last_tick, last_sync = None, {}, {}, 0.0, 0.0
next_snap = 2.0
while sup.step(dt) != -1:
    t = sup.getTime()
    receive_scans()
    export_scene()
    with bridge.lock:
        sim = bridge.sim
        sim.scan_source = scan_source
        sim.detect_source = detect_source if yolo else None
        if sim is not current:
            current, last_tick = sim, t
            prev = {r.id: r.pos for r in sim.robots}
            heading = {r.id: math.pi / 2 for r in sim.robots}
            sync_scene(sim)
        interval = 1.0 / bridge.tps
        if not bridge.paused and t - last_tick >= interval:
            prev = {r.id: r.pos for r in sim.robots}
            sim.step()
            bridge.recorder.maybe_record(sim)
            last_tick = t
            sync_scene(sim)
        elif bridge.paused and t - last_sync >= 0.5:
            sync_scene(sim)
            last_sync = t
        alpha = min(1.0, (t - last_tick) / interval)
        for r in sim.robots:
            (ax, ay), (bx, by) = cell_to_xy(prev[r.id]), cell_to_xy(r.pos)
            if (ax, ay) != (bx, by):
                heading[r.id] = math.atan2(by - ay, bx - ax)
            node = sup.getFromDef(r.id)
            if DRIVE_MODE == "physics" and cmd_tx:
                # Radio target waypoint, local controller (pure_pursuit/dwb), teleop velocity & arm lift
                cmd_tx.send(json.dumps({
                    "id": r.id,
                    "target": [bx, by],
                    "carrying": bool(r.carrying),
                    "controller": sim.local_controller,
                    "control_mode": r.control_mode,
                    "teleop_vw": list(r.teleop_vel),
                }).encode())
                p = node.getPosition()
                x, y = p[0], p[1]
            else:
                x, y = ax + (bx - ax) * alpha, ay + (by - ay) * alpha
                node.getField("translation").setSFVec3f([x, y, 0.0])
                node.getField("rotation").setSFRotation([0, 0, 1, heading[r.id]])
                node.resetPhysics()
                if cmd_tx:
                    cmd_tx.send(json.dumps({"id": r.id, "carrying": bool(r.carrying)}).encode())
            log = pose_log.setdefault(r.id, [])
            log.append((round(t, 3), round(x, 4), round(y, 4), round(heading[r.id], 4)))
            del log[:-64]
            if r.carrying:
                box = sup.getFromDef(f"OBS_{r.carrying.id}")
                if box:
                    box.getField("translation").setSFVec3f([x, y, 0.13 + OBSTACLE_LOOK[r.carrying.kind][2] / 2])
    if SNAP_DIR and t >= next_snap:
        sup.exportImage(os.path.join(SNAP_DIR, f"console_{int(t):03d}s.png"), 90)
        next_snap += 20
    if QUIT_AT and t >= QUIT_AT:
        server.shutdown()
        if yolo:
            yolo.terminate()
        sup.simulationQuit(0)
if yolo:
    yolo.terminate()
