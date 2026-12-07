"""Per-robot controller for the console world: camera, 3D lidar, optional differential-drive wheel
physics controller + wheel odometry / 2D scan-matching localization, and arm lift animation.

Modes (set via environment variable CLEANSIM_DRIVE_MODE):
- "kinematic" (default): FLEET supervisor glides the robot smoothly between cells; this controller
  handles sensors (lidar + camera) and arm lift animation.
- "physics": FLEET radios target waypoints over channel 8 ("cmd receiver"), and this controller
  drives the real differential wheel motors with PID control, estimates pose from noisy wheel
  odometry corrected by 2D scan matching (`sim/localization.py`), and avoids collisions via lidar.
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from controller import Robot  # noqa: E402
from layout import FRAMES_DIR  # noqa: E402
from sim.localization import scan_match_2d  # noqa: E402
from sim.mapping import OccupancyMap  # noqa: E402
from sim.world import World  # noqa: E402

LIDAR_MS = 128
FRAME_LAG_STEPS = 2
IDLE_AFTER_S = 3.0
CHECK_S = 0.5

WHEEL_R, AXLE = 0.035, 0.26
MAX_V, MAX_W = 0.55, 2.4
DRIVE_MODE = os.environ.get("CLEANSIM_DRIVE_MODE", "kinematic")
ODOM_NOISE = float(os.environ.get("CLEANSIM_ODOM_NOISE", "0.02"))

robot = Robot()
dt = int(robot.getBasicTimeStep())
rid = sys.argv[1] if len(sys.argv) > 1 else robot.getName()
frames = os.environ.get("CLEANSIM_FRAMES", FRAMES_DIR)
os.makedirs(frames, exist_ok=True)
camera = robot.getDevice("camera")
want_file = os.path.join(frames, f"{rid}.want")
out, tmp = os.path.join(frames, f"{rid}.jpg"), os.path.join(frames, f"{rid}.part.jpg")

lidar, gps, compass = robot.getDevice("lidar"), robot.getDevice("gps"), robot.getDevice("compass")
emitter = robot.getDevice("lidar emitter")
cmd_rx = robot.getDevice("cmd receiver")
left_m = robot.getDevice("left wheel motor")
right_m = robot.getDevice("right wheel motor")
left_s = robot.getDevice("left wheel sensor")
right_s = robot.getDevice("right wheel sensor")
arm_m = robot.getDevice("arm lift motor")

lidar.enable(LIDAR_MS)
gps.enable(dt)
compass.enable(dt)
if cmd_rx:
    cmd_rx.enable(dt)
if left_m and right_m:
    for m in (left_m, right_m):
        m.setPosition(float("inf"))
        m.setVelocity(0.0)
if left_s and right_s:
    left_s.enable(dt)
    right_s.enable(dt)

detect_file = os.path.join(frames, "_detect_fps")
pose_out, pose_tmp = os.path.join(frames, f"{rid}.pose.json"), os.path.join(frames, f"{rid}.pose.part")
next_scan = LIDAR_MS / 1000

# Localization state for physics mode (noisy wheel odometry + 2D scan matching)
static_map = OccupancyMap.from_world(World()) if DRIVE_MODE == "physics" else None
odom_pose = None  # [x, y, yaw]
prev_wheels = None
rng = random.Random(f"odom-{rid}")
drive_target = None  # (tx, ty) in Webots metres
carrying_arm = False


def true_pose():
    x, y, _ = gps.getValues()
    north = compass.getValues()
    return x, y, math.atan2(north[0], north[1])


def update_odometry():
    """Integrate wheel encoders with mild slip noise; refined periodically by 2D scan matching."""
    global odom_pose, prev_wheels
    if not (left_s and right_s):
        return true_pose()
    wl, wr = left_s.getValue(), right_s.getValue()
    if math.isnan(wl) or math.isnan(wr):
        return true_pose()
    if odom_pose is None or prev_wheels is None:
        odom_pose = list(true_pose())
        prev_wheels = (wl, wr)
        return tuple(odom_pose)
    dl = (wl - prev_wheels[0]) * WHEEL_R
    dr = (wr - prev_wheels[1]) * WHEEL_R
    prev_wheels = (wl, wr)
    ds = (dl + dr) * 0.5 + rng.gauss(0, ODOM_NOISE * abs(dl + dr) * 0.5)
    dth = (dr - dl) / AXLE + rng.gauss(0, ODOM_NOISE * abs(dr - dl))
    mid = odom_pose[2] + dth * 0.5
    odom_pose[0] += ds * math.cos(mid)
    odom_pose[1] += ds * math.sin(mid)
    odom_pose[2] = math.atan2(math.sin(odom_pose[2] + dth), math.cos(odom_pose[2] + dth))
    return tuple(odom_pose)


def pose():
    if DRIVE_MODE == "physics" and odom_pose is not None:
        return tuple(odom_pose)
    return true_pose()


def drive_wheels(v, w):
    if not (left_m and right_m):
        return
    left_m.setVelocity(max(-20.0, min(20.0, (v - w * AXLE / 2) / WHEEL_R)))
    right_m.setVelocity(max(-20.0, min(20.0, (v + w * AXLE / 2) / WHEEL_R)))


def poll_commands():
    global drive_target, carrying_arm
    if not cmd_rx:
        return
    while cmd_rx.getQueueLength() > 0:
        msg = json.loads(cmd_rx.getString())
        cmd_rx.nextPacket()
        if msg.get("id") != rid:
            continue
        if "target" in msg:
            drive_target = tuple(msg["target"]) if msg["target"] else None
        if "carrying" in msg:
            carrying_arm = bool(msg["carrying"])


def step_physics_drive():
    if arm_m:
        arm_m.setPosition(-0.65 if carrying_arm else 0.0)
    if DRIVE_MODE != "physics":
        return
    if not drive_target:
        drive_wheels(0.0, 0.0)
        return
    x, y, th = pose()
    tx, ty = drive_target
    dist = math.hypot(tx - x, ty - y)
    if dist < 0.08:
        drive_wheels(0.0, 0.0)
        return
    err = math.atan2(ty - y, tx - x) - th
    err = math.atan2(math.sin(err), math.cos(err))
    w = max(-MAX_W, min(MAX_W, 3.2 * err))
    v = 0.0 if abs(err) > 0.65 else MAX_V * min(1.0, dist / 0.25) * math.cos(err)
    # Local lidar emergency brake
    ranges = lidar.getRangeImage()
    if ranges:
        n = len(ranges)
        front = [r for r in ranges[n // 2 - 8:n // 2 + 8] if math.isfinite(r) and r > 0]
        if v > 0 and front and min(front) < 0.24:
            v = 0.0
    drive_wheels(v, w)


def send_scan():
    global odom_pose
    ranges = [round(r, 3) if math.isfinite(r) else -1 for r in lidar.getRangeImage()]
    if DRIVE_MODE == "physics" and odom_pose is not None and static_map is not None:
        refined, _ = scan_match_2d(static_map, tuple(odom_pose), ranges, lidar.getFov(), lidar.getMaxRange())
        odom_pose = list(refined)
    x, y, yaw = pose()
    emitter.send(json.dumps({"id": rid, "t": robot.getTime(), "x": round(x, 3), "y": round(y, 3),
                             "yaw": round(yaw, 4), "fov": lidar.getFov(), "max": lidar.getMaxRange(),
                             "ranges": ranges, "drive_mode": DRIVE_MODE}).encode())


recent = []
period = 0
next_check = next_shot = 0.0


def read_fps(path, max_age=None):
    try:
        if max_age is not None and time.time() - os.path.getmtime(path) > max_age:
            return 0
        with open(path) as f:
            return max(0.5, min(15.0, float(f.read().strip() or 2)))
    except (OSError, ValueError):
        return 0


def wanted_period():
    fps = max(read_fps(want_file, IDLE_AFTER_S), read_fps(detect_file))
    if not fps:
        return 0
    return max(dt, int(round(1000 / fps / dt)) * dt)


while robot.step(dt) != -1:
    t = robot.getTime()
    poll_commands()
    if not math.isnan(gps.getValues()[0]):
        if DRIVE_MODE == "physics":
            update_odometry()
        recent.append([round(t, 3), *[round(v, 4) for v in pose()]])
        del recent[:-8]
    step_physics_drive()
    if t >= next_scan and not math.isnan(gps.getValues()[0]):
        next_scan = t + LIDAR_MS / 1000
        send_scan()
    if t >= next_check:
        next_check = t + CHECK_S
        p = wanted_period()
        if p != period:
            camera.disable() if p == 0 else camera.enable(p)
            period, next_shot = p, t + p / 1000
    if period and t >= next_shot:
        next_shot = t + period / 1000
        _, x, y, yaw = recent[-1 - FRAME_LAG_STEPS] if len(recent) > FRAME_LAG_STEPS else (0, *pose())
        if camera.saveImage(tmp, 75) == 0:
            os.replace(tmp, out)
            with open(pose_tmp, "w") as f:
                json.dump({"frame": os.stat(out).st_mtime_ns, "t": robot.getTime(),
                           "x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 5)}, f)
            os.replace(pose_tmp, pose_out)
