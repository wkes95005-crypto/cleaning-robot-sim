"""Run the YOLO detector (dirt + optional obstacles/cables) on the robots' camera frames.

Auto-selects CUDA, MPS, or CPU. Supports both legacy 3-class weights (dry/wet/mixed) and full
7-class weights (dry/wet/mixed/box/cart/pallet/cable); exports `classes` in each .det.json so
fleet_bridge knows whether visual obstacle detection is available.
"""
import json
import os
import sys
import time

import torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.environ.get("CLEANSIM_FRAMES", os.path.join(ROOT, "webots", ".frames"))
WEIGHTS = os.environ.get("CLEANSIM_WEIGHTS", os.path.join(ROOT, "weights", "dirt_yolov8n.pt"))
CONF = float(os.environ.get("CLEANSIM_YOLO_CONF", "0.35"))

model = YOLO(WEIGHTS)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
names = model.names
class_list = [names[i] for i in sorted(names)]
seen = {}  # robot id -> mtime of the last frame processed


def frame_pose(rid, mtime):
    """The robot pose camera_feed saved with this frame (written right after the image), or None."""
    path = os.path.join(FRAMES, f"{rid}.pose.json")
    for _ in range(10):
        try:
            with open(path) as f:
                p = json.load(f)
            if p.get("frame") == mtime:
                return p
        except (OSError, ValueError):
            pass
        time.sleep(0.005)
    return None


print(f"[yolo] {WEIGHTS} ({len(class_list)} classes: {class_list}) on {device}, watching {FRAMES}", flush=True)

while True:
    busy = False
    for f in os.listdir(FRAMES) if os.path.isdir(FRAMES) else []:
        if not f.endswith(".jpg") or ".part" in f or f.startswith("_"):
            continue
        rid, path = f[:-4], os.path.join(FRAMES, f)
        try:
            mtime = os.stat(path).st_mtime_ns
        except FileNotFoundError:
            continue
        if seen.get(rid) == mtime:
            continue
        seen[rid] = mtime
        busy = True
        t0 = time.perf_counter()
        try:
            r = model.predict(path, imgsz=320, conf=CONF, device=device, verbose=False)[0]
        except Exception as e:
            print(f"[yolo] {rid}: {e}", file=sys.stderr)
            continue
        boxes = [{"cls": names[int(c)], "conf": round(float(p), 2), "xyxy": [round(float(v), 1) for v in b]}
                 for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        det = {
            "frame": mtime,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "size": list(r.orig_shape[::-1]),
            "classes": class_list,
            "boxes": boxes,
            "pose": frame_pose(rid, mtime),
        }
        tmp = os.path.join(FRAMES, f"{rid}.det.part")
        with open(tmp, "w") as out:
            json.dump(det, out)
        os.replace(tmp, os.path.join(FRAMES, f"{rid}.det.json"))
    if not busy:
        time.sleep(0.03)
