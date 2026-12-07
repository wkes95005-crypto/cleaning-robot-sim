"""Generate a labelled YOLO dataset of floor dirt AND obstacles (box, cart, pallet, cable)
inside the Webots supermarket (world: dirt_dataset.wbt).

The labels come from the camera's Recognition segmentation image: every scattered patch or obstacle
gets its own recognition colour, and the tight 2D bounding box is computed from those pixels,
respecting occlusion by shelves and counters.

Environment:
  CLEANSIM_DATASET_N     (default 1800)
  CLEANSIM_DATASET_DIR   (default webots/dataset)
  CLEANSIM_DATASET_SEED  (default 1)
  CLEANSIM_ALL_CLASSES   (default 1: 7 classes dirt+obstacles; set 0 for legacy 3-class dirt only)
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from controller import Supervisor  # noqa: E402
from layout import (  # noqa: E402
    DIRT_CLASSES, OBSTACLE_CLASSES, ROOT, YOLO_CLASSES,
    cell_to_xy, dirt_node, obstacle_node, xy_to_cell,
)
from sim.world import World  # noqa: E402

N = int(os.environ.get("CLEANSIM_DATASET_N", "1800"))
OUT = os.environ.get("CLEANSIM_DATASET_DIR", os.path.join(ROOT, "webots", "dataset"))
ALL_CLASSES = os.environ.get("CLEANSIM_ALL_CLASSES", "1") != "0"
CLASSES = YOLO_CLASSES if ALL_CLASSES else DIRT_CLASSES
VAL_EVERY = 6
NEGATIVE_KEEP = 0.25
MIN_BOX_PX = (5, 3)

sup = Supervisor()
dt = int(sup.getBasicTimeStep())
cam = sup.getDevice("camera")
cam.enable(dt)
cam.recognitionEnable(dt)
cam.enableRecognitionSegmentation()
iw, ih = cam.getWidth(), cam.getHeight()
SEG_G = 128  # each item gets unique red channel k*4 (supports up to 63 distinct objects per scene)
me = sup.getSelf()
pos_f, rot_f = me.getField("translation"), me.getField("rotation")
root = sup.getRoot().getField("children")
rng = random.Random(int(os.environ.get("CLEANSIM_DATASET_SEED", "1")))

world = World()
floor = [(x, y) for x in range(world.w) for y in range(world.h)
         if world.is_floor((x, y)) and (x, y) not in world.obstacle_cells]
for split in ("train", "val"):
    os.makedirs(os.path.join(OUT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", split), exist_ok=True)

objects = {}  # red byte -> class name


def scatter():
    for i in range(root.getCount() - 1, -1, -1):
        d = root.getMFNode(i).getDef()
        if d.startswith("DIRT_") or d.startswith("OBS_"):
            root.getMFNode(i).remove()
    objects.clear()
    n_dirt = rng.randint(24, 38)
    n_obs = rng.randint(10, 18) if ALL_CLASSES else 0
    cells = rng.sample(floor, min(len(floor), n_dirt + n_obs))
    idx = 1
    for c in cells[:n_dirt]:
        kind = rng.choice(DIRT_CLASSES)
        red = idx * 4
        idx += 1
        objects[red] = kind
        color = f"{red / 255:.6f} {SEG_G / 255:.6f} {64 / 255:.6f}"
        root.importMFNodeFromString(-1, dirt_node(c, kind, seed=rng.random(), jitter=0.15, rec_color=color))
    for k, c in enumerate(cells[n_dirt:], start=100):
        kind = rng.choice(OBSTACLE_CLASSES)
        red = idx * 4
        idx += 1
        objects[red] = kind
        color = f"{red / 255:.6f} {SEG_G / 255:.6f} {64 / 255:.6f}"
        root.importMFNodeFromString(-1, obstacle_node(k, kind, c, rec_color=color, yaw=rng.uniform(0, math.pi)))
    return cells


def place_rig(targets):
    for _ in range(50):
        if rng.random() < 0.8:
            tx, ty = cell_to_xy(rng.choice(targets))
            d, a = rng.uniform(0.5, 2.4), rng.uniform(0, 2 * math.pi)
            px, py = tx + d * math.cos(a), ty + d * math.sin(a)
            heading = math.atan2(ty - py, tx - px) + rng.uniform(-0.45, 0.45)
        else:
            px, py = cell_to_xy(rng.choice(floor))
            heading = rng.uniform(0, 2 * math.pi)
        cell = xy_to_cell(px, py)
        if world.is_floor(cell) and cell not in world.obstacle_cells and cell not in targets:
            pos_f.setSFVec3f([px, py, 0.0])
            rot_f.setSFRotation([0, 0, 1, heading])
            me.resetPhysics()
            return


def labels():
    seg = cam.getRecognitionSegmentationImage()
    boxes = {}
    for i in range(0, len(seg), 4):
        if seg[i + 1] != SEG_G or seg[i + 2] not in objects:
            continue
        p = i // 4
        x, y = p % iw, p // iw
        b = boxes.setdefault(seg[i + 2], [x, y, x, y])
        b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x), max(b[3], y)
    out = []
    for red, (x1, y1, x2, y2) in boxes.items():
        x2, y2 = x2 + 1, y2 + 1
        if x2 - x1 < MIN_BOX_PX[0] or y2 - y1 < MIN_BOX_PX[1]:
            continue
        cls_id = CLASSES.index(objects[red])
        out.append(f"{cls_id} {(x1 + x2) / 2 / iw:.6f} {(y1 + y2) / 2 / ih:.6f} "
                   f"{(x2 - x1) / iw:.6f} {(y2 - y1) / ih:.6f}")
    return out


saved, tries, targets = 0, 0, scatter()
while saved < N and sup.step(dt) != -1:
    tries += 1
    if tries % 60 == 0:
        targets = scatter()
    place_rig(targets)
    sup.step(dt)
    lines = labels()
    if not lines and rng.random() > NEGATIVE_KEEP:
        continue
    split = "val" if saved % VAL_EVERY == 0 else "train"
    name = f"{saved:05d}"
    cam.saveImage(os.path.join(OUT, "images", split, name + ".jpg"), 92)
    with open(os.path.join(OUT, "labels", split, name + ".txt"), "w") as f:
        f.write("\n".join(lines))
    saved += 1
    if saved % 200 == 0:
        print(f"[dataset] {saved}/{N} images ({len(CLASSES)} classes)")

with open(os.path.join(OUT, "data.yaml"), "w") as f:
    f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
print(f"[dataset] done: {saved} images ({len(CLASSES)} classes) in {OUT}")
sup.simulationQuit(0)
