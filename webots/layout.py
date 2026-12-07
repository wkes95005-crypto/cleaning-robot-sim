"""Shared between the world generator and the Webots controllers: grid cell <-> Webots metres,
3D node builders for dirt, obstacles (with recognition colours for YOLO), and shoppers."""
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.world import CELL_M, H, W  # noqa: E402

FRAMES_DIR = os.path.join(ROOT, "webots", ".frames")  # robot camera images for the dashboard


def cell_to_xy(c):
    x, y = c
    return ((x + 0.5) * CELL_M - W * CELL_M / 2, H * CELL_M / 2 - (y + 0.5) * CELL_M)


def xy_to_cell(px, py):
    return (int((px + W * CELL_M / 2) // CELL_M), int((H * CELL_M / 2 - py) // CELL_M))


def dirt_def(c, kind):
    """DEF name of a dirt patch; the kind is part of the name so controllers can read it from the scene."""
    return f"DIRT_{c[0]}_{c[1]}_{kind}"


def parse_dirt_def(name):
    _, x, y, kind = name.split("_")
    return (int(x), int(y)), kind


DIRT_CLASSES = ["dry", "wet", "mixed"]  # legacy 3-class dirt ids 0, 1, 2
OBSTACLE_CLASSES = ["box", "cart", "pallet", "cable"]
YOLO_CLASSES = DIRT_CLASSES + OBSTACLE_CLASSES  # full 7-class visual perception

PAPER = ["0.95 0.95 0.92", "0.86 0.78 0.6", "0.62 0.45 0.25", "0.92 0.82 0.35", "0.75 0.8 0.85"]
WATER = ["0.62 0.74 0.86", "0.58 0.66 0.74", "0.5 0.65 0.82"]
JUICE = ["0.85 0.55 0.15", "0.55 0.32 0.18", "0.72 0.22 0.25", "0.9 0.75 0.3"]
GLASS = ["0.7 0.9 0.75", "0.85 0.92 0.95", "0.45 0.6 0.35"]
OBSTACLE_LOOK = {
    "box": (0.4, 0.4, 0.4, "0.72 0.52 0.3"),
    "cart": (0.45, 0.32, 0.9, "0.6 0.62 0.66"),
    "pallet": (0.45, 0.45, 0.14, "0.55 0.42 0.26"),
    "cable": (0.45, 0.05, 0.02, "0.1 0.1 0.1"),
}


def _scrap(dx, dy, sx, sy, yaw, color, h=0.004):
    return (f"Pose {{ translation {dx:.3f} {dy:.3f} {h / 2:.4f} rotation 0 0 1 {yaw:.2f} children [ Shape {{ "
            f"appearance PBRAppearance {{ baseColor {color} roughness 0.7 metalness 0 }} "
            f"geometry Box {{ size {sx:.3f} {sy:.3f} {h} }} }} ] }}")


def _puddle(dx, dy, r, color, transparency):
    return (f"Pose {{ translation {dx:.3f} {dy:.3f} 0.0015 children [ Shape {{ appearance PBRAppearance {{ "
            f"baseColor {color} transparency {transparency:.2f} roughness 0.05 metalness 0 }} "
            f"geometry Cylinder {{ height 0.003 radius {r:.3f} subdivision 20 }} }} ] }}")


def dirt_node(c, kind, seed=None, jitter=0.0, rec_color="1 0 0"):
    """Webots node text for a dirt patch (with recognitionColors for YOLO dataset generation)."""
    rng = random.Random(seed if seed is not None else c[0] * 1000 + c[1] * 7 + DIRT_CLASSES.index(kind))
    x, y = cell_to_xy(c)
    x, y = x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)
    parts = []
    if kind == "dry":
        for _ in range(rng.randint(3, 7)):
            parts.append(_scrap(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.03, 0.11),
                                rng.uniform(0.02, 0.08), rng.uniform(0, math.pi), rng.choice(PAPER)))
    elif kind == "wet":
        color = rng.choice(WATER)
        for _ in range(rng.randint(1, 3)):
            parts.append(_puddle(rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(0.08, 0.2),
                                 color, rng.uniform(0.25, 0.45)))
    else:
        color = rng.choice(JUICE)
        for _ in range(rng.randint(1, 2)):
            parts.append(_puddle(rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), rng.uniform(0.1, 0.19),
                                 color, rng.uniform(0.05, 0.25)))
        for _ in range(rng.randint(2, 5)):
            parts.append(_scrap(rng.uniform(-0.13, 0.13), rng.uniform(-0.13, 0.13), rng.uniform(0.02, 0.06),
                                rng.uniform(0.015, 0.04), rng.uniform(0, math.pi), rng.choice(GLASS), h=0.008))
    return (f"DEF {dirt_def(c, kind)} Solid {{ translation {x:.3f} {y:.3f} 0.001 "
            f"rotation 0 0 1 {rng.uniform(0, 2 * math.pi):.2f} children [ {' '.join(parts)} ] "
            f"name \"dirt {c[0]} {c[1]}\" model \"{kind}\" recognitionColors [ {rec_color} ] }}")


def obstacle_node(oid, kind, c, rec_color=None, yaw=0.0):
    """Webots Solid for an obstacle (box, cart, pallet, cable), optionally tagged for YOLO recognition."""
    x, y = cell_to_xy(c)
    sx, sy, sz, color = OBSTACLE_LOOK[kind]
    rec = f' model "{kind}" recognitionColors [ {rec_color} ]' if rec_color else ""
    if kind == "cable":
        # Distinct yellow-black floor extension cable segments so YOLO can spot it visually
        segs = (
            f"Pose {{ translation 0 0 0.01 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.95 0.78 0.12 roughness 0.5 metalness 0 }} "
            f"geometry Box {{ size {sx} {sy} {sz} }} }} ] }} "
            f"Pose {{ translation 0.08 0.02 0.012 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.08 0.08 0.08 roughness 0.6 metalness 0 }} "
            f"geometry Box {{ size 0.12 0.055 0.022 }} }} ] }}"
        )
        return (f"DEF OBS_{oid} Solid {{ translation {x:.3f} {y:.3f} 0.001 rotation 0 0 1 {yaw:.2f} "
                f"children [ {segs} ] name \"{kind} {oid}\"{rec} }}")
    return (f"DEF OBS_{oid} Solid {{ translation {x:.3f} {y:.3f} {sz / 2:.3f} rotation 0 0 1 {yaw:.2f} "
            f"children [ Shape {{ appearance PBRAppearance {{ baseColor {color} roughness 0.8 metalness 0 }} "
            f"geometry Box {{ size {sx} {sy} {sz} }} }} ] name \"{kind} {oid}\"{rec} "
            f"boundingObject Box {{ size {sx} {sy} {sz} }} }}")


def person_node(pid, kind, x, y, yaw=0.0):
    """Simple 3D shopper/staff silhouette mirrored from sim.people into Webots."""
    body_col = "0.22 0.72 0.95" if kind == "staff" else "0.92 0.45 0.68"
    return (
        f"DEF PERSON_{pid} Solid {{ translation {x:.3f} {y:.3f} 0.0 rotation 0 0 1 {yaw:.2f} children [ "
        f"Pose {{ translation 0 0 0.65 children [ Shape {{ appearance PBRAppearance {{ baseColor {body_col} roughness 0.7 metalness 0 }} "
        f"geometry Cylinder {{ height 1.1 radius 0.16 }} }} ] }} "
        f"Pose {{ translation 0 0 1.38 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.95 0.82 0.72 roughness 0.6 metalness 0 }} "
        f"geometry Sphere {{ radius 0.13 }} }} ] }} "
        f"] name \"person {pid}\" }}"
    )
