"""Standalone Webots-accurate 3D PBR renderer and 7-class YOLO dataset generator.

Renders the exact supermarket geometry, PBR materials, directional lighting + shadows,
camera intrinsics/extrinsics, dirt patches (dry/wet/mixed), obstacles (box/cart/pallet/cable),
and optional background distractors (other robots and shoppers) using headless OpenGL (EGL),
matching `webots/make_world.py`, `webots/layout.py`, `webots/protos/CleaningRobot.proto`,
and `webots/controllers/dataset_maker/dataset_maker.py`.

Usage:
    python3 webots/generate_dataset.py --num 2400 --out webots/dataset
    python3 webots/generate_dataset.py --preview docs/sim_preview.jpg
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import random
import sys
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from OpenGL import EGL, GL
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
WEBOTS_DIR = os.path.dirname(os.path.abspath(__file__))
if WEBOTS_DIR not in sys.path:
    sys.path.insert(0, WEBOTS_DIR)

from layout import (  # noqa: E402
    DIRT_CLASSES, GLASS, JUICE, OBSTACLE_CLASSES, OBSTACLE_LOOK, PAPER, WATER, YOLO_CLASSES,
    cell_to_xy, xy_to_cell,
)
from make_world import FLEET, STYLE, ZONE_TINT, runs, wall_kind  # noqa: E402
from sim.perception import CAMERA  # noqa: E402
from sim.world import CELL_M, DOCKS, H, W, World, ZONES, load_default_scenario  # noqa: E402

CAM_W, CAM_H = 320, 240
SKY_COLOR = (0.78, 0.84, 0.90)
LIGHT1_DIR = (-0.4, 0.6, -1.0)   # castShadows TRUE, intensity 2.2
LIGHT1_INT = 2.2
LIGHT2_DIR = (0.5, -0.3, -1.0)   # intensity 0.8
LIGHT2_INT = 0.8
MAX_REC_RANGE = 6.0              # CleaningRobot.proto Recognition { maxRange 6 }
MIN_BOX_PX = (5, 3)              # dataset_maker.py MIN_BOX_PX


def _parse_rgb(s: str) -> tuple[float, float, float]:
    r, g, b = (float(v) for v in s.split())
    return (r, g, b)


# --------------------------------------------------------------------------- #
# Unit meshes (interleaved pos[3], normal[3], float32)
# --------------------------------------------------------------------------- #

def make_box_mesh() -> np.ndarray:
    """Unit cube [-0.5, 0.5]^3 with outward flat normals (36 vertices)."""
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 0, -1), [(-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, -0.5, -0.5)]),
        ((1, 0, 0), [(0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)]),
        ((-1, 0, 0), [(-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 1, 0), [(0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    verts = []
    for n, quad in faces:
        for i in (0, 1, 2, 0, 2, 3):
            verts.extend(quad[i])
            verts.extend(n)
    return np.asarray(verts, dtype=np.float32)


def make_cylinder_mesh(subdivision: int = 20) -> np.ndarray:
    """Z-aligned unit cylinder: radius=1.0, z in [-0.5, 0.5]."""
    verts = []
    for i in range(subdivision):
        a0 = 2.0 * math.pi * i / subdivision
        a1 = 2.0 * math.pi * (i + 1) / subdivision
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        # Side quad (2 tris)
        p00, p10 = (c0, s0, -0.5), (c1, s1, -0.5)
        p01, p11 = (c0, s0, 0.5), (c1, s1, 0.5)
        n0, n1 = (c0, s0, 0.0), (c1, s1, 0.0)
        for p, n in ((p00, n0), (p10, n1), (p11, n1), (p00, n0), (p11, n1), (p01, n0)):
            verts.extend(p)
            verts.extend(n)
        # Top cap
        for p in ((0.0, 0.0, 0.5), p01, p11):
            verts.extend(p)
            verts.extend((0.0, 0.0, 1.0))
        # Bottom cap
        for p in ((0.0, 0.0, -0.5), p10, p00):
            verts.extend(p)
            verts.extend((0.0, 0.0, -1.0))
    return np.asarray(verts, dtype=np.float32)


def make_sphere_mesh(stacks: int = 12, slices: int = 16) -> np.ndarray:
    """Unit sphere: radius=1.0."""
    verts = []
    for i in range(stacks):
        phi0 = math.pi * (-0.5 + i / stacks)
        phi1 = math.pi * (-0.5 + (i + 1) / stacks)
        z0, r0 = math.sin(phi0), math.cos(phi0)
        z1, r1 = math.sin(phi1), math.cos(phi1)
        for j in range(slices):
            t0 = 2.0 * math.pi * j / slices
            t1 = 2.0 * math.pi * (j + 1) / slices
            p00 = (r0 * math.cos(t0), r0 * math.sin(t0), z0)
            p10 = (r0 * math.cos(t1), r0 * math.sin(t1), z0)
            p01 = (r1 * math.cos(t0), r1 * math.sin(t0), z1)
            p11 = (r1 * math.cos(t1), r1 * math.sin(t1), z1)
            for p in (p00, p10, p11, p00, p11, p01):
                verts.extend(p)
                verts.extend(p)
    return np.asarray(verts, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Transform helpers (row-major 4x4 float32 matrices)
# --------------------------------------------------------------------------- #

def model_matrix(tx: float, ty: float, tz: float, sx: float, sy: float, sz: float, yaw: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c * sx, -s * sy, 0.0, tx],
        [s * sx,  c * sy, 0.0, ty],
        [0.0,     0.0,     sz, tz],
        [0.0,     0.0,    0.0, 1.0],
    ], dtype=np.float32)


def camera_view_matrix(rx: float, ry: float, yaw: float, cam: dict = CAMERA) -> tuple[np.ndarray, np.ndarray]:
    """View matrix (world -> OpenGL cam) and world camera eye matching CleaningRobot.proto."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(cam["pitch"]), math.sin(cam["pitch"])
    eye = np.array([rx + cam["x"] * cy, ry + cam["x"] * sy, cam["z"]], dtype=np.float32)
    fwd = np.array([cy * cp, sy * cp, -sp], dtype=np.float32)
    right = np.array([sy, -cy, 0.0], dtype=np.float32)
    up = np.array([cy * sp, sy * sp, cp], dtype=np.float32)
    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = -fwd
    V[:3, 3] = -V[:3, :3] @ eye
    return V, eye


def perspective_matrix(w: int, h: int, fov_h: float, near: float = 0.05, far: float = 35.0) -> np.ndarray:
    t = math.tan(fov_h / 2.0)
    sx = 1.0 / t
    sy = (w / h) / t
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = sx
    P[1, 1] = sy
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return P


def ortho_light_matrix(light_dir: tuple[float, float, float]) -> np.ndarray:
    L = np.asarray(light_dir, dtype=np.float64)
    L = L / np.linalg.norm(L)  # direction light travels
    eye = -16.0 * L
    fwd = L
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    V = np.eye(4, dtype=np.float64)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = -fwd
    V[:3, 3] = -V[:3, :3] @ eye
    # Orthographic covering full 24m x 16m supermarket
    l, r, b, t, n, f = -15.5, 15.5, -13.0, 13.0, 1.0, 34.0
    P = np.array([
        [2.0 / (r - l), 0.0, 0.0, -(r + l) / (r - l)],
        [0.0, 2.0 / (t - b), 0.0, -(t + b) / (t - b)],
        [0.0, 0.0, -2.0 / (f - n), -(f + n) / (f - n)],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return (P @ V).astype(np.float32)


# --------------------------------------------------------------------------- #
# GLSL Shaders (Webots Wren-like PBR + Directional Shadow Map + Segmentation)
# --------------------------------------------------------------------------- #

SHADOW_VS = """#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uLightVP;
uniform mat4 uModel;
void main() {
    gl_Position = uLightVP * uModel * vec4(aPos, 1.0);
}
"""

SHADOW_FS = """#version 330 core
void main() {}
"""

PBR_VS = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
uniform mat4 uVP;
uniform mat4 uModel;
uniform mat4 uLightVP;
out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vLightSpace;
void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vWorldNorm = normalize(mat3(transpose(inverse(uModel))) * aNorm);
    vLightSpace = uLightVP * vec4(wp.xyz + vWorldNorm * 0.025, 1.0);
    gl_Position = uVP * wp;
}
"""

PBR_FS = """#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec4 vLightSpace;

uniform vec3 uCamPos;
uniform vec3 uBaseColor;
uniform float uRoughness;
uniform float uMetalness;
uniform float uAlpha;
uniform vec3 uSkyColor;
uniform vec3 uLight1Dir;
uniform float uLight1Int;
uniform vec3 uLight2Dir;
uniform float uLight2Int;
uniform float uIblDiffuse;
uniform float uIblSpec;
uniform float uExposure;
uniform sampler2D uShadowMap;

out vec4 FragColor;

const float PI = 3.14159265359;

float calcShadow(vec4 lsPos, vec3 N, vec3 L) {
    if (dot(N, L) <= 0.0)
        return 1.0;
    vec3 proj = lsPos.xyz / lsPos.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0)
        return 0.0;
    float bias = 0.0006;
    vec2 texel = 1.0 / textureSize(uShadowMap, 0);
    float shadow = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float d = texture(uShadowMap, proj.xy + vec2(x, y) * texel).r;
            shadow += (proj.z - bias > d) ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}

float D_GGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-6);
}

float G_SchlickGGX(float NdotX, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return NdotX / (NdotX * (1.0 - k) + k + 1e-6);
}

vec3 F_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evalDirLight(vec3 N, vec3 V, vec3 L, float intensity, vec3 albedo, float rough, float metal, vec3 F0) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    vec3 H = normalize(V + L);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float D = D_GGX(NdotH, rough);
    float G = G_SchlickGGX(NdotV, rough) * G_SchlickGGX(NdotL, rough);
    vec3 F = F_Schlick(HdotV, F0);
    vec3 spec = (D * G * F) / (4.0 * NdotV * NdotL + 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
    return (kD * albedo / PI + spec) * intensity * NdotL;
}

void main() {
    vec3 N = normalize(vWorldNorm);
    vec3 V = normalize(uCamPos - vWorldPos);
    float NdotV = max(dot(N, V), 0.0);

    vec3 albedo = pow(clamp(uBaseColor, 0.0, 1.0), vec3(2.2));
    vec3 skyLin = pow(clamp(uSkyColor, 0.0, 1.0), vec3(2.2));
    float rough = clamp(uRoughness, 0.04, 1.0);
    vec3 F0 = mix(vec3(0.04), albedo, uMetalness);

    vec3 L1 = normalize(-uLight1Dir);
    vec3 L2 = normalize(-uLight2Dir);

    float shadow = calcShadow(vLightSpace, N, L1);
    vec3 Lo = (1.0 - shadow) * evalDirLight(N, V, L1, uLight1Int, albedo, rough, uMetalness, F0);
    Lo += evalDirLight(N, V, L2, uLight2Int, albedo, rough, uMetalness, F0);

    // Webots Wren PBR: uniform sky-dome IBL + exponential exposure tone mapping
    vec3 F_env = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
    vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - uMetalness);
    float hemi = 0.88 + 0.12 * clamp(N.z, -1.0, 1.0);
    vec3 diffuseIBL = kD_env * albedo * skyLin * uIblDiffuse * hemi;
    vec3 specIBL = F_env * skyLin * uIblSpec * (1.0 - 0.35 * rough);

    vec3 color = Lo + diffuseIBL + specIBL;
    color = vec3(1.0) - exp(-color * uExposure);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    FragColor = vec4(color, uAlpha);
}
"""

SEG_VS = """#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
uniform mat4 uModel;
void main() {
    gl_Position = uVP * uModel * vec4(aPos, 1.0);
}
"""

SEG_FS = """#version 330 core
uniform vec3 uSegColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(uSegColor, 1.0);
}
"""


def _compile_program(vs_src: str, fs_src: str) -> int:
    def _compile(src, kind):
        sh = GL.glCreateShader(kind)
        GL.glShaderSource(sh, src)
        GL.glCompileShader(sh)
        if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(sh).decode())
        return sh

    vs = _compile(vs_src, GL.GL_VERTEX_SHADER)
    fs = _compile(fs_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    return prog


class DrawItem:
    __slots__ = ("mesh", "model", "color", "roughness", "metalness", "alpha", "cast_shadow", "obj_id")

    def __init__(self, mesh: str, model: np.ndarray, color: tuple[float, float, float],
                 roughness: float = 0.8, metalness: float = 0.0, alpha: float = 1.0,
                 cast_shadow: bool = True, obj_id: int = 0):
        self.mesh = mesh
        self.model = model
        self.color = color
        self.roughness = roughness
        self.metalness = metalness
        self.alpha = alpha
        self.cast_shadow = cast_shadow
        self.obj_id = obj_id


# --------------------------------------------------------------------------- #
# Scene builders matching make_world.py and layout.py 1:1
# --------------------------------------------------------------------------- #

def build_static_world_items(world: World) -> list[DrawItem]:
    items: list[DrawItem] = []
    # Floor
    items.append(DrawItem(
        "box", model_matrix(0.0, 0.0, -0.05, W * CELL_M, H * CELL_M, 0.1),
        (0.74, 0.74, 0.72), roughness=0.8, cast_shadow=False,
    ))
    # Zone tints
    for name, (r, _) in ZONES.items():
        if name in ZONE_TINT:
            x0, y0, x1, y1 = r
            (ax, ay), (bx, by) = cell_to_xy((x0, y0)), cell_to_xy((x1, y1))
            items.append(DrawItem(
                "box",
                model_matrix((ax + bx) / 2, (ay + by) / 2, 0.001,
                             (x1 - x0 + 1) * CELL_M, (y1 - y0 + 1) * CELL_M, 0.002),
                _parse_rgb(ZONE_TINT[name]), roughness=0.8, cast_shadow=False,
            ))
    # Walls, shelves, displays (exact same wall_kind + runs logic as make_world.py)
    by_kind: dict[str, list[tuple[int, int]]] = {}
    for c in world.walls:
        by_kind.setdefault(wall_kind(c, world.zone_of), []).append(c)
    for kind, cells in by_kind.items():
        h, col_str = STYLE[kind]
        col = _parse_rgb(col_str)
        for x0, x1, y in runs(cells):
            (ax, ay), (bx, _) = cell_to_xy((x0, y)), cell_to_xy((x1, y))
            items.append(DrawItem(
                "box",
                model_matrix((ax + bx) / 2, ay, h / 2, (x1 - x0 + 1) * CELL_M, CELL_M, h),
                col, roughness=0.8, cast_shadow=True,
            ))
    # Charging docks
    for d in DOCKS:
        x, y = cell_to_xy(d)
        items.append(DrawItem(
            "box", model_matrix(x, y, 0.004, 0.45, 0.45, 0.006),
            (0.2, 0.75, 0.3), roughness=0.8, cast_shadow=False,
        ))
    return items


def build_dirt_items(cell: tuple[int, int], kind: str, obj_id: int,
                     rng: random.Random, jitter: float = 0.15) -> tuple[tuple[float, float], list[DrawItem]]:
    """Exact 3D geometry of `layout.dirt_node(cell, kind)`."""
    x, y = cell_to_xy(cell)
    x += rng.uniform(-jitter, jitter)
    y += rng.uniform(-jitter, jitter)
    root_yaw = rng.uniform(0.0, 2.0 * math.pi)
    cy, sy = math.cos(root_yaw), math.sin(root_yaw)

    def to_world(dx: float, dy: float, dz: float, lyaw: float = 0.0):
        wx = x + cy * dx - sy * dy
        wy = y + sy * dx + cy * dy
        wz = 0.001 + dz
        return wx, wy, wz, root_yaw + lyaw

    items: list[DrawItem] = []
    if kind == "dry":
        for _ in range(rng.randint(3, 7)):
            dx, dy = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
            sx, sy_s = rng.uniform(0.03, 0.11), rng.uniform(0.02, 0.08)
            h = 0.004
            wx, wy, wz, wyaw = to_world(dx, dy, h / 2.0, rng.uniform(0.0, math.pi))
            items.append(DrawItem(
                "box", model_matrix(wx, wy, wz, sx, sy_s, h, wyaw),
                _parse_rgb(rng.choice(PAPER)), roughness=0.7, cast_shadow=False, obj_id=obj_id,
            ))
    elif kind == "wet":
        col = _parse_rgb(rng.choice(WATER))
        for _ in range(rng.randint(1, 3)):
            dx, dy = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)
            r = rng.uniform(0.08, 0.20)
            transp = rng.uniform(0.25, 0.45)
            wx, wy, wz, _ = to_world(dx, dy, 0.0015)
            items.append(DrawItem(
                "cyl", model_matrix(wx, wy, wz, r, r, 0.003, 0.0),
                col, roughness=0.05, alpha=1.0 - transp, cast_shadow=False, obj_id=obj_id,
            ))
    else:  # mixed
        col = _parse_rgb(rng.choice(JUICE))
        for _ in range(rng.randint(1, 2)):
            dx, dy = rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)
            r = rng.uniform(0.10, 0.19)
            transp = rng.uniform(0.05, 0.25)
            wx, wy, wz, _ = to_world(dx, dy, 0.0015)
            items.append(DrawItem(
                "cyl", model_matrix(wx, wy, wz, r, r, 0.003, 0.0),
                col, roughness=0.05, alpha=1.0 - transp, cast_shadow=False, obj_id=obj_id,
            ))
        for _ in range(rng.randint(2, 5)):
            dx, dy = rng.uniform(-0.13, 0.13), rng.uniform(-0.13, 0.13)
            sx, sy_s = rng.uniform(0.02, 0.06), rng.uniform(0.015, 0.04)
            h = 0.008
            wx, wy, wz, wyaw = to_world(dx, dy, h / 2.0, rng.uniform(0.0, math.pi))
            items.append(DrawItem(
                "box", model_matrix(wx, wy, wz, sx, sy_s, h, wyaw),
                _parse_rgb(rng.choice(GLASS)), roughness=0.7, cast_shadow=False, obj_id=obj_id,
            ))
    return (x, y), items


def build_obstacle_items(cell: tuple[int, int], kind: str, obj_id: int,
                         yaw: float = 0.0, jitter: float = 0.0,
                         rng: random.Random | None = None) -> tuple[tuple[float, float], list[DrawItem]]:
    """Exact 3D geometry of `layout.obstacle_node(oid, kind, cell, yaw=yaw)`."""
    x, y = cell_to_xy(cell)
    if jitter > 0.0 and rng is not None:
        x += rng.uniform(-jitter, jitter)
        y += rng.uniform(-jitter, jitter)
    sx, sy, sz, col_str = OBSTACLE_LOOK[kind]
    if kind == "cable":
        cy, sy_r = math.cos(yaw), math.sin(yaw)
        # Segment 1: yellow cable body (0, 0, 0.01)
        m1 = model_matrix(x, y, 0.001 + 0.01, sx, sy, sz, yaw)
        # Segment 2: black plug/block (0.08, 0.02, 0.012)
        bx = x + cy * 0.08 - sy_r * 0.02
        by = y + sy_r * 0.08 + cy * 0.02
        m2 = model_matrix(bx, by, 0.001 + 0.012, 0.12, 0.055, 0.022, yaw)
        return (x, y), [
            DrawItem("box", m1, (0.95, 0.78, 0.12), roughness=0.5, cast_shadow=False, obj_id=obj_id),
            DrawItem("box", m2, (0.08, 0.08, 0.08), roughness=0.6, cast_shadow=False, obj_id=obj_id),
        ]
    return (x, y), [
        DrawItem(
            "box", model_matrix(x, y, sz / 2.0, sx, sy, sz, yaw),
            _parse_rgb(col_str), roughness=0.8, cast_shadow=True, obj_id=obj_id,
        )
    ]


def build_robot_distractor(x: float, y: float, yaw: float, color_str: str) -> list[DrawItem]:
    """Exact 3D geometry of CleaningRobot.proto (unlabeled background distractor)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    col = _parse_rgb(color_str)
    items = [
        # Main cylindrical chassis
        DrawItem("cyl", model_matrix(x, y, 0.065, 0.17, 0.17, 0.08, yaw), col, roughness=0.4, cast_shadow=True),
        # Top dark panel
        DrawItem("box", model_matrix(x + cy * 0.11, y + sy * 0.11, 0.107, 0.05, 0.16, 0.006, yaw),
                 (0.08, 0.08, 0.10), roughness=0.6, cast_shadow=False),
        # Front arm bar
        DrawItem("box", model_matrix(x + cy * 0.19, y + sy * 0.19, 0.09, 0.10, 0.02, 0.015, yaw),
                 (0.25, 0.28, 0.32), roughness=0.5, metalness=0.4, cast_shadow=False),
    ]
    return items


def build_person_distractor(x: float, y: float, yaw: float, kind: str) -> list[DrawItem]:
    """Exact 3D geometry of `layout.person_node` (unlabeled background distractor)."""
    body_col = (0.22, 0.72, 0.95) if kind == "staff" else (0.92, 0.45, 0.68)
    return [
        DrawItem("cyl", model_matrix(x, y, 0.65, 0.16, 0.16, 1.1, yaw), body_col, roughness=0.7, cast_shadow=True),
        DrawItem("sphere", model_matrix(x, y, 1.38, 0.13, 0.13, 0.13, 0.0), (0.95, 0.82, 0.72), roughness=0.6, cast_shadow=True),
    ]


# --------------------------------------------------------------------------- #
# Headless EGL OpenGL PBR + Segmentation Renderer
# --------------------------------------------------------------------------- #

class WebotsPBRRenderer:
    def __init__(self, width: int = CAM_W, height: int = CAM_H, shadow_size: int = 2048, samples: int = 4,
                 ibl_diffuse: float = 1.15, ibl_spec: float = 0.68, exposure: float = 1.14):
        self.w = width
        self.h = height
        self.shadow_size = shadow_size
        self.ibl_diffuse = ibl_diffuse
        self.ibl_spec = ibl_spec
        self.exposure = exposure

        # 1. EGL headless OpenGL 3.3 Core context
        self.dpy = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
        maj, minv = EGL.EGLint(), EGL.EGLint()
        if not EGL.eglInitialize(self.dpy, maj, minv):
            raise RuntimeError("EGL initialization failed")
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        cfg_attribs = (EGL.EGLint * 15)(
            EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT,
            EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
            EGL.EGL_RED_SIZE, 8, EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8, EGL.EGL_ALPHA_SIZE, 8,
            EGL.EGL_DEPTH_SIZE, 24,
            EGL.EGL_NONE,
        )
        cfg = EGL.EGLConfig()
        num = EGL.EGLint()
        if not EGL.eglChooseConfig(self.dpy, cfg_attribs, ctypes.byref(cfg), 1, ctypes.byref(num)) or num.value == 0:
            raise RuntimeError("No matching EGL config")
        pbuf_attribs = (EGL.EGLint * 5)(EGL.EGL_WIDTH, width, EGL.EGL_HEIGHT, height, EGL.EGL_NONE)
        self.surf = EGL.eglCreatePbufferSurface(self.dpy, cfg, pbuf_attribs)
        ctx_attribs = (EGL.EGLint * 7)(
            EGL.EGL_CONTEXT_MAJOR_VERSION, 3,
            EGL.EGL_CONTEXT_MINOR_VERSION, 3,
            EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL.EGL_NONE,
        )
        self.ctx = EGL.eglCreateContext(self.dpy, cfg, EGL.EGL_NO_CONTEXT, ctx_attribs)
        if self.ctx == EGL.EGL_NO_CONTEXT:
            raise RuntimeError("Failed to create OpenGL 3.3 Core EGL context")
        EGL.eglMakeCurrent(self.dpy, self.surf, self.surf, self.ctx)

        # 2. Shaders
        self.prog_shadow = _compile_program(SHADOW_VS, SHADOW_FS)
        self.prog_pbr = _compile_program(PBR_VS, PBR_FS)
        self.prog_seg = _compile_program(SEG_VS, SEG_FS)

        # Cache uniform locations
        self.u_sh = {k: GL.glGetUniformLocation(self.prog_shadow, k) for k in ("uLightVP", "uModel")}
        self.u_pbr = {
            k: GL.glGetUniformLocation(self.prog_pbr, k) for k in (
                "uVP", "uModel", "uLightVP", "uCamPos", "uBaseColor", "uRoughness",
                "uMetalness", "uAlpha", "uSkyColor", "uLight1Dir", "uLight1Int",
                "uLight2Dir", "uLight2Int", "uIblDiffuse", "uIblSpec", "uExposure", "uShadowMap",
            )
        }
        self.u_seg = {k: GL.glGetUniformLocation(self.prog_seg, k) for k in ("uVP", "uModel", "uSegColor")}

        # 3. Upload unit meshes
        self.meshes: dict[str, tuple[int, int]] = {}
        for name, data in (
            ("box", make_box_mesh()),
            ("cyl", make_cylinder_mesh(20)),
            ("sphere", make_sphere_mesh(12, 16)),
        ):
            vao = GL.glGenVertexArrays(1)
            vbo = GL.glGenBuffers(1)
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            stride = 6 * 4
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
            GL.glBindVertexArray(0)
            self.meshes[name] = (vao, len(data) // 6)

        # 4. Shadow map FBO
        self.shadow_fbo = GL.glGenFramebuffers(1)
        self.shadow_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, shadow_size, shadow_size,
                        0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, (ctypes.c_float * 4)(1.0, 1.0, 1.0, 1.0))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.shadow_tex, 0)
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        # 5. Multisampled RGB FBO + Resolve FBO
        self.msaa_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.msaa_fbo)
        self.msaa_color = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.msaa_color)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, GL.GL_RGBA8, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.msaa_color)
        self.msaa_depth = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.msaa_depth)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, GL.GL_DEPTH_COMPONENT24, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.msaa_depth)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        self.resolve_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.resolve_fbo)
        self.resolve_color = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.resolve_color)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.resolve_color)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        # 6. Non-MSAA Segmentation FBO (exact integer RGB per pixel)
        self.seg_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.seg_fbo)
        self.seg_color = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.seg_color)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.seg_color)
        self.seg_depth = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.seg_depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.seg_depth)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self.proj = perspective_matrix(width, height, CAMERA["fov"], near=0.05, far=35.0)
        self.light_vp = ortho_light_matrix(LIGHT1_DIR)

    def _draw_mesh(self, name: str):
        vao, count = self.meshes[name]
        GL.glBindVertexArray(vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, count)

    def render_shadow_map(self, items: list[DrawItem]):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        GL.glViewport(0, 0, self.shadow_size, self.shadow_size)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glUseProgram(self.prog_shadow)
        GL.glUniformMatrix4fv(self.u_sh["uLightVP"], 1, GL.GL_TRUE, self.light_vp)
        u_m = self.u_sh["uModel"]
        for it in items:
            if not it.cast_shadow:
                continue
            GL.glUniformMatrix4fv(u_m, 1, GL.GL_TRUE, it.model)
            self._draw_mesh(it.mesh)

    def render_frame(self, items: list[DrawItem], rx: float, ry: float, yaw: float,
                     obj_centers: dict[int, tuple[float, float]] | None = None,
                     need_seg: bool = True,
                     exposure_jitter: float = 1.0,
                     ibl_jitter: float = 1.0) -> tuple[np.ndarray, np.ndarray | None]:
        V, eye = camera_view_matrix(rx, ry, yaw)
        VP = (self.proj @ V).astype(np.float32)

        # --- Pass 1: MSAA PBR RGB ---
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.msaa_fbo)
        GL.glViewport(0, 0, self.w, self.h)
        GL.glEnable(GL.GL_MULTISAMPLE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glClearColor(SKY_COLOR[0], SKY_COLOR[1], SKY_COLOR[2], 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        GL.glUseProgram(self.prog_pbr)
        u = self.u_pbr
        GL.glUniformMatrix4fv(u["uVP"], 1, GL.GL_TRUE, VP)
        GL.glUniformMatrix4fv(u["uLightVP"], 1, GL.GL_TRUE, self.light_vp)
        GL.glUniform3f(u["uCamPos"], float(eye[0]), float(eye[1]), float(eye[2]))
        GL.glUniform3f(u["uSkyColor"], *SKY_COLOR)
        GL.glUniform3f(u["uLight1Dir"], *LIGHT1_DIR)
        GL.glUniform1f(u["uLight1Int"], LIGHT1_INT)
        GL.glUniform3f(u["uLight2Dir"], *LIGHT2_DIR)
        GL.glUniform1f(u["uLight2Int"], LIGHT2_INT)
        GL.glUniform1f(u["uIblDiffuse"], self.ibl_diffuse * ibl_jitter)
        GL.glUniform1f(u["uIblSpec"], self.ibl_spec * ibl_jitter)
        GL.glUniform1f(u["uExposure"], self.exposure * exposure_jitter)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow_tex)
        GL.glUniform1i(u["uShadowMap"], 0)

        # Opaque items first
        trans_items = []
        for it in items:
            if it.alpha < 0.999:
                trans_items.append(it)
                continue
            GL.glUniformMatrix4fv(u["uModel"], 1, GL.GL_TRUE, it.model)
            GL.glUniform3f(u["uBaseColor"], *it.color)
            GL.glUniform1f(u["uRoughness"], it.roughness)
            GL.glUniform1f(u["uMetalness"], it.metalness)
            GL.glUniform1f(u["uAlpha"], 1.0)
            self._draw_mesh(it.mesh)

        # Transparent items (puddles) blended over floor, depth-tested against opaque geometry
        if trans_items:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            for it in trans_items:
                GL.glUniformMatrix4fv(u["uModel"], 1, GL.GL_TRUE, it.model)
                GL.glUniform3f(u["uBaseColor"], *it.color)
                GL.glUniform1f(u["uRoughness"], it.roughness)
                GL.glUniform1f(u["uMetalness"], it.metalness)
                GL.glUniform1f(u["uAlpha"], it.alpha)
                self._draw_mesh(it.mesh)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        # Resolve MSAA -> resolve_fbo and read RGB
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.msaa_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.resolve_fbo)
        GL.glBlitFramebuffer(0, 0, self.w, self.h, 0, 0, self.w, self.h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.resolve_fbo)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        raw_rgb = GL.glReadPixels(0, 0, self.w, self.h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(self.h, self.w, 3)[::-1].copy()

        if not need_seg:
            return rgb, None

        # --- Pass 2: Non-MSAA Pixel-Accurate Recognition Segmentation ---
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.seg_fbo)
        GL.glViewport(0, 0, self.w, self.h)
        GL.glDisable(GL.GL_MULTISAMPLE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        GL.glUseProgram(self.prog_seg)
        GL.glUniformMatrix4fv(self.u_seg["uVP"], 1, GL.GL_TRUE, VP)
        u_sm = self.u_seg["uModel"]
        u_sc = self.u_seg["uSegColor"]
        ex, ey = float(eye[0]), float(eye[1])
        for it in items:
            oid = it.obj_id
            if oid > 0 and obj_centers is not None:
                ox, oy = obj_centers[oid]
                if math.hypot(ox - ex, oy - ey) > MAX_REC_RANGE:
                    oid = 0
            GL.glUniformMatrix4fv(u_sm, 1, GL.GL_TRUE, it.model)
            if oid > 0:
                GL.glUniform3f(u_sc, oid / 255.0, 128.0 / 255.0, 64.0 / 255.0)
            else:
                GL.glUniform3f(u_sc, 0.0, 0.0, 0.0)
            self._draw_mesh(it.mesh)

        raw_seg = GL.glReadPixels(0, 0, self.w, self.h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        seg = np.frombuffer(raw_seg, dtype=np.uint8).reshape(self.h, self.w, 3)[::-1].copy()
        return rgb, seg

    def close(self):
        EGL.eglMakeCurrent(self.dpy, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        EGL.eglDestroyContext(self.dpy, self.ctx)
        EGL.eglDestroySurface(self.dpy, self.surf)
        EGL.eglTerminate(self.dpy)


# --------------------------------------------------------------------------- #
# Label extraction from segmentation image
# --------------------------------------------------------------------------- #

def extract_labels(seg: np.ndarray, obj_classes: dict[int, str], classes: list[str],
                   min_pixels: int = 8) -> list[str]:
    ih, iw = seg.shape[:2]
    mask = (seg[:, :, 1] == 128) & (seg[:, :, 2] == 64) & (seg[:, :, 0] > 0)
    if not np.any(mask):
        return []
    ids = seg[:, :, 0][mask]
    ys, xs = np.nonzero(mask)
    out = []
    for oid in np.unique(ids):
        oid_int = int(oid)
        cls_name = obj_classes.get(oid_int)
        if cls_name is None:
            continue
        sel = ids == oid
        if int(np.count_nonzero(sel)) < min_pixels:
            continue
        ox, oy = xs[sel], ys[sel]
        x1, x2 = int(ox.min()), int(ox.max()) + 1
        y1, y2 = int(oy.min()), int(oy.max()) + 1
        if x2 - x1 < MIN_BOX_PX[0] or y2 - y1 < MIN_BOX_PX[1]:
            continue
        cls_id = classes.index(cls_name)
        out.append(
            f"{cls_id} {(x1 + x2) / 2 / iw:.6f} {(y1 + y2) / 2 / ih:.6f} "
            f"{(x2 - x1) / iw:.6f} {(y2 - y1) / ih:.6f}"
        )
    return out


# --------------------------------------------------------------------------- #
# Dataset generation pipeline
# --------------------------------------------------------------------------- #

def scatter_scene(world: World, floor: list[tuple[int, int]], rng: random.Random,
                  add_distractors: bool = True) -> tuple[list[DrawItem], dict[int, str], dict[int, tuple[float, float]], list[tuple[int, int, str]]]:
    """Scatter balanced 7-class dirt + obstacles (incl. multi-cell spills & pairs) + distractors."""
    floor_set = set(floor)
    n_dirt_seeds = rng.randint(24, 34)
    n_obs = rng.randint(15, 22)
    n_dist = rng.randint(2, 7) if add_distractors and rng.random() < 0.50 else 0
    picked = rng.sample(floor, min(len(floor), n_dirt_seeds + n_obs + n_dist))
    used: set[tuple[int, int]] = set(picked)

    items: list[DrawItem] = []
    obj_classes: dict[int, str] = {}
    obj_centers: dict[int, tuple[float, float]] = {}
    targets: list[tuple[int, int, str]] = []
    oid = 1

    # 1. Dirt (balanced across dry, wet, mixed; occasional 2-3 cell adjacent liquid/mixed spills as in sim/events.py)
    for i, c in enumerate(picked[:n_dirt_seeds]):
        kind = DIRT_CLASSES[i % len(DIRT_CLASSES)]
        cluster = [c]
        if kind in ("wet", "mixed") and rng.random() < 0.35:
            extra = rng.randint(1, 2)
            cur = c
            for _ in range(extra):
                nbrs = [(cur[0] + dx, cur[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                nbrs = [nc for nc in nbrs if nc in floor_set and nc not in used]
                if not nbrs:
                    break
                cur = rng.choice(nbrs)
                used.add(cur)
                cluster.append(cur)
        for cell in cluster:
            if oid >= 250:
                break
            center, d_items = build_dirt_items(cell, kind, oid, rng, jitter=0.14)
            items.extend(d_items)
            obj_classes[oid] = kind
            obj_centers[oid] = center
            targets.append((cell[0], cell[1], kind))
            oid += 1

    # 2. Obstacles (balanced across box, cart, pallet, cable; extra emphasis on thin cables; occasional box pairs)
    obs_pool = ["box", "cart", "pallet", "cable", "cable"]
    for i, c in enumerate(picked[n_dirt_seeds:n_dirt_seeds + n_obs]):
        if oid >= 250:
            break
        kind = OBSTACLE_CLASSES[i % len(OBSTACLE_CLASSES)] if i < 12 else rng.choice(obs_pool)
        r_yaw = rng.random()
        if r_yaw < 0.40:
            yaw = 0.0
        elif r_yaw < 0.60:
            yaw = math.pi / 2.0
        else:
            yaw = rng.uniform(0.0, math.pi)
        jitter = 0.0 if rng.random() < 0.72 else 0.06
        center, o_items = build_obstacle_items(c, kind, oid, yaw=yaw, jitter=jitter, rng=rng)
        items.extend(o_items)
        obj_classes[oid] = kind
        obj_centers[oid] = center
        targets.append((c[0], c[1], kind))
        oid += 1
        # Occasional side-by-side box pair (like load_default_scenario (21,16)+(22,16))
        if kind == "box" and rng.random() < 0.22 and oid < 250:
            nbrs = [(c[0] + dx, c[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            nbrs = [nc for nc in nbrs if nc in floor_set and nc not in used]
            if nbrs:
                nc = rng.choice(nbrs)
                used.add(nc)
                center2, o_items2 = build_obstacle_items(nc, "box", oid, yaw=yaw, jitter=0.0, rng=rng)
                items.extend(o_items2)
                obj_classes[oid] = "box"
                obj_centers[oid] = center2
                targets.append((nc[0], nc[1], "box"))
                oid += 1

    # 3. Optional unlabeled distractors: sibling robots + shoppers/staff
    robot_colors = [c for _, _, c, _ in FLEET]
    for c in picked[n_dirt_seeds + n_obs:]:
        dx, dy = cell_to_xy(c)
        dyaw = rng.uniform(0.0, 2.0 * math.pi)
        if rng.random() < 0.45:
            items.extend(build_robot_distractor(dx, dy, dyaw, rng.choice(robot_colors)))
        else:
            items.extend(build_person_distractor(dx, dy, dyaw, "staff" if rng.random() < 0.25 else "shopper"))

    return items, obj_classes, obj_centers, targets


def place_camera(world: World, floor: list[tuple[int, int]], occupied: set[tuple[int, int]],
                 targets: list[tuple[int, int, str]], rng: random.Random,
                 prefer_kind: str | None = None) -> tuple[float, float, float] | None:
    """Sample a valid robot pose looking toward a target (close/mid/far) or randomly down an aisle."""
    cand_targets = [t for t in targets if prefer_kind is None or t[2] == prefer_kind] or targets
    for _ in range(60):
        mode = rng.random()
        if mode < 0.84 and cand_targets:
            tcx, tcy, tkind = rng.choice(cand_targets)
            tx, ty = cell_to_xy((tcx, tcy))
            # Close-up + medium + far distance distribution matched to camera pitch (0.22 rad) & 4m YOLO range
            if tkind in ("cable", "dry", "wet", "mixed"):
                d = rng.uniform(0.42, 3.2) if rng.random() < 0.85 else rng.uniform(3.2, 4.6)
            else:
                d = rng.uniform(0.55, 3.6) if rng.random() < 0.85 else rng.uniform(3.6, 4.8)
            a = rng.uniform(0.0, 2.0 * math.pi)
            px, py = tx + d * math.cos(a), ty + d * math.sin(a)
            heading = math.atan2(ty - py, tx - px) + rng.uniform(-0.48, 0.48)
        else:
            # Random navigation pose (produces natural multi-object views & background negatives)
            px, py = cell_to_xy(rng.choice(floor))
            px += rng.uniform(-0.15, 0.15)
            py += rng.uniform(-0.15, 0.15)
            heading = rng.uniform(0.0, 2.0 * math.pi)

        cell = xy_to_cell(px, py)
        if not (world.is_floor(cell) and cell not in occupied):
            continue
        # Ensure camera lens (0.165m ahead of robot center) is also inside floor space
        cam_cell = xy_to_cell(px + 0.22 * math.cos(heading), py + 0.22 * math.sin(heading))
        if not world.is_floor(cam_cell) or cam_cell in occupied:
            continue
        return px, py, heading
    return None


def _generate_split(renderer: WebotsPBRRenderer, world: World, floor: list[tuple[int, int]],
                    static_items: list[DrawItem], out_dir: str, split: str, count: int,
                    seed: int, classes: list[str]) -> tuple[dict[str, int], int]:
    """Generate an independent train or val split with balanced class targeting and hard negatives."""
    t0 = time.time()
    rng = random.Random(seed)
    class_counts = {c: 0 for c in classes}
    neg_count = 0
    # Weight camera focus slightly higher on low-profile floor classes (dry/wet/mixed/cable)
    focus_cycle = ["dry", "wet", "mixed", "cable", "dry", "wet", "mixed", "cable", "box", "cart", "pallet"]
    # Tricky zones for hard negatives (blue freezer floor, entrance, checkouts, docks, shelves)
    hard_neg_cells = [c for c in floor if world.zone_of(c) in ("冷凍區", "入口", "收銀區", "充電站", "貨架A區", "貨架B區")]

    dyn_items, obj_classes, obj_centers, targets = scatter_scene(world, floor, rng)
    occupied = {(t[0], t[1]) for t in targets}
    all_items = static_items + dyn_items
    renderer.render_shadow_map(all_items)

    saved = 0
    tries = 0
    # Target ~10% negative frames (half from random views, half from clean distractor-only hard-negative scenes)
    hard_neg_target = int(count * 0.06)
    pos_target = count - hard_neg_target

    while saved < pos_target:
        tries += 1
        if tries % 40 == 0:
            dyn_items, obj_classes, obj_centers, targets = scatter_scene(world, floor, rng)
            occupied = {(t[0], t[1]) for t in targets}
            all_items = static_items + dyn_items
            renderer.render_shadow_map(all_items)

        prefer = focus_cycle[saved % len(focus_cycle)] if rng.random() < 0.78 else None
        pose = place_camera(world, floor, occupied, targets, rng, prefer_kind=prefer)
        if pose is None:
            continue
        px, py, heading = pose

        exp_jit = 1.0 if split == "val" else rng.uniform(0.90, 1.12)
        ibl_jit = 1.0 if split == "val" else rng.uniform(0.90, 1.10)

        rgb, seg = renderer.render_frame(all_items, px, py, heading, obj_centers=obj_centers,
                                         need_seg=True, exposure_jitter=exp_jit, ibl_jitter=ibl_jit)
        lines = extract_labels(seg, obj_classes, classes)

        if not lines:
            if rng.random() > 0.15 or neg_count >= int(count * 0.05):
                continue
            neg_count += 1
        else:
            for ln in lines:
                cls_id = int(ln.split()[0])
                class_counts[classes[cls_id]] += 1

        name = f"{saved:05d}"
        img_path = os.path.join(out_dir, "images", split, name + ".jpg")
        lbl_path = os.path.join(out_dir, "labels", split, name + ".txt")
        jpeg_q = 85 if split == "val" else rng.choice((75, 80, 85, 92))
        Image.fromarray(rgb).save(img_path, quality=jpeg_q)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        saved += 1
        if saved % 500 == 0:
            dt = time.time() - t0
            print(f"[gen:{split}] {saved}/{count} ({saved / dt:.1f} img/s) counts={class_counts} neg={neg_count}",
                  flush=True)

    # Hard-negative clean store frames (walls, shelves, displays, blue freezer floor, docks, shoppers, robots)
    robot_colors = [c for _, _, c, _ in FLEET]
    for k in range(hard_neg_target):
        if k % 15 == 0:
            dist_items: list[DrawItem] = []
            dist_cells = rng.sample(floor, min(len(floor), rng.randint(4, 10)))
            dist_occ = set(dist_cells)
            for c in dist_cells:
                dx, dy = cell_to_xy(c)
                dyaw = rng.uniform(0.0, 2.0 * math.pi)
                if rng.random() < 0.5:
                    dist_items.extend(build_robot_distractor(dx, dy, dyaw, rng.choice(robot_colors)))
                else:
                    dist_items.extend(build_person_distractor(dx, dy, dyaw, "staff" if rng.random() < 0.3 else "shopper"))
            neg_scene = static_items + dist_items
            renderer.render_shadow_map(neg_scene)
        c = rng.choice(hard_neg_cells if k % 2 == 0 else floor)
        if c in dist_occ:
            continue
        px, py = cell_to_xy(c)
        px += rng.uniform(-0.12, 0.12)
        py += rng.uniform(-0.12, 0.12)
        heading = rng.uniform(0.0, 2.0 * math.pi)
        exp_jit = 1.0 if split == "val" else rng.uniform(0.90, 1.12)
        ibl_jit = 1.0 if split == "val" else rng.uniform(0.90, 1.10)
        rgb, _ = renderer.render_frame(neg_scene, px, py, heading, need_seg=False,
                                       exposure_jitter=exp_jit, ibl_jitter=ibl_jit)
        name = f"{saved:05d}"
        img_path = os.path.join(out_dir, "images", split, name + ".jpg")
        lbl_path = os.path.join(out_dir, "labels", split, name + ".txt")
        jpeg_q = 85 if split == "val" else rng.choice((75, 80, 85, 92))
        Image.fromarray(rgb).save(img_path, quality=jpeg_q)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("")
        saved += 1
        neg_count += 1

    dt = time.time() - t0
    print(f"[gen:{split}] done: {saved} images ({saved / max(dt, 1e-3):.1f} img/s) counts={class_counts} neg={neg_count}",
          flush=True)
    return class_counts, neg_count


def generate_dataset(out_dir: str, num_images: int = 4200, seed: int = 42, val_every: int = 6):
    t0 = time.time()
    classes = list(YOLO_CLASSES)
    world = World("supermarket")
    floor = [(x, y) for x in range(world.w) for y in range(world.h) if world.is_floor((x, y))]

    # Clear existing split directories so stale images/labels from prior runs never mix in
    import shutil
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = os.path.join(out_dir, sub, split)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)

    static_items = build_static_world_items(world)
    n_val = max(1, num_images // val_every)
    n_train = num_images - n_val
    renderer = WebotsPBRRenderer()
    try:
        train_counts, train_neg = _generate_split(
            renderer, world, floor, static_items, out_dir, "train", n_train, seed=seed, classes=classes
        )
        val_counts, val_neg = _generate_split(
            renderer, world, floor, static_items, out_dir, "val", n_val, seed=seed + 10000, classes=classes
        )
    finally:
        renderer.close()

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
            f"path: {os.path.abspath(out_dir)}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(classes))
        )
    print(f"[gen] total {n_train} train + {n_val} val ({len(classes)} classes) in {out_dir} ({time.time() - t0:.1f}s)")
    print(f"[gen] train instances: {train_counts} (neg={train_neg})")
    print(f"[gen] val   instances: {val_counts} (neg={val_neg})")


def render_preview(out_path: str):
    """Render a 2x4 visual inspection grid showing all 7 classes + default supermarket scene."""
    world = World("supermarket")
    load_default_scenario(world)
    static_items = build_static_world_items(world)
    rng = random.Random(123)
    renderer = WebotsPBRRenderer()

    try:
        # Build a demo scene with all 7 classes cleanly visible
        demo_specs = [
            ((12, 9), "dry"),
            ((13, 9), "wet"),
            ((14, 9), "mixed"),
            ((16, 9), "box"),
            ((18, 9), "cart"),
            ((20, 9), "pallet"),
            ((22, 9), "cable"),
            ((24, 9), "cable"),
        ]
        dyn: list[DrawItem] = []
        obj_classes: dict[int, str] = {}
        obj_centers: dict[int, tuple[float, float]] = {}
        oid = 1
        for cell, kind in demo_specs:
            if kind in DIRT_CLASSES:
                c_xy, its = build_dirt_items(cell, kind, oid, rng, jitter=0.04)
            else:
                c_xy, its = build_obstacle_items(cell, kind, oid, yaw=0.0 if oid % 2 else 0.6)
            dyn.extend(its)
            obj_classes[oid] = kind
            obj_centers[oid] = c_xy
            oid += 1
        # Add a shopper and a robot nearby as distractors
        sx, sy = cell_to_xy((26, 9))
        dyn.extend(build_person_distractor(sx, sy, 3.14, "shopper"))
        rx, ry = cell_to_xy((10, 9))
        dyn.extend(build_robot_distractor(rx, ry, 0.0, "0.24 0.81 0.56"))

        all_items = static_items + dyn
        renderer.render_shadow_map(all_items)

        # Views: looking at each class + main aisle overview + checkout aisle matching yolo_live.jpg
        views = [
            (*cell_to_xy((11, 10)), math.atan2(0.5, 0.8), "dry / wet / mixed"),
            (*cell_to_xy((14, 10)), math.atan2(0.5, 1.0), "box / cart"),
            (*cell_to_xy((19, 10)), math.atan2(0.5, 0.9), "pallet / cable"),
            (*cell_to_xy((21, 9)), 0.0, "cable + shopper"),
            (*cell_to_xy((10, 29)), math.pi / 2.0, "dock view (like A1/M1)"),
            (*cell_to_xy((17, 17)), math.pi / 2.0, "shelf aisle (like S1/S2)"),
            (*cell_to_xy((23, 9)), math.pi, "looking west"),
            (*cell_to_xy((15, 8)), -0.35, "aisle overview"),
        ]
        from PIL import ImageDraw
        grid = Image.new("RGB", (CAM_W * 4, CAM_H * 2))
        colors = {
            "dry": (255, 165, 0), "wet": (50, 170, 255), "mixed": (190, 80, 255),
            "box": (220, 120, 50), "cart": (220, 220, 70), "pallet": (160, 110, 60), "cable": (255, 230, 0),
        }
        for idx, (vx, vy, vyaw, title) in enumerate(views):
            rgb, seg = renderer.render_frame(all_items, vx, vy, vyaw, obj_centers=obj_centers, need_seg=True)
            lines = extract_labels(seg, obj_classes, list(YOLO_CLASSES))
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            for ln in lines:
                cid, cx, cy, bw, bh = ln.split()
                cname = YOLO_CLASSES[int(cid)]
                x1 = (float(cx) - float(bw) / 2) * CAM_W
                y1 = (float(cy) - float(bh) / 2) * CAM_H
                x2 = (float(cx) + float(bw) / 2) * CAM_W
                y2 = (float(cy) + float(bh) / 2) * CAM_H
                col = colors[cname]
                draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
                draw.text((x1 + 2, max(0, y1 - 11)), cname, fill=col)
            draw.text((4, 4), f"{title} ({len(lines)} boxes)", fill=(255, 255, 255))
            grid.paste(im, ((idx % 4) * CAM_W, (idx // 4) * CAM_H))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        grid.save(out_path, quality=92)
        print(f"[preview] wrote {out_path}")
    finally:
        renderer.close()


def main():
    ap = argparse.ArgumentParser(description="Generate Webots-accurate 7-class YOLO dataset via headless OpenGL PBR.")
    ap.add_argument("--num", type=int, default=4200, help="Total number of images to generate")
    ap.add_argument("--out", default=os.path.join(ROOT, "webots", "dataset"), help="Output dataset directory")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--val-every", type=int, default=6, help="1 in N images goes to val split")
    ap.add_argument("--preview", default=None, help="If set, render a visual verification grid to this path and exit")
    args = ap.parse_args()

    if args.preview:
        render_preview(args.preview)
    else:
        generate_dataset(args.out, num_images=args.num, seed=args.seed, val_every=args.val_every)


if __name__ == "__main__":
    main()
