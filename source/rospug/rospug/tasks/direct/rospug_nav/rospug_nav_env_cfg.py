# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for ROSpug Stage 2B Hierarchical Navigation & Obstacle Avoidance Environment."""

from __future__ import annotations

import os

# Prevent OpenBLAS / SciPy multi-threaded atfork race with Omniverse Kit startup
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    import trimesh

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import (
    MeshPlaneTerrainCfg,
    MeshRepeatedBoxesTerrainCfg,
    MeshRepeatedCylindersTerrainCfg,
    SubTerrainBaseCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from rospug.robots.rospug import ROSPUG_CONFIG

ROSPUG_ROOT = "/home/chaitanya/rospug"
MANIFEST_PATH = os.path.join(
    ROSPUG_ROOT, "assets", "industrial_pack", "industrial_manifest.json"
)
DEFAULT_LOW_LEVEL_CKPT = os.path.join(
    ROSPUG_ROOT,
    "logs/rsl_rl/rospug_phase2/2026-11-05_15-34-30_arm1_omni_kinematic_scratch_seed_2026/model_1200.pt",
)

# Global cache of loaded Industrial Pack trimeshes so each USD file is parsed only once
_INDUSTRIAL_TRIMESH_CACHE: dict[str, "trimesh.Trimesh"] = {}


def _load_usd_as_centered_trimesh(usd_path: str) -> "trimesh.Trimesh":
    """Loads an OpenUSD obstacle from the Industrial Assets Pack into a meter-scaled Trimesh."""
    if usd_path in _INDUSTRIAL_TRIMESH_CACHE:
        return _INDUSTRIAL_TRIMESH_CACHE[usd_path].copy()

    # Lazy-import trimesh & pxr inside function so they are never imported before SimulationApp starts
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    sub_meshes = []

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            if len(pts) == 0 or len(counts) == 0:
                continue
            tf_mat = np.array(
                xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64
            ).T
            pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
            pts_w = (pts_h @ tf_mat.T)[:, :3] * mpu

            tris = []
            idx = 0
            for c in counts:
                for k in range(1, c - 1):
                    tris.append([indices[idx], indices[idx + k], indices[idx + k + 1]])
                idx += c
            if tris:
                sub_meshes.append(
                    trimesh.Trimesh(
                        vertices=pts_w,
                        faces=np.array(tris, dtype=np.int32),
                        process=False,
                    )
                )

    if not sub_meshes:
        box = trimesh.creation.box(extents=(0.50, 0.50, 0.50))
        box.vertices[:, 2] += 0.25
        _INDUSTRIAL_TRIMESH_CACHE[usd_path] = box
        return box.copy()

    combined = trimesh.util.concatenate(sub_meshes)
    bmin, bmax = combined.bounds
    center_xy = 0.5 * (bmin[:2] + bmax[:2])
    combined.vertices[:, 0] -= center_xy[0]
    combined.vertices[:, 1] -= center_xy[1]
    combined.vertices[:, 2] -= bmin[2]

    # MetalFencing is a tubular guardrail with a low bottom crossbar (z ~ 0.05m) and an
    # open window in the middle. Fuse a solid kickplate panel (z in [0, 0.55m]) across
    # its span so the 2D LiDAR at z = 0.191m detects the full barrier instead of rays
    # passing between the two vertical posts.
    if "MetalFencing" in os.path.basename(usd_path):
        ext_x = float(bmax[0] - bmin[0])
        ext_y = min(float(bmax[1] - bmin[1]), 0.10)
        panel_h = 0.55
        panel = trimesh.creation.box(
            extents=(max(ext_x - 0.04, 0.20), max(ext_y, 0.06), panel_h),
            transform=trimesh.transformations.translation_matrix([0.0, 0.0, 0.5 * panel_h]),
        )
        combined = trimesh.util.concatenate([combined, panel])

    _INDUSTRIAL_TRIMESH_CACHE[usd_path] = combined
    return combined.copy()


def _get_industrial_obstacle_paths() -> list[str]:
    """Returns curated lightweight OpenUSD obstacle paths from the Industrial Assets Pack."""
    if not os.path.isfile(MANIFEST_PATH):
        return []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    cats = manifest.get("categories", {})
    # Use Cardboard boxes (A/B/C/D: 0.26m-0.68m tall), WoodenCrate_A, and solid-paneled MetalFencing
    cardboard = [
        p
        for p in cats.get("cardboard_boxes", [])
        if any(
            tag in os.path.basename(p)
            for tag in ("Cardbox_A", "Cardbox_B", "Cardbox_C", "Cardbox_D")
        )
    ]
    crates = [
        p
        for p in cats.get("wooden_crates", [])
        if "WoodenCrate_A" in os.path.basename(p)
    ]
    fencing = [
        p
        for p in cats.get("safety_fencing", [])
        if "MetalFencing" in os.path.basename(p)
    ]
    return cardboard + crates + fencing


def _create_three_sided_u_trap(
    width: float = 1.30,
    depth: float = 1.25,
    wall_h: float = 0.55,
    wall_t: float = 0.14,
) -> "trimesh.Trimesh":
    """Creates a 3-sided U-shaped dead-end block (front wall + left wall + right wall, open at -X)."""
    import trimesh

    # Front blocking wall at +depth/2 along X, spanning width along Y
    front_w = trimesh.creation.box(
        extents=(wall_t, width, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.5 * depth, 0.0, 0.5 * wall_h]
        ),
    )
    # Left wing wall at +width/2 along Y, spanning depth along X
    left_w = trimesh.creation.box(
        extents=(depth, wall_t, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.0, 0.5 * width - 0.5 * wall_t, 0.5 * wall_h]
        ),
    )
    # Right wing wall at -width/2 along Y, spanning depth along X
    right_w = trimesh.creation.box(
        extents=(depth, wall_t, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.0, -0.5 * width + 0.5 * wall_t, 0.5 * wall_h]
        ),
    )
    return trimesh.util.concatenate([front_w, left_w, right_w])


def industrial_warehouse_terrain(
    difficulty: float, cfg: "IndustrialWarehouseTerrainCfg"
) -> tuple[list["trimesh.Trimesh"], np.ndarray]:
    """Generates a warehouse obstacle sub-terrain populated with NVIDIA Industrial Pack OpenUSD meshes,
    3-sided U-shaped dead-end blocks, perimeter corridor walls, and a central robot spawn platform."""
    import trimesh
    from isaaclab.terrains.trimesh.utils import make_plane

    meshes_list: list[trimesh.Trimesh] = []
    sx, sy = cfg.size
    origin = np.array([0.5 * sx, 0.5 * sy, 0.0], dtype=np.float64)

    # 1. Ground plane
    ground_plane = make_plane(cfg.size, height=0.0, center_zero=False)
    meshes_list.append(ground_plane)

    # 2. Perimeter containment walls (0.60m tall, 0.12m thick) so LiDAR sees arena boundaries
    wall_h = 0.60
    wall_t = 0.12
    north_wall = trimesh.creation.box(
        extents=(sx, wall_t, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.5 * sx, sy - 0.5 * wall_t, 0.5 * wall_h]
        ),
    )
    south_wall = trimesh.creation.box(
        extents=(sx, wall_t, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.5 * sx, 0.5 * wall_t, 0.5 * wall_h]
        ),
    )
    east_wall = trimesh.creation.box(
        extents=(wall_t, sy, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [sx - 0.5 * wall_t, 0.5 * sy, 0.5 * wall_h]
        ),
    )
    west_wall = trimesh.creation.box(
        extents=(wall_t, sy, wall_h),
        transform=trimesh.transformations.translation_matrix(
            [0.5 * wall_t, 0.5 * sy, 0.5 * wall_h]
        ),
    )
    meshes_list.extend([north_wall, south_wall, east_wall, west_wall])

    # 3. Embed 1-2 three-sided U-shaped dead-end blocks in the warehouse
    placed_xy = []
    num_utraps = 1 if difficulty < 0.5 else 2
    for ut_idx in range(num_utraps):
        ut_angle = np.random.uniform(-np.pi, np.pi)
        ut_dist = np.random.uniform(1.6, 2.5)
        ux = float(np.clip(origin[0] + ut_dist * np.cos(ut_angle), 1.3, sx - 1.3))
        uy = float(np.clip(origin[1] + ut_dist * np.sin(ut_angle), 1.3, sy - 1.3))
        # Orient the U-trap opening towards the spawn origin so walking robots enter the 3-sided block
        trap_yaw = math.atan2(uy - origin[1], ux - origin[0]) + np.random.uniform(-0.35, 0.35)
        u_mesh = _create_three_sided_u_trap(
            width=float(np.random.uniform(1.15, 1.45)),
            depth=float(np.random.uniform(1.10, 1.40)),
        )
        rot_mat = trimesh.transformations.rotation_matrix(trap_yaw, [0.0, 0.0, 1.0])
        trans_mat = trimesh.transformations.translation_matrix([ux, uy, 0.0])
        u_mesh.apply_transform(trans_mat @ rot_mat)
        meshes_list.append(u_mesh)
        placed_xy.append((ux, uy))

    # 4. Sample Industrial Pack OpenUSD obstacles (Cardbox A/B/C + MetalFencing)
    usd_paths = _get_industrial_obstacle_paths()
    num_obs = int(
        cfg.num_obstacles_start
        + difficulty * (cfg.num_obstacles_end - cfg.num_obstacles_start)
    )
    clear_r = cfg.platform_width * 0.5 + 0.35

    for _ in range(num_obs):
        # Sample valid (x, y) outside the central spawn platform and away from walls/U-traps
        for _attempt in range(30):
            ox = np.random.uniform(0.8, sx - 0.8)
            oy = np.random.uniform(0.8, sy - 0.8)
            if np.hypot(ox - origin[0], oy - origin[1]) < clear_r:
                continue
            if any(np.hypot(ox - px, oy - py) < 0.95 for px, py in placed_xy):
                continue
            placed_xy.append((ox, oy))
            break
        else:
            continue

        yaw = np.random.uniform(-np.pi, np.pi)
        if usd_paths:
            chosen_usd = usd_paths[np.random.randint(0, len(usd_paths))]
            obs_mesh = _load_usd_as_centered_trimesh(chosen_usd)
        else:
            obs_mesh = trimesh.creation.box(extents=(0.55, 0.55, 0.50))
            obs_mesh.vertices[:, 2] += 0.25

        rot_mat = trimesh.transformations.rotation_matrix(yaw, [0.0, 0.0, 1.0])
        trans_mat = trimesh.transformations.translation_matrix([ox, oy, 0.0])
        obs_mesh.apply_transform(trans_mat @ rot_mat)
        meshes_list.append(obs_mesh)

    return meshes_list, origin


def three_sided_trap_terrain(
    difficulty: float, cfg: "ThreeSidedTrapTerrainCfg"
) -> tuple[list["trimesh.Trimesh"], np.ndarray]:
    """Dedicated sub-terrain section with a 3-sided U-shaped block directly around/in front of spawn
    plus surrounding cul-de-sac pockets to train reliable 3-side blocked escape maneuvers."""
    import trimesh
    from isaaclab.terrains.trimesh.utils import make_plane

    meshes_list: list[trimesh.Trimesh] = []
    sx, sy = cfg.size
    origin = np.array([0.5 * sx, 0.5 * sy, 0.0], dtype=np.float64)

    ground_plane = make_plane(cfg.size, height=0.0, center_zero=False)
    meshes_list.append(ground_plane)

    # Perimeter walls
    wall_h = 0.60
    wall_t = 0.12
    for ex, ey, tx, ty in [
        (sx, wall_t, 0.5 * sx, sy - 0.5 * wall_t),
        (sx, wall_t, 0.5 * sx, 0.5 * wall_t),
        (wall_t, sy, sx - 0.5 * wall_t, 0.5 * sy),
        (wall_t, sy, 0.5 * wall_t, 0.5 * sy),
    ]:
        meshes_list.append(
            trimesh.creation.box(
                extents=(ex, ey, wall_h),
                transform=trimesh.transformations.translation_matrix([tx, ty, 0.5 * wall_h]),
            )
        )

    # Primary 3-sided U-trap placed right at/ahead of the robot spawn so it immediately experiences
    # 3-side blockage (Front + Left + Right blocked, Rear open) at random heading angles
    trap_w = float(1.45 - 0.30 * difficulty)  # narrows from 1.45m down to 1.15m with curriculum
    trap_d = float(1.40 - 0.25 * difficulty)
    primary_yaw = float(np.random.uniform(-np.pi, np.pi))
    primary_trap = _create_three_sided_u_trap(width=trap_w, depth=trap_d, wall_h=0.58, wall_t=0.14)
    # Offset center slightly forward along primary_yaw so robot spawns inside the U-pocket
    cx = origin[0] + 0.25 * math.cos(primary_yaw)
    cy = origin[1] + 0.25 * math.sin(primary_yaw)
    rot_m = trimesh.transformations.rotation_matrix(primary_yaw, [0.0, 0.0, 1.0])
    trans_m = trimesh.transformations.translation_matrix([cx, cy, 0.0])
    primary_trap.apply_transform(trans_m @ rot_m)
    meshes_list.append(primary_trap)

    # Additional 3-sided U-traps in the outer ring of the arena
    for k in range(3):
        ang = primary_yaw + (k + 1) * (2.0 * math.pi / 4.0) + float(np.random.uniform(-0.25, 0.25))
        dist = float(np.random.uniform(2.1, 2.7))
        tx = float(np.clip(origin[0] + dist * math.cos(ang), 1.3, sx - 1.3))
        ty = float(np.clip(origin[1] + dist * math.sin(ang), 1.3, sy - 1.3))
        sub_trap = _create_three_sided_u_trap(width=1.30, depth=1.20, wall_h=0.55, wall_t=0.14)
        sub_yaw = math.atan2(ty - origin[1], tx - origin[0])
        sub_trap.apply_transform(
            trimesh.transformations.translation_matrix([tx, ty, 0.0])
            @ trimesh.transformations.rotation_matrix(sub_yaw, [0.0, 0.0, 1.0])
        )
        meshes_list.append(sub_trap)

    return meshes_list, origin


def narrow_hallway_terrain(
    difficulty: float, cfg: "NarrowHallwayTerrainCfg"
) -> tuple[list["trimesh.Trimesh"], np.ndarray]:
    """Dedicated sub-terrain with long straight narrow hallways (~0.77m to 1.01m wide,
    ~30cm nominal clearance on each side of the 0.24m wide robot), a 90-deg corner,
    and a parallel secondary narrow corridor inside the outer arena."""
    import trimesh
    from isaaclab.terrains.trimesh.utils import make_plane

    meshes_list: list[trimesh.Trimesh] = []
    sx, sy = cfg.size
    cx_tile, cy_tile = 0.5 * sx, 0.5 * sy

    ground_plane = make_plane(cfg.size, height=0.0, center_zero=False)
    meshes_list.append(ground_plane)

    # Perimeter walls
    wall_h = 0.60
    wall_t = 0.12
    for ex, ey, tx, ty in [
        (sx, wall_t, 0.5 * sx, sy - 0.5 * wall_t),
        (sx, wall_t, 0.5 * sx, 0.5 * wall_t),
        (wall_t, sy, sx - 0.5 * wall_t, 0.5 * sy),
        (wall_t, sy, 0.5 * wall_t, 0.5 * sy),
    ]:
        meshes_list.append(
            trimesh.creation.box(
                extents=(ex, ey, wall_h),
                transform=trimesh.transformations.translation_matrix([tx, ty, 0.5 * wall_h]),
            )
        )

    # Hallway width narrows with curriculum: 1.01m (diff=0.1) -> 0.84m (diff=0.67, ~30cm/side) -> 0.77m (diff=0.9)
    w = float(1.04 - 0.30 * difficulty)
    wt = 0.14
    wh = 0.58
    y1 = -1.10
    turn_sign = 1.0 if np.random.rand() < 0.5 else -1.0
    hall_yaw = float(np.random.uniform(-np.pi, np.pi))

    # Build L-shaped main hallway (4.8m leg-1 + 3.2m leg-2) and secondary narrow corridor in local coords
    local_boxes: list[tuple[float, float, float, float]] = [
        # Leg 1 outer (bottom) wall
        (4.8 + wt, wt, 0.5 * wt, y1 - 0.5 * w - 0.5 * wt),
        # Leg 1 inner (top) wall stopping cleanly at inner corner x = 2.4 - w
        (4.8 - w, wt, -0.5 * w, y1 + 0.5 * w + 0.5 * wt),
        # Leg 2 outer (right) wall running 3.2m
        (wt, 3.2, 2.4 + 0.5 * wt, (y1 - 0.5 * w) + 1.6),
        # Leg 2 inner (left) wall starting cleanly at inner corner y = y1 + 0.5 * w
        (wt, 3.2 - w, 2.4 - w - 0.5 * wt, y1 + 1.6),
    ]

    # Secondary parallel narrow corridor (2.3m long, width w + 0.04m) in the opposite quadrant
    w2 = w + 0.04
    y2 = 1.30
    x2 = -1.15
    local_boxes.extend([
        (2.30, wt, x2, y2 - 0.5 * w2 - 0.5 * wt),
        (2.30, wt, x2, y2 + 0.5 * w2 + 0.5 * wt),
    ])

    rot_m = trimesh.transformations.rotation_matrix(hall_yaw, [0.0, 0.0, 1.0])
    trans_m = trimesh.transformations.translation_matrix([cx_tile, cy_tile, 0.0])
    full_tf = trans_m @ rot_m

    for lx, ly, bx, by in local_boxes:
        box_mesh = trimesh.creation.box(
            extents=(lx, ly, wh),
            transform=trimesh.transformations.translation_matrix([bx, by * turn_sign, 0.5 * wh]),
        )
        box_mesh.apply_transform(full_tf)
        meshes_list.append(box_mesh)

    # Spawn centered cleanly inside Leg 1 at local (-0.80, y1 * turn_sign), >= 0.385m from either wall
    spawn_local = np.array([-0.80, y1 * turn_sign, 0.0, 1.0], dtype=np.float64)
    spawn_world = full_tf @ spawn_local
    origin = np.array([spawn_world[0], spawn_world[1], 0.0], dtype=np.float64)

    return meshes_list, origin


@configclass
class IndustrialWarehouseTerrainCfg(SubTerrainBaseCfg):
    """Sub-terrain configuration that embeds NVIDIA OpenUSD Industrial Pack obstacles."""

    function = industrial_warehouse_terrain
    proportion: float = 0.30
    size: tuple[float, float] = (8.0, 8.0)
    platform_width: float = 1.6
    num_obstacles_start: int = 4
    num_obstacles_end: int = 12


@configclass
class NarrowHallwayTerrainCfg(SubTerrainBaseCfg):
    """Dedicated sub-terrain configuration with narrow straight corridors & L-turns (~30cm side clearance)."""

    function = narrow_hallway_terrain
    proportion: float = 0.25
    size: tuple[float, float] = (8.0, 8.0)
    platform_width: float = 1.0


@configclass
class ThreeSidedTrapTerrainCfg(SubTerrainBaseCfg):
    """Dedicated sub-terrain configuration with 3-sided U-shaped dead-end blocks."""

    function = three_sided_trap_terrain
    proportion: float = 0.20
    size: tuple[float, float] = (8.0, 8.0)
    platform_width: float = 1.4


# Procedural + OpenUSD Industrial Obstacle Arena Terrain Generator
ROSPUG_NAV_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=2026,
    size=(8.0, 8.0),
    border_width=0.5,
    num_rows=6,
    num_cols=6,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    difficulty_range=(0.1, 0.9),
    sub_terrains={
        "industrial_usd_warehouse": IndustrialWarehouseTerrainCfg(
            proportion=0.30,
            size=(8.0, 8.0),
            platform_width=1.6,
            num_obstacles_start=4,
            num_obstacles_end=11,
        ),
        "narrow_hallway_arena": NarrowHallwayTerrainCfg(
            proportion=0.25,
            size=(8.0, 8.0),
            platform_width=1.0,
        ),
        "three_sided_trap_arena": ThreeSidedTrapTerrainCfg(
            proportion=0.20,
            size=(8.0, 8.0),
            platform_width=1.4,
        ),
        "repeated_boxes": MeshRepeatedBoxesTerrainCfg(
            proportion=0.125,
            size=(8.0, 8.0),
            platform_width=1.6,
            platform_height=0.0,
            object_type="box",
            object_params_start=MeshRepeatedBoxesTerrainCfg.ObjectCfg(
                num_objects=4,
                height=0.45,
                size=(0.45, 0.45),
                max_yx_angle=0.0,
            ),
            object_params_end=MeshRepeatedBoxesTerrainCfg.ObjectCfg(
                num_objects=10,
                height=0.55,
                size=(0.65, 0.50),
                max_yx_angle=0.0,
            ),
        ),
        "repeated_pillars": MeshRepeatedCylindersTerrainCfg(
            proportion=0.125,
            size=(8.0, 8.0),
            platform_width=1.6,
            platform_height=0.0,
            object_type="cylinder",
            object_params_start=MeshRepeatedCylindersTerrainCfg.ObjectCfg(
                num_objects=5,
                height=0.50,
                radius=0.18,
                max_yx_angle=0.0,
            ),
            object_params_end=MeshRepeatedCylindersTerrainCfg.ObjectCfg(
                num_objects=12,
                height=0.60,
                radius=0.25,
                max_yx_angle=0.0,
            ),
        ),
    },
)


@configclass
class RospugNavSceneCfg(InteractiveSceneCfg):
    """Interactive scene configuration with terrain obstacle course, robot, and 2D LiDAR RayCaster."""

    num_envs: int = 512
    env_spacing: float = 8.0
    replicate_physics: bool = True

    # Terrain with Industrial OpenUSD boxes/fences + procedural boxes/pillars
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROSPUG_NAV_TERRAIN_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    # Robot articulation
    robot: ArticulationCfg = ROSPUG_CONFIG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
    )

    # 2D LiDAR Sensor (Oradar MS200 parity):
    # Mounted at lidar_link offset (+0.0985m, 0.0m, +0.0954m) relative to base_link (~0.19m above floor).
    # Unoccluded front-lateral FoV [-100 deg, +100 deg] (matching laser_filter.yaml which masks rear [114.6, 245.2] deg).
    # 180 rays across 200 deg (resolution ~1.117 deg) -> min-pooled into 36 sectors of 5 rays each.
    lidar: RayCasterCfg = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        update_period=0.24,  # Only raycast at 4 Hz high-level rate (instead of 120 Hz physics rate)
        offset=RayCasterCfg.OffsetCfg(pos=(0.0985, 0.0, 0.0954)),
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-100.0, 100.0),
            horizontal_res=200.0 / 179.0,  # Exactly 180 rays in [-100 deg, +100 deg]
        ),
        max_distance=3.5,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )


@configclass
class RospugNavEnvCfg(DirectRLEnvCfg):
    """Stage 2B High-Level Navigation & Obstacle Avoidance Environment Configuration."""

    # ── Timing & Hierarchical Decimation ──────────────────────────────────────
    # Physics dt = 1/120 s (120 Hz).
    # Low-level locomotion step = 6 physics steps (20 Hz = 50 ms).
    # High-level navigation step = 5 low-level steps = 30 physics steps (4 Hz = 250 ms).
    low_level_decimation: int = 6
    high_level_decimation: int = 5
    decimation: int = 30  # 6 * 5 = 30 physics substeps per high-level step (4 Hz)
    episode_length_s: float = 120.0  # Walk 120 seconds continuously; terminate if crashed into wall/obstacle

    # ── Spaces ────────────────────────────────────────────────────────────────
    # High-level action space = 3: [a_vx, a_vy, a_wz] mapped to [cmd_vx, cmd_vy, cmd_wz]
    # High-level observation space = 48:
    #   lidar_sectors(36) + min_front_left_right(3)
    #   + roll(1) + pitch(1) + gyro_z(1) + current_cmd(3) + prev_cmd(3) = 48
    # Privileged critic state space = 9:
    #   true_lin_vel_b(3) + true_ang_vel_b(3) + min_front_left_right(3) = 9
    action_space: int = 3
    observation_space: int = 48
    state_space: int = 9

    # ── Simulation ────────────────────────────────────────────────────────────
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=6,  # Render at 20 Hz (every low-level step) when visualizer is active
        physics=PhysxCfg(
            gpu_max_rigid_patch_count=10 * 2**15,
        ),
    )

    viewer: ViewerCfg = ViewerCfg(
        eye=(3.5, 3.5, 2.6),
        lookat=(0.0, 0.0, 0.20),
    )

    scene: RospugNavSceneCfg = RospugNavSceneCfg()

    # ── Frozen Stage 1 Low-Level Policy Configuration ─────────────────────────
    low_level_checkpoint: str = DEFAULT_LOW_LEVEL_CKPT
    low_level_action_dim: int = 16
    low_level_obs_dim: int = 60

    # Low-level PMTG & CPG parameters (100% parity with Stage 1 RospugEnvCfg)
    pmtg_thigh_amp_min: float = 0.06
    pmtg_thigh_amp_max: float = 0.35
    pmtg_thigh_offset_max: float = 0.20
    pmtg_hip_amp_max: float = 0.20
    pmtg_hip_command_limit: float = 0.15
    pmtg_roll_comp_gain: float = 0.35
    pmtg_calf_amp_min: float = 0.38
    pmtg_calf_amp_max_front: float = 0.46
    pmtg_calf_amp_max_rear: float = 0.75
    pmtg_calf_stance_amp_max: float = 0.35
    pmtg_calf_stance_ctrl_limit: float = 0.20
    pmtg_calf_swing_ctrl_limit_front: float = 0.30
    pmtg_calf_swing_ctrl_limit_rear: float = 0.50
    ctrl_delay_range_ms: tuple[float, float] = (16.5, 40.0)
    plant_delay_mode: str = "nominal_delay"
    observer_receives_delayed_target: bool = False
    observer_type: str = "nominal_1st_order"
    observer_wn: float = 22.492
    observer_zeta: float = 0.889
    observer_tau_nom: float = 0.04
    calf_backlash_range_rad: tuple[float, float] = (0.052, 0.087)
    cpg_nom_vx: float = 0.20
    cpg_k_yaw_thigh: float = 0.11
    cpg_k_yaw_hip: float = 0.08
    cpg_k_crab_hip: float = 1.50
    stationary_cmd_thresh: tuple[float, float, float] = (0.02, 0.015, 0.05)

    # ── High-Level Action Bounds (Safe Hardware Envelope) ─────────────────────
    # Full smooth envelope: vx in [0.0, 0.22], vy in [-0.08, +0.08], wz in [-0.35, +0.35].
    # Soft-shrinkage deadbands allow exact zeros on unused axes (e.g. (0.20,0,0), (0,0,0.30), (0,-0.08,0))
    # while preserving smooth continuous multi-axis combinations whenever needed.
    max_cmd_vx: float = 0.22
    max_cmd_vy: float = 0.08
    max_cmd_wz: float = 0.35
    cmd_ema_alpha: float = 0.78  # Responsive command filter across 4 Hz steps
    vx_deadband_u: float = 0.10  # Maps u_vx <= 0.10 cleanly to 0.0; smooth ramp to 1.0 above
    vy_deadband_u: float = 0.18  # Maps |u_vy| <= 0.18 cleanly to 0.0; smooth ramp to ±1.0 above
    wz_deadband_u: float = 0.15  # Maps |u_wz| <= 0.15 cleanly to 0.0; smooth ramp to ±1.0 above

    # ── 2D LiDAR Processing & Domain Randomization ────────────────────────────
    lidar_max_dist: float = 3.5
    lidar_min_dist: float = 0.12
    lidar_num_rays: int = 180
    lidar_num_sectors: int = 36
    lidar_height_m: float = 0.191
    lidar_noise_std: float = 0.02
    lidar_dropout_prob: float = 0.03

    # ── Crash & Stability Thresholds ──────────────────────────────────────────
    collision_dist_threshold: float = 0.22  # Terminate if LiDAR clearance < 0.22m (crashed into wall/obstacle)
    caution_dist_threshold: float = 0.60
    front_caution_dist: float = 0.60        # Front cone caution zone (< 0.60m)
    side_caution_dist: float = 0.32         # Side caution zone (< 0.32m; safe inside 0.84m hallway!)
    max_roll_pitch: float = 0.40

    # ── Stage 2B Obstacle-Avoidance, Narrow-Hallway & Decisive Command Rewards ──
    rew_scale_forward_vel: float = 12.0      # Dominant reward for brisk forward walking (~0.18-0.22 m/s) when front is open
    rew_scale_clearance: float = 0.30        # Corridor-safe clearance bonus weighted toward front/open path
    rew_scale_obstacle_prox: float = -3.0    # Penalty when front (<0.60m) or side (<0.32m) enters tight caution zone
    rew_scale_forward_hazard: float = -3.5   # Penalize high forward vx when front cone (< ±22 deg) is blocked (<0.65m)
    rew_scale_trap_block: float = -1.2       # Urgency cost per step while inside a 3-sided block (eliminated upon escape)
    rew_scale_trap_hesitation: float = -2.0  # Penalize hesitating (|cmd_wz| < 0.30) when blocked on 3 sides
    rew_scale_front_hesitation: float = -1.2 # Penalize weak turning (|cmd_wz| < 0.25) when front wall is close (<0.62m)
    rew_scale_trap_escape: float = 2.5       # Potential-based Δmin_front_clr progress when turning out of blockage (<0.80m)
    rew_scale_stall: float = -4.0            # Penalize stalling when path is open and aligned (>0.65m)
    rew_scale_corridor_center: float = 1.2   # Reward lateral centering & straight alignment inside narrow hallways
    rew_scale_orientation: float = -2.0      # Penalize body roll & pitch (keeps chassis level and stable)
    rew_scale_straight_yaw: float = -1.5     # Penalize unnecessary yaw spinning when front path & corridor are aligned
    rew_scale_straight_vy: float = -0.60     # Penalize unnecessary lateral crab-walking in open/aligned space
    rew_scale_sign_flip: float = -0.80       # Penalize rapid left-right / lateral dithering (sign reversals)
    rew_scale_axis_parsimony: float = -0.35  # Mild penalty on tiny residual command leakage across inactive axes
    rew_scale_cmd_smooth: float = -0.40      # Penalize jerky command jumps ||c_t - c_{t-1}||^2 (lets decisive pivots start cleanly)
    rew_scale_collision: float = -20.0       # Terminal penalty for crashing into a wall/obstacle or falling
    rew_scale_alive: float = 0.40            # Survival bonus strictly for healthy open/corridor walking
