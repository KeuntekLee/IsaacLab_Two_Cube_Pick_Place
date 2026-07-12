# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single SO101 two-cube choice pick-and-place environment configuration."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.spawners.materials.visual_materials_cfg import PreviewSurfaceCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_assets.robots.so_arm101 import SO_ARM101_CFG
from isaacsim.core.utils.rotations import euler_angles_to_quat

from isaaclab_tasks.manager_based.manipulation.pick_place import mdp
from isaaclab_tasks.manager_based.manipulation.pick_place.pick_place_env_cfg import (
    ObservationsCfg,
    PickPlaceSceneCfg,
)


ROBOT_ROOT_POS = (0.0, 0.0, 0.0)
ROBOT_ROOT_ROT = (0.7071, 0.0, 0.0, 0.7071)

CUBE_SIZE = (0.03, 0.03, 0.03)
CUBE_Z = 0.015
BIN_Z = 0.0

# Grid points are relative to the environment origin and intentionally stay inside
# a conservative SO101 workspace for this scripted MoveIt policy.
LAYOUT_GRID_XS = (0.17, 0.1975, 0.225, 0.2525, 0.28)
LAYOUT_GRID_YS = (-0.13, -0.08, -0.03, 0.02, 0.07)
LAYOUT_GRID_POINTS = tuple((x, y) for x in LAYOUT_GRID_XS for y in LAYOUT_GRID_YS)
CUBE_ALLOWED_GRID_INDICES = tuple(
    idx for idx, (x, y) in enumerate(LAYOUT_GRID_POINTS) if not (x >= 0.2525 and y <= -0.13)
)
BIN_ALLOWED_GRID_INDICES = tuple(
    idx for idx, (x, y) in enumerate(LAYOUT_GRID_POINTS) if x >= 0.225 and y >= -0.08
)
GRID_XY_JITTER = 0.006
GRID_YAW_JITTER = 0.25
REACH_DISTANCE = (0.16, 0.37)
MIN_CUBE_CUBE_DISTANCE = 0.055
MIN_CUBE_BIN_DISTANCE = 0.10
MAX_LAYOUT_SAMPLE_TRIES = 200

BIN_USD_PATH = f"{ISAACLAB_NUCLEUS_DIR}/Mimic/nut_pour_task/nut_pour_assets/sorting_bin_blue.usd"
BIN_SCALE = (0.35, 0.35, 0.35)


def _get_root_pos_w(asset) -> torch.Tensor:
    if hasattr(asset, "data") and hasattr(asset.data, "root_pos_w"):
        return asset.data.root_pos_w[:, :3]
    positions, _ = asset.get_world_poses()
    return positions[:, :3]


def red_cube_position_in_robot_root_frame(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("red_cube"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    cube = env.scene[cube_cfg.name]
    return _get_root_pos_w(cube) - robot.data.root_pos_w[:, :3]


def blue_cube_position_in_robot_root_frame(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("blue_cube"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    cube = env.scene[cube_cfg.name]
    return _get_root_pos_w(cube) - robot.data.root_pos_w[:, :3]


def box_position_in_robot_root_frame(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    box = env.scene[box_cfg.name]
    return _get_root_pos_w(box) - robot.data.root_pos_w[:, :3]


def ee_to_red_cube_distance(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="gripper"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("red_cube"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    cube = env.scene[cube_cfg.name]
    body_ids = robot_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids, _ = robot.find_bodies("gripper")
    ee_pos_w = robot.data.body_pos_w[:, body_ids[0], :].clone()
    return torch.norm(ee_pos_w - _get_root_pos_w(cube), dim=1, keepdim=True)


def ee_to_blue_cube_distance(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="gripper"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("blue_cube"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    cube = env.scene[cube_cfg.name]
    body_ids = robot_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids, _ = robot.find_bodies("gripper")
    ee_pos_w = robot.data.body_pos_w[:, body_ids[0], :].clone()
    return torch.norm(ee_pos_w - _get_root_pos_w(cube), dim=1, keepdim=True)


def _sample_grid_pose_values(
    num_samples: int,
    grid_points: Sequence[tuple[float, float]],
    z: float,
    xy_jitter: float,
    yaw_jitter: float,
    device,
    allowed_grid_indices: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = torch.tensor(grid_points, dtype=torch.float32, device=device)
    if allowed_grid_indices is None:
        grid_ids = torch.randint(0, grid.shape[0], (num_samples,), device=device)
    else:
        allowed = torch.tensor(allowed_grid_indices, dtype=torch.long, device=device)
        selected_ids = torch.randint(0, allowed.shape[0], (num_samples,), device=device)
        grid_ids = allowed[selected_ids]
    xy = grid[grid_ids].clone()
    if xy_jitter > 0.0:
        xy += math_utils.sample_uniform(-xy_jitter, xy_jitter, (num_samples, 2), device=device)
    samples = torch.zeros((num_samples, 6), dtype=torch.float32, device=device)
    samples[:, :2] = xy
    samples[:, 2] = z
    if yaw_jitter > 0.0:
        samples[:, 5] = math_utils.sample_uniform(-yaw_jitter, yaw_jitter, (num_samples,), device=device)
    return samples, grid_ids


def _write_dynamic_root_pose(asset, positions, orientations, env_ids):
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=positions.device), env_ids=env_ids)


def _write_kinematic_root_pose(asset, positions, orientations, env_ids):
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)


def reset_two_cube_choice_scene(env, env_ids):
    """Reset articulations and rigid objects to defaults before layout randomization."""
    for name, obj in env.scene.rigid_objects.items():
        default_root = obj.data.default_root_state[env_ids].clone()
        default_root[:, 0:3] += env.scene.env_origins[env_ids]
        obj.write_root_pose_to_sim(default_root[:, :7], env_ids=env_ids)
        if name != "box":
            obj.write_root_velocity_to_sim(default_root[:, 7:], env_ids=env_ids)

    for art in env.scene.articulations.values():
        default_root = art.data.default_root_state[env_ids].clone()
        default_root[:, 0:3] += env.scene.env_origins[env_ids]
        art.write_root_pose_to_sim(default_root[:, :7], env_ids=env_ids)
        art.write_root_velocity_to_sim(default_root[:, 7:], env_ids=env_ids)
        art.write_joint_state_to_sim(
            art.data.default_joint_pos[env_ids].clone(),
            art.data.default_joint_vel[env_ids].clone(),
            env_ids=env_ids,
        )


def randomize_two_cubes_and_bin(
    env,
    env_ids,
    layout_grid_points=LAYOUT_GRID_POINTS,
    cube_allowed_grid_indices=CUBE_ALLOWED_GRID_INDICES,
    bin_allowed_grid_indices=BIN_ALLOWED_GRID_INDICES,
    cube_z=CUBE_Z,
    bin_z=BIN_Z,
    xy_jitter=GRID_XY_JITTER,
    yaw_jitter=GRID_YAW_JITTER,
    reach_distance=REACH_DISTANCE,
    min_cube_cube_distance=MIN_CUBE_CUBE_DISTANCE,
    min_cube_bin_distance=MIN_CUBE_BIN_DISTANCE,
    max_tries=MAX_LAYOUT_SAMPLE_TRIES,
):
    """Randomize red/blue cubes and bin with spacing and robot reach constraints."""
    red_cube = env.scene["red_cube"]
    blue_cube = env.scene["blue_cube"]
    box = env.scene["box"]
    robot = env.scene["robot"]
    num_envs = len(env_ids)
    device = red_cube.device

    red_samples, red_grid_ids = _sample_grid_pose_values(
        num_envs, layout_grid_points, cube_z, xy_jitter, yaw_jitter, device, cube_allowed_grid_indices
    )
    blue_samples, blue_grid_ids = _sample_grid_pose_values(
        num_envs, layout_grid_points, cube_z, xy_jitter, yaw_jitter, device, cube_allowed_grid_indices
    )
    bin_samples, bin_grid_ids = _sample_grid_pose_values(
        num_envs, layout_grid_points, bin_z, xy_jitter, yaw_jitter, device, bin_allowed_grid_indices
    )

    env_origins = env.scene.env_origins[env_ids]
    robot_xy = robot.data.root_pos_w[env_ids, :2]
    reach_min, reach_max = reach_distance

    for _ in range(max_tries):
        red_xy_w = red_samples[:, :2] + env_origins[:, :2]
        blue_xy_w = blue_samples[:, :2] + env_origins[:, :2]
        bin_xy_w = bin_samples[:, :2] + env_origins[:, :2]
        red_reach = torch.linalg.norm(red_xy_w - robot_xy, dim=1)
        blue_reach = torch.linalg.norm(blue_xy_w - robot_xy, dim=1)
        bin_reach = torch.linalg.norm(bin_xy_w - robot_xy, dim=1)
        invalid = (
            (torch.linalg.norm(red_xy_w - blue_xy_w, dim=1) < min_cube_cube_distance)
            | (torch.linalg.norm(red_xy_w - bin_xy_w, dim=1) < min_cube_bin_distance)
            | (torch.linalg.norm(blue_xy_w - bin_xy_w, dim=1) < min_cube_bin_distance)
            | (red_reach < reach_min)
            | (red_reach > reach_max)
            | (blue_reach < reach_min)
            | (blue_reach > reach_max)
            | (bin_reach < reach_min)
            | (bin_reach > reach_max)
        )
        if not bool(torch.any(invalid).item()):
            break
        num_invalid = int(invalid.sum().item())
        red_samples[invalid], red_grid_ids[invalid] = _sample_grid_pose_values(
            num_invalid, layout_grid_points, cube_z, xy_jitter, yaw_jitter, device, cube_allowed_grid_indices
        )
        blue_samples[invalid], blue_grid_ids[invalid] = _sample_grid_pose_values(
            num_invalid, layout_grid_points, cube_z, xy_jitter, yaw_jitter, device, cube_allowed_grid_indices
        )
        bin_samples[invalid], bin_grid_ids[invalid] = _sample_grid_pose_values(
            num_invalid, layout_grid_points, bin_z, xy_jitter, yaw_jitter, device, bin_allowed_grid_indices
        )

    red_positions = red_samples[:, :3] + env_origins
    blue_positions = blue_samples[:, :3] + env_origins
    bin_positions = bin_samples[:, :3] + env_origins
    red_quats = math_utils.quat_from_euler_xyz(red_samples[:, 3], red_samples[:, 4], red_samples[:, 5])
    blue_quats = math_utils.quat_from_euler_xyz(blue_samples[:, 3], blue_samples[:, 4], blue_samples[:, 5])
    bin_quats = math_utils.quat_from_euler_xyz(bin_samples[:, 3], bin_samples[:, 4], bin_samples[:, 5])

    _write_dynamic_root_pose(red_cube, red_positions, red_quats, env_ids)
    _write_dynamic_root_pose(blue_cube, blue_positions, blue_quats, env_ids)
    _write_kinematic_root_pose(box, bin_positions, bin_quats, env_ids)

    if num_envs > 0:
        print(
            "[Randomize] "
            f"env={int(env_ids[0].item())} "
            f"red_grid={int(red_grid_ids[0].item())} "
            f"red=({red_positions[0, 0].item():.3f},{red_positions[0, 1].item():.3f}) "
            f"blue_grid={int(blue_grid_ids[0].item())} "
            f"blue=({blue_positions[0, 0].item():.3f},{blue_positions[0, 1].item():.3f}) "
            f"bin_grid={int(bin_grid_ids[0].item())} "
            f"bin=({bin_positions[0, 0].item():.3f},{bin_positions[0, 1].item():.3f})"
        )


@configclass
class TwoCubeChoiceEventCfg:
    reset_all = EventTerm(func=reset_two_cube_choice_scene, mode="reset")
    randomize_layout = EventTerm(func=randomize_two_cubes_and_bin, mode="reset")


@configclass
class TwoCubeChoiceJointActionCfg:
    """6D joint position action: SO101 arm[5] + jaw[1]."""

    arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"],
        scale=1.0,
        offset=0.0,
        use_default_offset=False,
        preserve_order=True,
    )
    gripper = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["Jaw"],
        scale=1.0,
        offset=0.0,
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class TwoCubeChoiceObservationsCfg(ObservationsCfg):
    def __post_init__(self):
        self.policy = TwoCubeChoiceObservationsCfg.TwoCubeChoicePolicyCfg()

    @configclass
    class TwoCubeChoicePolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        red_cube_position = ObsTerm(func=red_cube_position_in_robot_root_frame)
        blue_cube_position = ObsTerm(func=blue_cube_position_in_robot_root_frame)
        box_position = ObsTerm(func=box_position_in_robot_root_frame)
        ee_to_red_cube_dist = ObsTerm(func=ee_to_red_cube_distance)
        ee_to_blue_cube_dist = ObsTerm(func=ee_to_blue_cube_distance)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True


@configclass
class SO101TwoCubeChoiceEnvCfg(ManagerBasedEnvCfg):
    """Single SO101 task-conditioned pick-place environment with red and blue cubes."""

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: TwoCubeChoiceObservationsCfg = TwoCubeChoiceObservationsCfg()
    actions: TwoCubeChoiceJointActionCfg = TwoCubeChoiceJointActionCfg()
    events: TwoCubeChoiceEventCfg = TwoCubeChoiceEventCfg()

    def __post_init__(self):
        self.decimation = 1
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = 4
        self.sim.sync_real_time = True

        self.scene.robot = SO_ARM101_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=SO_ARM101_CFG.init_state.replace(pos=ROBOT_ROOT_POS, rot=ROBOT_ROOT_ROT),
        )

        self.scene.red_cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/RedCube",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.19, -0.10, CUBE_Z], rot=[1.0, 0.0, 0.0, 0.0]),
            spawn=sim_utils.CuboidCfg(
                size=CUBE_SIZE,
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(),
                visual_material=PreviewSurfaceCfg(diffuse_color=(0.85, 0.02, 0.02)),
            ),
        )
        self.scene.blue_cube = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/BlueCube",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.23, -0.04, CUBE_Z], rot=[1.0, 0.0, 0.0, 0.0]),
            spawn=sim_utils.CuboidCfg(
                size=CUBE_SIZE,
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(),
                visual_material=PreviewSurfaceCfg(diffuse_color=(0.02, 0.12, 0.85)),
            ),
        )
        self.scene.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.31, -0.05, BIN_Z], rot=[1.0, 0.0, 0.0, 0.0]),
            spawn=UsdFileCfg(
                usd_path=BIN_USD_PATH,
                scale=BIN_SCALE,
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_depenetration_velocity=5.0,
                    disable_gravity=True,
                    kinematic_enabled=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
        )

        self.scene.cube = None
        self.scene.camera_ego = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/gripper/gripper_cam",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                projection_type="pinhole",
                f_stop=100.0,
                focal_length=13.5,
                focus_distance=0.05,
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=(-0.005, 0.06, -0.062),
                rot=euler_angles_to_quat(np.array([-45, 0, 0]), degrees=True),
                convention="opengl",
            ),
        )


@configclass
class SO101TwoCubeChoiceEnvCfg_PLAY(SO101TwoCubeChoiceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
