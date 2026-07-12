# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grounded paired-random single SO101 red/green cube choice recording with recovery demos.

This variant stores joint state/action in CoRL-style motor space, fixes the bin
pose, and samples red/green cube positions with spacing constraints. Each layout
is saved as one prompt-conditioned pair: one successful red episode and one
successful green episode. The next layout is sampled only after both colors have
been accepted, so the dataset contains same-scene counterfactual supervision
without repeating the same layout many times.

Compared with the plain random-layout collector, a configurable fraction of
episodes intentionally approaches a slightly offset pregrasp pose and then
recenters above the target before lowering. This gives the policy recovery
examples around the grasp phase without changing the ROS2/MoveIt bridge API.
"""

import argparse
import os
import queue
import signal
import threading
import time
from collections.abc import Sequence

from isaaclab.app import AppLauncher

_DIAG_RECEIVED_SIGNALS: list[str] = []


def _diag_signal_handler(signum, frame):
    signame = signal.Signals(signum).name
    msg = f"[DIAG] received signal {signame}({signum})"
    _DIAG_RECEIVED_SIGNALS.append(msg)
    print(msg, flush=True)
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


for _diag_sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    try:
        signal.signal(_diag_sig, _diag_signal_handler)
    except (AttributeError, OSError, ValueError):
        pass


parser = argparse.ArgumentParser(
    description="Grounded paired-random SO101 red/green cube choice pick-and-place with MoveIt and LeRobot."
)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--dataset_dir", type=str, default=None)
parser.add_argument("--num_episodes", type=int, default=10, help="Number of saved successful episodes (0 = infinite).")
parser.add_argument("--vcodec", type=str, default="libsvtav1")
parser.add_argument("--save_failed_episodes", action="store_true", default=False)
parser.add_argument("--streaming_encoding", action="store_true", default=True)
parser.add_argument(
    "--task-sampling",
    choices=("alternate", "random"),
    default="alternate",
    help=(
        "Pair order policy. 'alternate' flips red-first/green-first by layout id; "
        "'random' samples the order per layout."
    ),
)
parser.add_argument(
    "--paired-num-layouts",
    type=int,
    default=0,
    help="Deprecated compatibility option. Random layout mode samples each episode independently.",
)
parser.add_argument(
    "--layout-repeats",
    type=int,
    default=1,
    help="Deprecated compatibility option. Paired-random mode saves one red/green pair per layout.",
)
parser.add_argument(
    "--paired-xy-jitter",
    type=float,
    default=0.0,
    help="Deprecated compatibility option. Use --random-xy-jitter.",
)
parser.add_argument(
    "--micro-xy-jitter",
    type=float,
    default=0.006,
    help="Deprecated compatibility option. Use --random-xy-jitter.",
)
parser.add_argument(
    "--random-xy-jitter",
    type=float,
    default=0.012,
    help="Uniform XY jitter in meters around each sampled grid cell for every episode.",
)
parser.add_argument(
    "--paired-yaw-jitter",
    type=float,
    default=0.0,
    help="Deprecated compatibility option. Use --random-yaw-jitter.",
)
parser.add_argument(
    "--micro-yaw-jitter",
    type=float,
    default=0.25,
    help="Deprecated compatibility option. Use --random-yaw-jitter.",
)
parser.add_argument(
    "--random-yaw-jitter",
    type=float,
    default=0.0,
    help="Uniform object yaw jitter in radians for every episode. Defaults to 0 for aligned cube grasps.",
)
parser.add_argument(
    "--min-cube-cube-distance",
    type=float,
    default=0.09,
    help="Minimum red/green cube XY distance in meters.",
)
parser.add_argument(
    "--min-cube-bin-distance",
    type=float,
    default=0.10,
    help="Minimum cube/bin XY distance in meters.",
)
parser.add_argument(
    "--max-failed-attempts-per-layout-task",
    type=int,
    default=3,
    help=(
        "Resample the current random layout after this many consecutive failed attempts for the same task. "
        "0 disables."
    ),
)
parser.add_argument(
    "--disable-balanced-layout-strata",
    action="store_true",
    default=False,
    help="Deprecated compatibility option. Random layout mode does not use fixed strata.",
)
parser.add_argument(
    "--balanced-strata-margin",
    type=float,
    default=0.02,
    help="Minimum x/y separation margin used by balanced layout strata.",
)
parser.add_argument(
    "--disable-prompt-variation",
    action="store_true",
    default=True,
    help="Use one fixed prompt template instead of rotating matched red/green prompt templates.",
)
parser.add_argument(
    "--enable-prompt-variation",
    dest="disable_prompt_variation",
    action="store_false",
    help="Rotate prompt templates. Disabled by default in this recovery collector.",
)
parser.add_argument(
    "--recovery-demo-ratio",
    type=float,
    default=0.4,
    help="Fraction of saved-attempt episodes that include an offset pregrasp followed by recentering.",
)
parser.add_argument(
    "--recovery-offset-sigma",
    type=float,
    default=0.006,
    help="Standard deviation in meters for XY pregrasp offset recovery demos.",
)
parser.add_argument(
    "--recovery-offset-max",
    type=float,
    default=0.015,
    help="Absolute clamp in meters for XY pregrasp offset recovery demos.",
)
parser.add_argument(
    "--recovery-pregrasp-height",
    type=float,
    default=0.085,
    help="Height in meters above the grasp pose for the intentionally offset recovery pregrasp.",
)
parser.add_argument(
    "--recovery-recenter-height",
    type=float,
    default=0.070,
    help="Height in meters above the grasp pose for the centered recovery waypoint before lowering.",
)
parser.add_argument(
    "--disable-layout-reachability-precheck",
    action="store_true",
    default=False,
    help="Disable DiffIK reachability precheck before collecting each random layout.",
)
parser.add_argument(
    "--layout-precheck-pos-tolerance",
    type=float,
    default=0.02,
    help="Maximum allowed precheck EE position error in meters for approach/lower/lift/place poses.",
)
parser.add_argument(
    "--layout-precheck-resample-tries",
    type=int,
    default=80,
    help="Maximum number of layout resamples before failing the reachability precheck.",
)
parser.add_argument(
    "--layout-precheck-reject-saturation",
    action="store_true",
    default=False,
    help="Reject a layout when the precheck IK target saturates any joint limit.",
)
parser.add_argument("--plan-timeout", type=float, default=12.0)
parser.add_argument("--ik-steps", type=int, default=160)
parser.add_argument("--ik-pos-tolerance", type=float, default=0.008)
parser.add_argument("--trajectory-point-steps", type=int, default=3)
parser.add_argument("--trajectory-time-scale", type=float, default=1.0)
parser.add_argument("--max-trajectory-control-steps", type=int, default=1200)
parser.add_argument(
    "--wait-for-moveit-trajectories",
    dest="wait_for_moveit_trajectories",
    action="store_true",
    default=True,
)
parser.add_argument("--no-wait-for-moveit-trajectories", dest="wait_for_moveit_trajectories", action="store_false")
parser.add_argument("--moveit-goal-tolerance", type=float, default=1.0e-3)
parser.add_argument("--joint-goal-topic", default="/isaaclab/joint_goal")
parser.add_argument("--planned-trajectory-topic", default="/isaaclab/planned_trajectory")
parser.add_argument("--plan-status-topic", default="/isaaclab/plan_status")
parser.add_argument("--joint-state-topic", default="/joint_states")
parser.add_argument("--mirror-joint-state-topic", default="/isaac_joint_states")
parser.add_argument("--use-sim-time", dest="use_sim_time", action="store_true", default=True)
parser.add_argument("--no-use-sim-time", dest="use_sim_time", action="store_false")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")

import numpy as np
import torch

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String
    from trajectory_msgs.msg import JointTrajectory

    moveit_qos = QoSProfile(
        depth=10,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.VOLATILE,
    )
    ROS_AVAILABLE = True
except ModuleNotFoundError:
    rclpy = None
    ExternalShutdownException = Exception
    Node = object
    Parameter = None
    JointState = object
    Float64MultiArray = object
    String = object
    JointTrajectory = object
    ROS_AVAILABLE = False
    print("[ROS] rclpy is not available; MoveIt planning cannot run.")

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.spawners.materials.visual_materials_cfg import PreviewSurfaceCfg
from isaacsim.core.utils.rotations import euler_angles_to_quat

import isaaclab_tasks  # noqa: F401

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    LEROBOT_AVAILABLE = True
except ImportError:
    LEROBOT_AVAILABLE = False
    print("[WARNING] LeRobot not installed. Data collection disabled.")

from bimanual_config.so101_two_cube_choice_env_cfg import (
    BIN_Z,
    CUBE_ALLOWED_GRID_INDICES,
    CUBE_Z,
    LAYOUT_GRID_POINTS,
    REACH_DISTANCE,
    SO101TwoCubeChoiceEnvCfg,
)


DATASET_FPS = 30
EXPECTED_CONTROL_HZ = 120
EXPECTED_RECORD_INTERVAL = EXPECTED_CONTROL_HZ // DATASET_FPS
CAMERA_HEIGHT = 480
CAMERA_WIDTH = 640

ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
ISAAC_SO101_JOINT_NAMES = [*ARM_JOINT_NAMES, "Jaw"]
LEROBOT_FEATURE_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
CORL_RAD_TO_MOTOR_SCALE = np.asarray(
    [62.38264564, 55.26906717, 58.96867011, 56.29521991, 31.83876176],
    dtype=np.float32,
)
CORL_RAD_TO_MOTOR_BIAS = np.asarray(
    [-2.583732054, 0.3815176007, 10.26684756, 4.663212439, 0.02442002364],
    dtype=np.float32,
)
CORL_GRIPPER_MOTOR_OPEN = 30.0
CORL_GRIPPER_RAD_SCALE = 45.74727308
CORL_GRIPPER_RAD_BIAS = 0.07017545408

STATE_MACHINE_EPISODE_STEP = 360
RECORD_START_STEP = 0
RECORD_END_STEP = 300
RESET_RENDER_WARMUP_STEPS = 15
RESET_RENDER_WARMUP_RERENDERS = 2
SUCCESS_THRESHOLD = 0.05
WRONG_CUBE_MOTION_THRESHOLD = 0.06
JOINT_LIMIT_SATURATION_TOL = 1.0e-3
PHASE_ARM_SETTLE_STEPS = 12
PHASE_GRIPPER_HOLD_STEPS = 90
GRIPPER_RAMP_STEPS = 45

LINK_OFFSET = (0.0, 0.01, 0.105)
FIXED_BIN_XY = (0.28, 0.02)
HOME_EE_POS_W = (0.050, 0.021, 0.126)
HOME_EE_QUAT_WXYZ = (-0.693, -0.140, 0.140, 0.693)
# The vertical target is the reachable IsaacLab gripper-frame convention used by the MoveIt teacher.
VERTICAL_TARGET_EE_QUAT_WXYZ = (-0.7071, 0.0, 0.0, 0.7071)

GRIPPER_OPEN = 1.0
GRIPPER_CLOSE = -1.0
JAW_OPEN_POS = 1.0
JAW_CLOSE_POS = 0.0

TOP_CAMERA_POS = (0.50, 0.00, 0.72)
TOP_CAMERA_FOCAL_LENGTH = 20.0
TOP_CAMERA_ROT_EULER_DEG = (28.0, 0.0, 90.0)

PHASE_COMMAND_STEPS = [0, 30, 40, 50, 90, 100, 150, 200, 250]
PHASE_HOLD_STEPS = [
    PHASE_ARM_SETTLE_STEPS,
    PHASE_ARM_SETTLE_STEPS,
    PHASE_ARM_SETTLE_STEPS,
    PHASE_ARM_SETTLE_STEPS,
    PHASE_GRIPPER_HOLD_STEPS,
    PHASE_ARM_SETTLE_STEPS,
    PHASE_ARM_SETTLE_STEPS,
    PHASE_GRIPPER_HOLD_STEPS,
    PHASE_ARM_SETTLE_STEPS,
]
MOVEIT_COMMAND_STEPS = {0, 30, 40, 50, 100, 150, 250}
GRIPPER_ONLY_COMMAND_STEPS = {90, 200}
PHASE_NAMES = [
    "APPROACH_TARGET",
    "OFFSET_PREGRASP",
    "RECENTER_PREGRASP",
    "LOWER_TO_TARGET",
    "CLOSE_GRIPPER",
    "LIFT_TARGET",
    "MOVE_TO_BIN",
    "RELEASE_GRIPPER",
    "HOME",
]


def phase_from_step(step: int) -> int:
    if step in PHASE_COMMAND_STEPS:
        return PHASE_COMMAND_STEPS.index(step)
    for idx, command_step in enumerate(PHASE_COMMAND_STEPS):
        if step < command_step:
            return max(0, idx - 1)
    return len(PHASE_COMMAND_STEPS) - 1


def make_target_grasp_quat(device: str) -> torch.Tensor:
    return torch.tensor(VERTICAL_TARGET_EE_QUAT_WXYZ, dtype=torch.float32, device=device)


class TwoCubeChoiceStateMachine:
    """Phase machine for choosing one cube by task string and placing it into the bin."""

    def __init__(self, num_envs: int, device: str):
        self.num_envs = num_envs
        self.device = device
        self.phase_index = 0
        self.step_count = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.des_ee_pos = torch.zeros(num_envs, 3, dtype=torch.float32, device=device)
        self.des_ee_quat = torch.zeros(num_envs, 4, dtype=torch.float32, device=device)
        self.des_gripper = torch.full((num_envs,), GRIPPER_OPEN, dtype=torch.float32, device=device)
        self.recovery_enabled = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.recovery_offset_xy = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
        self._home_pos = torch.tensor(HOME_EE_POS_W, dtype=torch.float32, device=device)
        self._home_quat = torch.tensor(HOME_EE_QUAT_WXYZ, dtype=torch.float32, device=device)
        self._target_quat = make_target_grasp_quat(device)
        self._link_offset = torch.tensor(LINK_OFFSET, dtype=torch.float32, device=device)
        self.reset_idx()

    def reset_idx(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        self.phase_index = 0
        self.step_count[env_ids] = PHASE_COMMAND_STEPS[0]
        self.des_gripper[env_ids] = GRIPPER_OPEN

    def configure_recovery(self, enabled: bool, offset_xy: torch.Tensor | Sequence[float] | None = None):
        self.recovery_enabled[:] = bool(enabled)
        if offset_xy is None:
            self.recovery_offset_xy.zero_()
            return
        if not isinstance(offset_xy, torch.Tensor):
            offset_xy = torch.tensor(offset_xy, dtype=torch.float32, device=self.device)
        offset_xy = offset_xy.to(device=self.device, dtype=torch.float32).reshape(-1)
        self.recovery_offset_xy[:] = offset_xy[:2].view(1, 2)

    def advance(self):
        if self.phase_index < len(PHASE_COMMAND_STEPS) - 1:
            self.phase_index += 1
        if not bool(self.recovery_enabled[0].item()) and self.phase_index in (1, 2):
            self.phase_index = 3
        self.step_count[:] = PHASE_COMMAND_STEPS[self.phase_index]

    def is_final_phase(self) -> bool:
        return self.phase_index >= len(PHASE_COMMAND_STEPS) - 1

    def current_command_step(self) -> int:
        return PHASE_COMMAND_STEPS[self.phase_index]

    def _compute_grasp_pose(
        self, target_cube_quat_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_cube_yaw_quat_w = math_utils.yaw_quat(target_cube_quat_w)
        target_link_offset = math_utils.quat_apply_yaw(
            target_cube_yaw_quat_w,
            self._link_offset.expand(target_cube_quat_w.shape[0], -1),
        )
        target_quat = math_utils.quat_mul(
            target_cube_yaw_quat_w,
            self._target_quat.expand(target_cube_quat_w.shape[0], -1),
        )
        target_quat = target_quat / torch.clamp(torch.linalg.norm(target_quat, dim=-1, keepdim=True), min=1.0e-6)
        return target_link_offset, target_quat

    def compute_for_command_step(
        self,
        command_step: int,
        target_cube_pos_w: torch.Tensor,
        target_cube_quat_w: torch.Tensor,
        box_pos_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step = torch.full((self.num_envs,), command_step, dtype=torch.int32, device=self.device)
        target_link_offset, target_quat = self._compute_grasp_pose(target_cube_quat_w)
        recovery_offset = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        recovery_offset[:, :2] = self.recovery_offset_xy

        m = step == 0
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m] + torch.tensor(
            (0.0, 0.0, 0.05), dtype=torch.float32, device=self.device
        )
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_OPEN

        m = step == 30
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m] + recovery_offset[m] + torch.tensor(
            (0.0, 0.0, args_cli.recovery_pregrasp_height), dtype=torch.float32, device=self.device
        )
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_OPEN

        m = step == 40
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m] + torch.tensor(
            (0.0, 0.0, args_cli.recovery_recenter_height), dtype=torch.float32, device=self.device
        )
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_OPEN

        m = step == 50
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m]
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_OPEN

        m = step == 90
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m]
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_CLOSE

        m = step == 100
        self.des_ee_pos[m] = target_cube_pos_w[m] + target_link_offset[m] + torch.tensor(
            (0.0, 0.0, 0.10), dtype=torch.float32, device=self.device
        )
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_CLOSE

        m = step == 150
        self.des_ee_pos[m] = box_pos_w[m] + torch.tensor((0.0, 0.0, 0.15), dtype=torch.float32, device=self.device)
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_CLOSE

        m = step == 200
        self.des_ee_pos[m] = box_pos_w[m] + torch.tensor((0.0, 0.0, 0.15), dtype=torch.float32, device=self.device)
        self.des_ee_quat[m] = target_quat[m]
        self.des_gripper[m] = GRIPPER_OPEN

        m = step == 250
        self.des_ee_pos[m] = self._home_pos
        self.des_ee_quat[m] = self._home_quat
        self.des_gripper[m] = GRIPPER_OPEN

        output = torch.cat((self.des_ee_pos, self.des_ee_quat, self.des_gripper.unsqueeze(-1)), dim=-1)
        return output, step

    def compute(
        self,
        target_cube_pos_w: torch.Tensor,
        target_cube_quat_w: torch.Tensor,
        box_pos_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compute_for_command_step(
            self.current_command_step(),
            target_cube_pos_w,
            target_cube_quat_w,
            box_pos_w,
        )


class SO101DiffIKGoalGenerator:
    """Differential IK teacher used to turn a world-frame EE pose into a MoveIt joint goal."""

    def __init__(self, robot, num_envs: int, device: str):
        self.robot = robot
        self.device = device
        missing = [joint_name for joint_name in ARM_JOINT_NAMES if joint_name not in robot.joint_names]
        if missing:
            raise ValueError(f"Robot missing arm joints: {missing}")
        self.joint_ids = [robot.joint_names.index(joint_name) for joint_name in ARM_JOINT_NAMES]

        body_ids, body_names = robot.find_bodies("gripper")
        if len(body_ids) != 1:
            raise ValueError(f"Expected one 'gripper' body, found {len(body_ids)}: {body_names}")
        self.body_idx = body_ids[0]
        if robot.is_fixed_base:
            self.jacobi_body_idx = self.body_idx - 1
            self.jacobi_joint_ids = self.joint_ids
        else:
            self.jacobi_body_idx = self.body_idx
            self.jacobi_joint_ids = [j + 6 for j in self.joint_ids]

        self.controller = DifferentialIKController(
            cfg=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=num_envs,
            device=device,
        )

    def reset(self):
        self.controller.reset()

    def compute_frame_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        ee_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
        ee_quat_w = self.robot.data.body_quat_w[:, self.body_idx]
        return math_utils.subtract_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            ee_pos_w,
            ee_quat_w,
        )

    def compute_frame_jacobian(self) -> torch.Tensor:
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.jacobi_body_idx, :, self.jacobi_joint_ids].clone()
        base_rot_matrix = math_utils.matrix_from_quat(math_utils.quat_inv(self.robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def compute(self, target_pose_b: torch.Tensor) -> torch.Tensor:
        ee_pos_b, ee_quat_b = self.compute_frame_pose()
        joint_pos = self.robot.data.joint_pos[:, self.joint_ids]
        if torch.any(torch.linalg.norm(ee_quat_b, dim=-1) <= 1.0e-6):
            return joint_pos.clone()
        self.controller.set_command(target_pose_b, ee_pos_b, ee_quat_b)
        return self.controller.compute(ee_pos_b, ee_quat_b, self.compute_frame_jacobian(), joint_pos)

    def position_error(self, target_pos_w: torch.Tensor) -> float:
        ee_pos_w = self.robot.data.body_pos_w[:, self.body_idx]
        errors = torch.linalg.norm(ee_pos_w[:, :3] - target_pos_w[:, :3], dim=-1)
        return float(torch.max(errors).item())


def get_root_pos_w(asset) -> torch.Tensor:
    if hasattr(asset, "data") and hasattr(asset.data, "root_pos_w"):
        return asset.data.root_pos_w[:, :3].clone()
    pos, _ = asset.get_world_poses()
    return pos[:, :3].clone()


def get_root_quat_w(asset) -> torch.Tensor:
    if hasattr(asset, "data") and hasattr(asset.data, "root_quat_w"):
        return asset.data.root_quat_w[:, :4].clone()
    _, quat = asset.get_world_poses()
    return quat[:, :4].clone()


def _write_dynamic_root_pose(asset, positions: torch.Tensor, orientations: torch.Tensor, env_ids: torch.Tensor):
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    zero_velocity = torch.zeros((len(env_ids), 6), dtype=positions.dtype, device=positions.device)
    asset.write_root_velocity_to_sim(zero_velocity, env_ids=env_ids)


def _write_kinematic_root_pose(asset, positions: torch.Tensor, orientations: torch.Tensor, env_ids: torch.Tensor):
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)


def _sample_allowed_grid_id(allowed_grid_indices: Sequence[int], device: str) -> int:
    allowed = torch.tensor(allowed_grid_indices, dtype=torch.long, device=device)
    selected = torch.randint(0, allowed.shape[0], (), device=device)
    return int(allowed[selected].item())


def _grid_xy(grid_id: int, device: str) -> torch.Tensor:
    return torch.tensor(LAYOUT_GRID_POINTS[grid_id], dtype=torch.float32, device=device)


def _jitter_xy(xy: torch.Tensor, jitter: float, device: str) -> torch.Tensor:
    if jitter <= 0.0:
        return xy.clone()
    return xy + math_utils.sample_uniform(-jitter, jitter, (2,), device=device)


def _jittered_grid_xy(grid_id: int, jitter: float, device: str) -> torch.Tensor:
    xy = torch.tensor(LAYOUT_GRID_POINTS[grid_id], dtype=torch.float32, device=device)
    return _jitter_xy(xy, jitter, device)


def _sample_yaw(jitter: float, device: str) -> torch.Tensor:
    if jitter <= 0.0:
        return torch.zeros((), dtype=torch.float32, device=device)
    return math_utils.sample_uniform(-jitter, jitter, (1,), device=device)[0]


def _sample_recovery_offset_xy(device: str) -> tuple[bool, torch.Tensor]:
    ratio = float(np.clip(args_cli.recovery_demo_ratio, 0.0, 1.0))
    enabled = ratio > 0.0 and bool((torch.rand((), device=device) < ratio).item())
    offset_xy = torch.zeros(2, dtype=torch.float32, device=device)
    if not enabled:
        return False, offset_xy
    sigma = max(0.0, args_cli.recovery_offset_sigma)
    max_abs = max(0.0, args_cli.recovery_offset_max)
    if sigma > 0.0 and max_abs > 0.0:
        offset_xy = torch.normal(mean=0.0, std=sigma, size=(2,), device=device)
        offset_xy = torch.clamp(offset_xy, min=-max_abs, max=max_abs)
    return True, offset_xy


def _format_xy(xy: torch.Tensor) -> str:
    return f"({xy[0].item():.3f},{xy[1].item():.3f})"


TASK_TEMPLATES = (
    "Pick the {color} cube and place it in the bin.",
)


def _layout_stratum_name(layout_id: int) -> str:
    return ("red_low_y", "blue_low_y", "red_near", "blue_near")[layout_id % 4]


def _passes_balanced_layout_stratum(layout_id: int, red_xy: torch.Tensor, blue_xy: torch.Tensor) -> bool:
    if args_cli.disable_balanced_layout_strata:
        return True
    margin = args_cli.balanced_strata_margin
    stratum = layout_id % 4
    if stratum == 0:
        return bool((red_xy[1] + margin <= blue_xy[1]).item())
    if stratum == 1:
        return bool((blue_xy[1] + margin <= red_xy[1]).item())
    if stratum == 2:
        return bool((red_xy[0] + margin <= blue_xy[0]).item())
    return bool((blue_xy[0] + margin <= red_xy[0]).item())


class PairedRandomEpisodeScheduler:
    """Samples a fresh layout, then records exactly one successful red/green pair."""

    def __init__(self, env, red_cube, green_cube, box):
        self.env = env
        self.red_cube = red_cube
        self.green_cube = green_cube
        self.box = box
        self.env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
        self.layout_index = 0
        self.color_index = 0
        self.current_failed_attempts = 0
        self.accepted_counts = {"red": 0, "green": 0}
        self.colors = self._choose_pair_order(self.layout_index)
        self.layout = self._sample_layout(self.layout_index)

    def _choose_pair_order(self, layout_id: int) -> list[str]:
        if args_cli.task_sampling == "random":
            if int(torch.randint(0, 2, (), device=self.env.device).item()) == 1:
                return ["green", "red"]
            return ["red", "green"]
        return ["red", "green"] if layout_id % 2 == 0 else ["green", "red"]

    def _sample_layout(self, layout_id: int) -> dict:
        device = self.env.device
        robot = self.env.scene["robot"]
        origin_xy = self.env.scene.env_origins[self.env_ids[0], :2]
        robot_xy = robot.data.root_pos_w[self.env_ids[0], :2]
        reach_min, reach_max = REACH_DISTANCE
        bin_xy = torch.tensor(FIXED_BIN_XY, dtype=torch.float32, device=device)
        bin_w = bin_xy + origin_xy

        for sample_try in range(1, 1001):
            red_grid = _sample_allowed_grid_id(CUBE_ALLOWED_GRID_INDICES, device)
            green_grid = _sample_allowed_grid_id(CUBE_ALLOWED_GRID_INDICES, device)
            red_xy = _jittered_grid_xy(red_grid, args_cli.random_xy_jitter, device)
            green_xy = _jittered_grid_xy(green_grid, args_cli.random_xy_jitter, device)
            red_w = red_xy + origin_xy
            green_w = green_xy + origin_xy
            red_green_dist = torch.linalg.norm(red_w - green_w)
            red_bin_dist = torch.linalg.norm(red_w - bin_w)
            green_bin_dist = torch.linalg.norm(green_w - bin_w)
            reaches = torch.stack(
                [
                    torch.linalg.norm(red_w - robot_xy),
                    torch.linalg.norm(green_w - robot_xy),
                    torch.linalg.norm(bin_w - robot_xy),
                ]
            )
            valid = (
                bool((red_green_dist >= args_cli.min_cube_cube_distance).item())
                and bool((red_bin_dist >= args_cli.min_cube_bin_distance).item())
                and bool((green_bin_dist >= args_cli.min_cube_bin_distance).item())
                and bool(torch.all((reaches >= reach_min) & (reaches <= reach_max)).item())
            )
            if valid:
                prompt_template_id = 0
                if not args_cli.disable_prompt_variation:
                    prompt_template_id = int(torch.randint(0, len(TASK_TEMPLATES), (), device=device).item())
                recovery_enabled, recovery_offset_xy = _sample_recovery_offset_xy(device)
                layout = {
                    "layout_id": layout_id,
                    "red_grid": red_grid,
                    "green_grid": green_grid,
                    "red_xy": red_xy,
                    "green_xy": green_xy,
                    "bin_xy": bin_xy,
                    "red_yaw": _sample_yaw(args_cli.random_yaw_jitter, device),
                    "green_yaw": _sample_yaw(args_cli.random_yaw_jitter, device),
                    "bin_yaw": torch.zeros((), dtype=torch.float32, device=device),
                    "prompt_template_id": prompt_template_id,
                    "recovery_enabled": recovery_enabled,
                    "recovery_offset_xy": recovery_offset_xy,
                    "sample_try": sample_try,
                    "red_green_dist": float(red_green_dist.item()),
                    "red_bin_dist": float(red_bin_dist.item()),
                    "green_bin_dist": float(green_bin_dist.item()),
                }
                print(
                    "[PairedRandomLayout] sampled "
                    f"id={layout_id} pair_order={'/'.join(self.colors)} "
                    f"red_grid={red_grid} red={_format_xy(red_xy)} "
                    f"green_grid={green_grid} green={_format_xy(green_xy)} "
                    f"bin=fixed{_format_xy(bin_xy)} "
                    f"red_green={red_green_dist.item():.3f} "
                    f"red_bin={red_bin_dist.item():.3f} green_bin={green_bin_dist.item():.3f} "
                    f"recovery={recovery_enabled} offset={_format_xy(recovery_offset_xy)} "
                    f"tries={sample_try}"
                )
                return layout
        raise RuntimeError(
            "Failed to sample a random red/green layout. "
            "Relax --min-cube-cube-distance, --min-cube-bin-distance, or cube reach/grid constraints."
        )

    def current_color(self) -> str:
        return self.colors[self.color_index]

    def current_prompt_template_id(self) -> int:
        return int(self.layout["prompt_template_id"])

    def current_recovery_enabled(self) -> bool:
        return bool(self.layout["recovery_enabled"])

    def current_recovery_offset_xy(self) -> torch.Tensor:
        return self.layout["recovery_offset_xy"]

    def current_descriptor(self) -> str:
        return (
            f"layout={self.layout['layout_id']} task={self.current_color()} "
            f"pair_order={'/'.join(self.colors)} pair_step={self.color_index + 1}/2 "
            f"accepted=red:{self.accepted_counts['red']}/green:{self.accepted_counts['green']} "
            f"recovery={self.current_recovery_enabled()} offset={_format_xy(self.current_recovery_offset_xy())}"
        )

    def current_pair_descriptor(self) -> str:
        return f"layout={self.layout['layout_id']} pair_order={'/'.join(self.colors)}"

    def apply_current_layout(self):
        layout = self.layout
        origin = self.env.scene.env_origins[self.env_ids]
        red_pos = torch.zeros((self.env.num_envs, 3), dtype=torch.float32, device=self.env.device)
        green_pos = torch.zeros_like(red_pos)
        bin_pos = torch.zeros_like(red_pos)
        red_pos[:, :2] = layout["red_xy"]
        green_pos[:, :2] = layout["green_xy"]
        bin_pos[:, :2] = layout["bin_xy"]
        red_pos[:, 2] = CUBE_Z
        green_pos[:, 2] = CUBE_Z
        bin_pos[:, 2] = BIN_Z
        red_pos += origin
        green_pos += origin
        bin_pos += origin
        zeros = torch.zeros((self.env.num_envs,), dtype=torch.float32, device=self.env.device)
        red_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["red_yaw"])
        green_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["green_yaw"])
        bin_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["bin_yaw"])
        _write_dynamic_root_pose(self.red_cube, red_pos, red_quat, self.env_ids)
        _write_dynamic_root_pose(self.green_cube, green_pos, green_quat, self.env_ids)
        _write_kinematic_root_pose(self.box, bin_pos, bin_quat, self.env_ids)
        print(
            "[PairedRandomLayout] applied "
            f"{self.current_descriptor()} red={_format_xy(red_pos[0, :2])} "
            f"green={_format_xy(green_pos[0, :2])} bin={_format_xy(bin_pos[0, :2])} "
            f"d_rg={layout['red_green_dist']:.3f} prompt_template={layout['prompt_template_id']}"
        )

    def advance_after_accepted_episode(self):
        self.accepted_counts[self.current_color()] += 1
        self.current_failed_attempts = 0
        self.color_index += 1
        if self.color_index < len(self.colors):
            return
        self.color_index = 0
        self.layout_index += 1
        self.colors = self._choose_pair_order(self.layout_index)
        self.layout = self._sample_layout(self.layout_index)

    def record_failed_attempt(self) -> bool:
        if args_cli.max_failed_attempts_per_layout_task <= 0:
            return False
        self.current_failed_attempts += 1
        print(
            "[LayoutFail] "
            f"{self.current_descriptor()} consecutive_failures="
            f"{self.current_failed_attempts}/{args_cli.max_failed_attempts_per_layout_task}"
        )
        return self.current_failed_attempts >= args_cli.max_failed_attempts_per_layout_task

    def resample_current_layout(self, reason: str):
        print(f"[LayoutResample] layout_id={self.layout['layout_id']} reason={reason}")
        self.current_failed_attempts = 0
        self.color_index = 0
        self.layout_index += 1
        self.colors = self._choose_pair_order(self.layout_index)
        self.layout = self._sample_layout(self.layout_index)


def get_ordered_joint_ids(robot, joint_names: Sequence[str] = ISAAC_SO101_JOINT_NAMES) -> list[int]:
    missing = [joint_name for joint_name in joint_names if joint_name not in robot.joint_names]
    if missing:
        raise ValueError(f"Robot missing joints: {missing}")
    return [robot.joint_names.index(joint_name) for joint_name in joint_names]


def compute_gripper_joint_target(gripper_cmd: torch.Tensor) -> torch.Tensor:
    open_t = torch.full((gripper_cmd.shape[0], 1), JAW_OPEN_POS, dtype=gripper_cmd.dtype, device=gripper_cmd.device)
    close_t = torch.full((gripper_cmd.shape[0], 1), JAW_CLOSE_POS, dtype=gripper_cmd.dtype, device=gripper_cmd.device)
    return torch.where(gripper_cmd.unsqueeze(-1) < 0.0, close_t, open_t)


def isaac_joint_to_corl_motor(joint_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(joint_values, dtype=np.float32).copy()
    if values.shape[-1] != len(ISAAC_SO101_JOINT_NAMES):
        raise ValueError(f"Expected 6 SO101 joints, got shape {values.shape}")
    radian_urdf0 = values.copy()
    motor = values.copy()
    motor[..., :5] = values[..., :5] * CORL_RAD_TO_MOTOR_SCALE + CORL_RAD_TO_MOTOR_BIAS
    motor[..., 5] = np.clip(values[..., 5], 0.0, 1.0) * CORL_GRIPPER_MOTOR_OPEN
    radian_urdf0[..., 5] = (motor[..., 5] - CORL_GRIPPER_RAD_BIAS) / CORL_GRIPPER_RAD_SCALE
    return motor.astype(np.float32, copy=False), radian_urdf0.astype(np.float32, copy=False)


def clamp_joint_targets(robot, joint_ids: Sequence[int], joint_targets: torch.Tensor) -> torch.Tensor:
    limits = robot.data.soft_joint_pos_limits[:, joint_ids, :]
    return torch.maximum(torch.minimum(joint_targets, limits[..., 1]), limits[..., 0])


def target_pose_in_robot_base(robot, raw_actions_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        raw_actions_w[:, :3],
        raw_actions_w[:, 3:7],
    )
    target_quat_b = target_quat_b / torch.clamp(torch.linalg.norm(target_quat_b, dim=-1, keepdim=True), min=1.0e-6)
    return target_pos_b, target_quat_b


def make_joint_goal_action(
    robot,
    ordered_joint_ids: Sequence[int],
    arm_joint_target: torch.Tensor,
    gripper_cmd: torch.Tensor,
    return_limit_saturation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    jaw_target = compute_gripper_joint_target(gripper_cmd)
    joint_action = torch.cat((arm_joint_target, jaw_target), dim=-1)
    if joint_action.shape[-1] != len(ISAAC_SO101_JOINT_NAMES):
        raise RuntimeError(f"Expected joint action shape (*,6), got {tuple(joint_action.shape)}")
    clamped = clamp_joint_targets(robot, ordered_joint_ids, joint_action)
    if return_limit_saturation:
        saturated = torch.any(torch.abs(joint_action - clamped) > JOINT_LIMIT_SATURATION_TOL, dim=-1)
        return clamped, saturated
    return clamped


def write_robot_probe_joint_state(robot, ordered_joint_ids: Sequence[int], joint_targets: torch.Tensor) -> None:
    joint_pos = robot.data.joint_pos.clone()
    joint_vel = torch.zeros_like(robot.data.joint_vel)
    joint_pos[:, ordered_joint_ids] = joint_targets
    robot.write_joint_state_to_sim(joint_pos, joint_vel)


def solve_moveit_joint_goal(
    env: ManagerBasedEnv,
    robot,
    generator: SO101DiffIKGoalGenerator,
    ordered_joint_ids: Sequence[int],
    raw_actions_w: torch.Tensor,
    current_actions: torch.Tensor,
    log: bool = True,
    return_ik_error: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, float]:
    saved_joint_pos = robot.data.joint_pos.clone()
    saved_joint_vel = robot.data.joint_vel.clone()
    target_pos_w = raw_actions_w[:, :3]
    target_pos_b, target_quat_b = target_pose_in_robot_base(robot, raw_actions_w)
    target_pose_b = torch.cat((target_pos_b, target_quat_b), dim=-1)
    working_target = current_actions.detach().clone()
    final_arm_target = working_target[:, : len(ARM_JOINT_NAMES)].clone()
    final_saturated = torch.zeros(raw_actions_w.shape[0], dtype=torch.bool, device=raw_actions_w.device)

    try:
        generator.reset()
        for _ in range(args_cli.ik_steps):
            raw_arm_target = generator.compute(target_pose_b)
            working_target[:, : len(ARM_JOINT_NAMES)] = raw_arm_target
            clamped_target = clamp_joint_targets(robot, ordered_joint_ids, working_target)
            final_saturated = torch.any(torch.abs(clamped_target - working_target) > JOINT_LIMIT_SATURATION_TOL, dim=-1)
            working_target = clamped_target
            write_robot_probe_joint_state(robot, ordered_joint_ids, working_target)
            env.sim.forward()
            env.scene.update(dt=0.0)
            final_arm_target = working_target[:, : len(ARM_JOINT_NAMES)].clone()
            if generator.position_error(target_pos_w) < args_cli.ik_pos_tolerance:
                break
            if not simulation_app.is_running():
                break

        goal_action, jaw_saturated = make_joint_goal_action(
            robot, ordered_joint_ids, final_arm_target, raw_actions_w[:, -1], return_limit_saturation=True
        )
        final_saturated |= jaw_saturated
        error = generator.position_error(target_pos_w)
        if log:
            print(
                f"[IK] robot: ee_position_error={error:.4f} m, "
                f"arm_goal={[round(value, 4) for value in final_arm_target[0].detach().cpu().tolist()]}"
            )
        if return_ik_error:
            return goal_action, final_saturated, error
        return goal_action, final_saturated
    finally:
        robot.write_joint_state_to_sim(saved_joint_pos, saved_joint_vel)
        env.sim.forward()
        env.scene.update(dt=0.0)


LAYOUT_PRECHECK_COMMAND_STEPS = (0, 30, 40, 50, 100, 150)


def precheck_current_layout_reachable(
    env: ManagerBasedEnv,
    robot,
    generator: SO101DiffIKGoalGenerator,
    ordered_joint_ids: Sequence[int],
    choice_sm: TwoCubeChoiceStateMachine,
    red_cube,
    blue_cube,
    box,
    home_joint_target: torch.Tensor,
) -> tuple[bool, str]:
    if args_cli.disable_layout_reachability_precheck:
        return True, "disabled"

    command_steps = (
        LAYOUT_PRECHECK_COMMAND_STEPS
        if bool(choice_sm.recovery_enabled[0].item())
        else (0, 50, 100, 150)
    )
    for color, cube in (("red", red_cube), ("green", blue_cube)):
        probe_joint_target = home_joint_target.detach().clone()
        for command_step in command_steps:
            raw_action_w, _ = choice_sm.compute_for_command_step(
                command_step,
                get_root_pos_w(cube),
                get_root_quat_w(cube),
                get_root_pos_w(box),
            )
            goal_action, saturated, error = solve_moveit_joint_goal(
                env,
                robot,
                generator,
                ordered_joint_ids,
                raw_action_w,
                probe_joint_target,
                log=False,
                return_ik_error=True,
            )
            saturated_flag = bool(torch.any(saturated).item())
            if error > args_cli.layout_precheck_pos_tolerance:
                return (
                    False,
                    f"{color}:step={command_step}:ik_error={error:.4f}>"
                    f"{args_cli.layout_precheck_pos_tolerance:.4f}:saturated={saturated_flag}",
                )
            if args_cli.layout_precheck_reject_saturation and saturated_flag:
                return False, f"{color}:step={command_step}:joint_limit_saturation"
            probe_joint_target = goal_action.detach().clone()
    return True, "ok"


class BridgeClient(Node):
    def __init__(self) -> None:
        super().__init__(
            "so101_two_cube_choice_moveit_client",
            parameter_overrides=[Parameter(name="use_sim_time", value=args_cli.use_sim_time)],
            automatically_declare_parameters_from_overrides=True,
        )
        self._trajectory_queue: queue.Queue[JointTrajectory] = queue.Queue(maxsize=1)
        self._last_status = ""
        self._status_lock = threading.Lock()
        self.joint_goal_pub = self.create_publisher(Float64MultiArray, args_cli.joint_goal_topic, 10)
        self.joint_state_pub = self.create_publisher(JointState, args_cli.joint_state_topic, 10)
        self.mirror_joint_state_pub = None
        if args_cli.mirror_joint_state_topic:
            self.mirror_joint_state_pub = self.create_publisher(JointState, args_cli.mirror_joint_state_topic, 10)
        self.create_subscription(
            JointTrajectory,
            args_cli.planned_trajectory_topic,
            self._on_trajectory,
            qos_profile=moveit_qos,
        )
        self.create_subscription(String, args_cli.plan_status_topic, self._on_status, qos_profile=moveit_qos)

    @property
    def last_status(self) -> str:
        with self._status_lock:
            return self._last_status

    def clear_trajectory_queue(self) -> None:
        while True:
            try:
                self._trajectory_queue.get_nowait()
            except queue.Empty:
                break

    def publish_joint_goal(self, start_positions: Sequence[float], goal_positions: Sequence[float]) -> None:
        self.clear_trajectory_queue()
        msg = Float64MultiArray()
        msg.data = [float(value) for value in [*start_positions, *goal_positions]]
        self.joint_goal_pub.publish(msg)

    def take_trajectory(self) -> JointTrajectory | None:
        try:
            return self._trajectory_queue.get_nowait()
        except queue.Empty:
            return None

    def publish_joint_state(self, joint_names: Sequence[str], joint_positions: Sequence[float]) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(joint_names)
        msg.position = [float(value) for value in joint_positions]
        self.joint_state_pub.publish(msg)
        if self.mirror_joint_state_pub is not None:
            self.mirror_joint_state_pub.publish(msg)

    def _on_trajectory(self, msg: JointTrajectory) -> None:
        self.clear_trajectory_queue()
        self._trajectory_queue.put_nowait(msg)

    def _on_status(self, msg: String) -> None:
        with self._status_lock:
            self._last_status = msg.data
        print(f"[MoveIt bridge] {msg.data}")


class MoveItArmTrajectoryFollower:
    def __init__(self, name: str, device: str):
        self.name = name
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.path: torch.Tensor | None = None
        self.path_index = 0
        self.last_goal_arm: torch.Tensor | None = None
        self.jaw_target: torch.Tensor | None = None
        self.jaw_ramp_start: torch.Tensor | None = None
        self.jaw_ramp_steps = 0
        self.jaw_ramp_index = 0

    @property
    def is_active(self) -> bool:
        return self.path is not None and self.path_index < self.path.shape[0]

    def set_hold_jaw(
        self,
        jaw_target: torch.Tensor,
        ramp_steps: int = 0,
        current_jaw: torch.Tensor | None = None,
    ) -> None:
        self.jaw_target = jaw_target.detach().clone()
        if ramp_steps > 0:
            if current_jaw is None:
                current_jaw = self.jaw_target
            self.jaw_ramp_start = current_jaw.detach().clone()
            self.jaw_ramp_steps = max(1, int(ramp_steps))
            self.jaw_ramp_index = 0
        else:
            self.jaw_ramp_start = None
            self.jaw_ramp_steps = 0
            self.jaw_ramp_index = 0

    def set_trajectory(self, path: torch.Tensor, jaw_target: torch.Tensor) -> None:
        self.path = path.to(device=self.device)
        self.path_index = 0
        self.last_goal_arm = self.path[-1:].detach().clone()
        self.jaw_target = jaw_target.detach().clone()
        self.jaw_ramp_start = None
        self.jaw_ramp_steps = 0
        self.jaw_ramp_index = 0
        print(f"[MoveIt] {self.name}: loaded {self.path.shape[0]} control targets")

    def step(self, current_action: torch.Tensor) -> torch.Tensor:
        next_action = current_action.clone()
        if self.path is not None and self.path_index < self.path.shape[0]:
            next_action[:, : len(ARM_JOINT_NAMES)] = self.path[self.path_index].unsqueeze(0)
            self.path_index += 1
            if self.path_index >= self.path.shape[0]:
                self.path = None
        if self.jaw_target is not None:
            if self.jaw_ramp_start is not None and self.jaw_ramp_index < self.jaw_ramp_steps:
                alpha = float(self.jaw_ramp_index + 1) / float(self.jaw_ramp_steps)
                next_action[:, len(ARM_JOINT_NAMES) :] = (
                    self.jaw_ramp_start + alpha * (self.jaw_target - self.jaw_ramp_start)
                )
                self.jaw_ramp_index += 1
                if self.jaw_ramp_index >= self.jaw_ramp_steps:
                    self.jaw_ramp_start = None
            else:
                next_action[:, len(ARM_JOINT_NAMES) :] = self.jaw_target
        return next_action


def ros_spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def duration_to_sec(duration) -> float:
    return float(duration.sec) + float(duration.nanosec) * 1e-9


def publish_moveit_joint_state(ros_node: BridgeClient, joint_action: torch.Tensor) -> None:
    ros_node.publish_joint_state(ISAAC_SO101_JOINT_NAMES, joint_action[0].detach().cpu().tolist())


def trajectory_to_arm_path(
    trajectory: JointTrajectory,
    current_arm_target: torch.Tensor,
    control_dt: float,
    device: str,
    fallback_steps: int,
    time_scale: float,
    max_control_steps: int,
) -> torch.Tensor:
    missing = [joint_name for joint_name in ARM_JOINT_NAMES if joint_name not in trajectory.joint_names]
    if missing:
        raise RuntimeError(f"MoveIt trajectory missing expected SO101 joints: {missing}")

    name_to_arm_id = {name: index for index, name in enumerate(ARM_JOINT_NAMES)}
    current = current_arm_target.detach().clone().to(device=device)
    previous_time = 0.0
    segment_steps: list[int] = []
    scaled_duration = 0.0
    for point in trajectory.points:
        point_time = duration_to_sec(point.time_from_start) * time_scale
        if point_time > previous_time:
            steps = max(1, int(round((point_time - previous_time) / control_dt)))
        else:
            steps = max(1, int(round(fallback_steps * time_scale)))
        segment_steps.append(steps)
        previous_time = point_time
        scaled_duration = max(scaled_duration, point_time)

    dense_step_count = sum(segment_steps)
    if max_control_steps > 0 and dense_step_count > max_control_steps:
        effective_cap = max(max_control_steps, len(segment_steps))
        compression = effective_cap / float(dense_step_count)
        segment_steps = [max(1, int(round(steps * compression))) for steps in segment_steps]
        while sum(segment_steps) > effective_cap:
            largest_idx = max(range(len(segment_steps)), key=segment_steps.__getitem__)
            if segment_steps[largest_idx] <= 1:
                break
            segment_steps[largest_idx] -= 1
        print(
            f"[MoveIt] trajectory dense target capped: original={dense_step_count}, "
            f"capped={sum(segment_steps)}, duration={scaled_duration:.3f}s"
        )

    path: list[torch.Tensor] = []
    for point, steps in zip(trajectory.points, segment_steps):
        next_target = current.clone()
        for joint_name, position in zip(trajectory.joint_names, point.positions):
            arm_id = name_to_arm_id.get(joint_name)
            if arm_id is not None:
                next_target[:, arm_id] = float(position)
        start = current.clone()
        for step_idx in range(steps):
            alpha = float(step_idx + 1) / float(steps)
            path.append(start + alpha * (next_target - start))
        current = next_target

    if not path:
        raise RuntimeError("MoveIt trajectory contained no executable points.")
    return torch.cat(path, dim=0)


def request_moveit_plan(
    ros_node: BridgeClient,
    current_action: torch.Tensor,
    goal_action: torch.Tensor,
) -> JointTrajectory:
    start_positions = current_action[0, : len(ARM_JOINT_NAMES)].detach().cpu().tolist()
    goal_positions = goal_action[0, : len(ARM_JOINT_NAMES)].detach().cpu().tolist()
    print(
        f"[Plan] robot: start={[round(value, 4) for value in start_positions]}, "
        f"goal={[round(value, 4) for value in goal_positions]}"
    )
    publish_moveit_joint_state(ros_node, current_action)
    ros_node.publish_joint_goal(start_positions, goal_positions)
    deadline = time.monotonic() + args_cli.plan_timeout
    while simulation_app.is_running() and time.monotonic() < deadline:
        trajectory = ros_node.take_trajectory()
        if trajectory is not None:
            if not trajectory.points:
                raise RuntimeError("Received empty MoveIt trajectory.")
            print(f"[Plan] robot: received trajectory with {len(trajectory.points)} points")
            return trajectory
        time.sleep(0.02)
    raise TimeoutError(f"Timed out waiting for MoveIt bridge trajectory; last_status={ros_node.last_status!r}")


def maybe_start_moveit_plan(
    ros_node: BridgeClient,
    follower: MoveItArmTrajectoryFollower,
    command_step: int,
    plan_due: bool,
    current_action: torch.Tensor,
    goal_action: torch.Tensor,
    control_dt: float,
) -> bool:
    follower.set_hold_jaw(goal_action[:, len(ARM_JOINT_NAMES) :])
    if command_step not in MOVEIT_COMMAND_STEPS or not plan_due:
        return False
    current_delta = torch.max(
        torch.abs(goal_action[:, : len(ARM_JOINT_NAMES)] - current_action[:, : len(ARM_JOINT_NAMES)])
    )
    if float(current_delta.item()) <= args_cli.moveit_goal_tolerance:
        return False
    trajectory = request_moveit_plan(ros_node, current_action, goal_action)
    arm_path = trajectory_to_arm_path(
        trajectory,
        current_action[:, : len(ARM_JOINT_NAMES)],
        control_dt,
        current_action.device,
        args_cli.trajectory_point_steps,
        args_cli.trajectory_time_scale,
        args_cli.max_trajectory_control_steps,
    )
    follower.set_trajectory(arm_path, goal_action[:, len(ARM_JOINT_NAMES) :])
    return True


def moveit_joint_goal_changed(goal_action: torch.Tensor, previous_goal: torch.Tensor | None) -> bool:
    if previous_goal is None:
        return True
    joint_delta = torch.max(
        torch.abs(goal_action[:, : len(ARM_JOINT_NAMES)] - previous_goal[:, : len(ARM_JOINT_NAMES)])
    )
    return float(joint_delta.item()) > args_cli.moveit_goal_tolerance


def create_lerobot_dataset(dataset_dir: str, vcodec: str = "libsvtav1", streaming_encoding: bool = True):
    if not LEROBOT_AVAILABLE:
        return None

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
            "fps": DATASET_FPS,
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
            "fps": DATASET_FPS,
        },
        "observation.state.radian_urdf0": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
            "fps": DATASET_FPS,
        },
        "action.radian_urdf0": {
            "dtype": "float32",
            "shape": (6,),
            "names": LEROBOT_FEATURE_NAMES,
            "fps": DATASET_FPS,
        },
    }
    video_keys = ["observation.images.gripper", "observation.images.top"]
    for key in video_keys:
        features[key] = {
            "dtype": "video",
            "shape": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": CAMERA_HEIGHT,
                "video.width": CAMERA_WIDTH,
                "video.codec": vcodec,
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": DATASET_FPS,
                "video.channels": 3,
                "has_audio": False,
            },
        }

    kwargs = {
        "repo_id": "so101_two_cube_choice",
        "root": dataset_dir,
        "fps": DATASET_FPS,
        "features": features,
    }
    import inspect

    sig = inspect.signature(LeRobotDataset.create)
    if "vcodec" in sig.parameters:
        kwargs["vcodec"] = vcodec
    if "streaming_encoding" in sig.parameters:
        kwargs["streaming_encoding"] = streaming_encoding
    print(f"[LeRobot] Creating dataset with kwargs: {list(kwargs.keys())}")
    return LeRobotDataset.create(**kwargs)


def camera_rgb_to_uint8(camera_data: torch.Tensor, env_idx: int = 0) -> np.ndarray:
    rgb_frame = camera_data[env_idx].detach().cpu().numpy().copy()
    if rgb_frame.shape[-1] > 3:
        rgb_frame = rgb_frame[..., :3]
    if rgb_frame.dtype != np.uint8:
        if rgb_frame.max() > 1.0:
            rgb_frame = rgb_frame / 255.0
        rgb_frame = np.clip(rgb_frame * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb_frame).copy()


def build_lerobot_frame(
    robot,
    ordered_joint_ids: Sequence[int],
    gripper_cam_data: torch.Tensor,
    top_cam_data: torch.Tensor | None = None,
    action: torch.Tensor | np.ndarray | None = None,
    task: str = "Pick the red cube and place it in the bin.",
    env_idx: int = 0,
) -> dict:
    state_isaac = robot.data.joint_pos[env_idx, ordered_joint_ids].detach().cpu().numpy().astype(np.float32, copy=True)
    state_motor, state_radian_urdf0 = isaac_joint_to_corl_motor(state_isaac)
    frame = {
        "observation.state": state_motor,
        "observation.state.radian_urdf0": state_radian_urdf0,
        "observation.images.gripper": camera_rgb_to_uint8(gripper_cam_data, env_idx),
        "task": task,
    }
    if top_cam_data is not None:
        frame["observation.images.top"] = camera_rgb_to_uint8(top_cam_data, env_idx)
    if action is not None:
        if isinstance(action, torch.Tensor):
            action = action[env_idx].detach().cpu().numpy()
        action_motor, action_radian_urdf0 = isaac_joint_to_corl_motor(np.asarray(action, dtype=np.float32))
        frame["action"] = action_motor.copy()
        frame["action.radian_urdf0"] = action_radian_urdf0.copy()
    return frame


def validate_episode_frames(episode_frames: Sequence[dict]) -> list[dict]:
    completed = []
    for i, frame in enumerate(episode_frames):
        if "action" not in frame:
            raise KeyError(f"Frame {i} missing 'action'.")
        completed.append(dict(frame))
    return completed


def get_record_interval(control_dt: float) -> tuple[int, float]:
    control_hz = 1.0 / control_dt
    record_interval = int(round(control_hz / DATASET_FPS))
    if record_interval <= 0:
        raise ValueError(f"Invalid record interval {record_interval} from control_hz={control_hz:.3f}")
    if abs(control_hz - record_interval * DATASET_FPS) > 1e-3:
        raise ValueError(f"Control rate {control_hz:.3f} Hz is not an integer multiple of {DATASET_FPS} Hz.")
    if record_interval != EXPECTED_RECORD_INTERVAL:
        print(
            f"[Timing] WARNING: expected {EXPECTED_CONTROL_HZ}/{DATASET_FPS}={EXPECTED_RECORD_INTERVAL}, "
            f"got control_hz={control_hz:.3f}, interval={record_interval}."
        )
    return record_interval, control_hz


def add_top_camera_to_scene_cfg(scene_cfg):
    scene_cfg.camera_top = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraTop",
        update_period=0.0,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            projection_type="pinhole",
            f_stop=1000.0,
            focal_length=TOP_CAMERA_FOCAL_LENGTH,
            focus_distance=TOP_CAMERA_POS[2],
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=TOP_CAMERA_POS,
            rot=euler_angles_to_quat(np.array(TOP_CAMERA_ROT_EULER_DEG), degrees=True),
            convention="opengl",
        ),
    )


def select_target_color(episode_index: int) -> str:
    if args_cli.task_sampling == "random":
        return "red" if int(torch.randint(0, 2, ()).item()) == 0 else "green"
    return "red" if episode_index % 2 == 0 else "green"


def task_string_for_color(color: str, template_id: int = 0) -> str:
    return TASK_TEMPLATES[template_id % len(TASK_TEMPLATES)].format(color=color)


def main():
    if args_cli.num_episodes > 0 and args_cli.num_episodes % 2 != 0:
        raise ValueError(
            "Paired-random data collection requires an even --num_episodes value "
            "so every saved layout has both red and green episodes."
        )

    env_cfg = SO101TwoCubeChoiceEnvCfg()
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.use_fabric = not args_cli.disable_fabric
    # DLSS/TAA reuse previous frames and can leave reset-time ghosts in recorded camera videos.
    env_cfg.sim.render.antialiasing_mode = "FXAA"
    env_cfg.sim.render.enable_dlssg = False
    env_cfg.sim.render.enable_dl_denoiser = False
    if args_cli.trajectory_time_scale <= 0.0:
        raise ValueError("--trajectory-time-scale must be greater than 0.0.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
    if args_cli.dataset_dir is not None:
        env_cfg.num_rerenders_on_reset = max(env_cfg.num_rerenders_on_reset, 20)
    env_cfg.scene.blue_cube.spawn.visual_material = PreviewSurfaceCfg(diffuse_color=(0.02, 0.65, 0.08))

    control_dt = env_cfg.sim.dt * env_cfg.decimation
    record_interval, control_hz = get_record_interval(control_dt)
    add_top_camera_to_scene_cfg(env_cfg.scene)

    env = ManagerBasedEnv(cfg=env_cfg)
    env.reset()
    if env.num_envs != 1:
        raise RuntimeError("MoveIt two-cube choice script currently supports exactly one IsaacLab environment.")

    ros_node = None
    if ROS_AVAILABLE:
        print("[ROS] initializing rclpy node")
        rclpy.init()
        ros_node = BridgeClient()
        spin_thread = threading.Thread(target=ros_spin, args=(ros_node,), daemon=True)
        spin_thread.start()
        print("[ROS] spin thread started")
    else:
        raise RuntimeError(
            "ROS2/rclpy is required for this MoveIt script. Arm planning is disabled without it, so the robot "
            "would stay at home while only the gripper phases run. Run with ROS_DISTRO=humble, "
            "RMW_IMPLEMENTATION=rmw_fastrtps_cpp, and the Isaac Sim ROS2 bridge LD_LIBRARY_PATH exported."
        )

    choice_sm = TwoCubeChoiceStateMachine(num_envs=env.num_envs, device=env.device)

    robot = env.scene["robot"]
    red_cube = env.scene["red_cube"]
    blue_cube = env.scene["blue_cube"]
    box = env.scene["box"]
    gripper_cam = env.scene["camera_ego"]
    top_camera = env.scene["camera_top"]
    layout_scheduler = PairedRandomEpisodeScheduler(env, red_cube, blue_cube, box)
    layout_scheduler.apply_current_layout()

    ee_idx = robot.body_names.index("gripper")
    ordered_jids = get_ordered_joint_ids(robot)
    goal_generator = SO101DiffIKGoalGenerator(robot=robot, num_envs=env.num_envs, device=env.device)
    follower = MoveItArmTrajectoryFollower("robot", env.device)

    lerobot_dataset = None
    if args_cli.dataset_dir is not None and LEROBOT_AVAILABLE:
        print(f"[LeRobot] Creating dataset at: {args_cli.dataset_dir}")
        lerobot_dataset = create_lerobot_dataset(
            dataset_dir=args_cli.dataset_dir,
            vcodec=args_cli.vcodec,
            streaming_encoding=args_cli.streaming_encoding,
        )
        print("[LeRobot] Dataset created successfully")
    elif args_cli.dataset_dir is not None and not LEROBOT_AVAILABLE:
        print("[LeRobot] WARNING: LeRobot not installed. Data collection disabled.")

    actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), dtype=torch.float32, device=env.device)
    home_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
    current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
    actions[:] = current_joint_target

    is_recording = lerobot_dataset is not None
    saved_episode_count = 0
    attempted_episode_count = 0
    discarded_episode_count = 0
    episode_control_step = 0
    total_control_step = 0
    pending_episode_save = False
    force_policy_update = True
    phase_command_active = False
    phase_hold_counter = 0
    last_moveit_pose = None
    episode_record_frames = [[] for _ in range(env.num_envs)]
    bad_episode = [False for _ in range(env.num_envs)]
    bad_episode_reason = ["" for _ in range(env.num_envs)]
    pending_pair_episodes: dict[str, dict] = {}
    pending_pair_descriptor = ""
    last_phase = -1
    last_record_command_step = -1
    target_color = layout_scheduler.current_color()
    task_instruction = task_string_for_color(target_color, layout_scheduler.current_prompt_template_id())
    wrong_initial_pos_w = get_root_pos_w(blue_cube if target_color == "red" else red_cube)

    def configure_current_recovery(reason: str) -> None:
        choice_sm.configure_recovery(
            layout_scheduler.current_recovery_enabled(),
            layout_scheduler.current_recovery_offset_xy(),
        )
        print(
            "[Recovery] "
            f"reason={reason} enabled={layout_scheduler.current_recovery_enabled()} "
            f"offset={_format_xy(layout_scheduler.current_recovery_offset_xy())} "
            f"pregrasp_h={args_cli.recovery_pregrasp_height:.3f} "
            f"recenter_h={args_cli.recovery_recenter_height:.3f}"
        )

    def target_reached() -> bool:
        if args_cli.num_episodes <= 0:
            return False
        if is_recording:
            return saved_episode_count >= args_cli.num_episodes
        return attempted_episode_count >= args_cli.num_episodes

    def current_target_cube():
        return red_cube if target_color == "red" else blue_cube

    def current_wrong_cube():
        return blue_cube if target_color == "red" else red_cube

    def ensure_current_layout_reachable(reason: str):
        if args_cli.disable_layout_reachability_precheck:
            return
        for precheck_try in range(1, args_cli.layout_precheck_resample_tries + 1):
            ok, message = precheck_current_layout_reachable(
                env,
                robot,
                goal_generator,
                ordered_jids,
                choice_sm,
                red_cube,
                blue_cube,
                box,
                home_joint_target,
            )
            if ok:
                print(
                    "[LayoutPrecheck] accepted "
                    f"{layout_scheduler.current_descriptor()} reason={reason} tries={precheck_try}"
                )
                return
            print(
                "[LayoutPrecheck] rejected "
                f"{layout_scheduler.current_descriptor()} reason={reason} detail={message}"
            )
            discard_pending_pair(f"precheck_failed:{message}")
            layout_scheduler.resample_current_layout(f"precheck_failed:{message}")
            layout_scheduler.apply_current_layout()
            configure_current_recovery("precheck_resample")
        raise RuntimeError(
            "Failed to find a reachable random layout after "
            f"{args_cli.layout_precheck_resample_tries} precheck resamples."
        )

    def compute_episode_success() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_pos_w = get_root_pos_w(current_target_cube())
        wrong_pos_w = get_root_pos_w(current_wrong_cube())
        box_pos_w = get_root_pos_w(box)
        success_distance = torch.linalg.norm(target_pos_w[:, :2] - box_pos_w[:, :2], dim=-1)
        wrong_motion = torch.linalg.norm(wrong_pos_w[:, :2] - wrong_initial_pos_w[:, :2], dim=-1)
        success_mask = (success_distance < SUCCESS_THRESHOLD) & (wrong_motion < WRONG_CUBE_MOTION_THRESHOLD)
        return success_mask, success_distance, wrong_motion

    def warmup_after_reset(reason: str) -> None:
        if not is_recording or RESET_RENDER_WARMUP_STEPS <= 0:
            return
        original_render_interval = env.cfg.sim.render_interval
        try:
            env.cfg.sim.render_interval = 10**9
            for _ in range(RESET_RENDER_WARMUP_STEPS):
                actions[:] = current_joint_target
                _, _ = env.step(actions)
        finally:
            env.cfg.sim.render_interval = original_render_interval
        for _ in range(RESET_RENDER_WARMUP_RERENDERS):
            env.sim.render()
        print(
            f"[Warmup] reset render buffers settled for {RESET_RENDER_WARMUP_STEPS} no-render steps "
            f"+ {RESET_RENDER_WARMUP_RERENDERS} renders ({reason})"
        )

    def discard_pending_pair(drop_reason: str):
        nonlocal discarded_episode_count, pending_pair_episodes, pending_pair_descriptor
        if pending_pair_episodes:
            discarded_episode_count += len(pending_pair_episodes)
            print(
                f"[PairDiscard] {pending_pair_descriptor or layout_scheduler.current_pair_descriptor()} "
                f"reason={drop_reason} buffered_tasks={sorted(pending_pair_episodes.keys())}"
            )
        pending_pair_episodes = {}
        pending_pair_descriptor = ""

    def finish_episode_batch(
        reason: str,
        success_mask: torch.Tensor,
        ctrl_steps: int,
        success_distance: torch.Tensor | None = None,
        wrong_motion: torch.Tensor | None = None,
    ) -> tuple[int, int]:
        nonlocal attempted_episode_count, saved_episode_count, discarded_episode_count
        nonlocal episode_record_frames, bad_episode, bad_episode_reason
        nonlocal pending_pair_episodes, pending_pair_descriptor

        success_vals = success_mask.detach().cpu().tolist()
        distance_vals = success_distance.detach().cpu().tolist() if success_distance is not None else [None]
        wrong_vals = wrong_motion.detach().cpu().tolist() if wrong_motion is not None else [None]
        accepted_this_batch = 0
        saved_this_batch = 0

        def flush_pending_pair() -> int:
            nonlocal saved_episode_count, pending_pair_episodes, pending_pair_descriptor
            if lerobot_dataset is None:
                return 0
            if set(pending_pair_episodes.keys()) != {"red", "green"}:
                return 0
            flushed = 0
            try:
                for color in ("red", "green"):
                    episode = pending_pair_episodes[color]
                    for frame in episode["frames"]:
                        lerobot_dataset.add_frame(frame)
                    lerobot_dataset.save_episode()
                    saved_episode_count += 1
                    flushed += 1
                    print(
                        f"[Episode {saved_episode_count}] Saved paired "
                        f"(task={color}, attempt={episode['attempt']}, reason={episode['reason']}, "
                        f"{episode['descriptor']}, distance_xy={episode['distance_msg']}, "
                        f"wrong_motion={episode['wrong_msg']}, frames={episode['frame_count']}, "
                        f"ctrl_steps={episode['ctrl_steps']})"
                    )
            except Exception as e:
                if hasattr(lerobot_dataset, "clear_episode_buffer"):
                    lerobot_dataset.clear_episode_buffer()
                raise RuntimeError(f"paired_save_failed:{e}") from e
            finally:
                if flushed == 2:
                    print(f"[PairSaved] {pending_pair_descriptor} episodes=2")
                    pending_pair_episodes = {}
                    pending_pair_descriptor = ""
            return flushed

        for env_idx in range(env.num_envs):
            attempted_episode_count += 1
            success = bool(success_vals[env_idx])
            distance_xy = distance_vals[env_idx]
            wrong_xy = wrong_vals[env_idx]
            distance_msg = "n/a" if distance_xy is None else f"{distance_xy:.4f}"
            wrong_msg = "n/a" if wrong_xy is None else f"{wrong_xy:.4f}"
            frame_count = len(episode_record_frames[env_idx])
            should_save = frame_count > 0 and not bad_episode[env_idx] and success
            skip_reason = ""
            if frame_count <= 0:
                skip_reason = "no_frames"
            elif bad_episode[env_idx]:
                skip_reason = f"bad_episode:{bad_episode_reason[env_idx] or 'unknown'}"
            elif not success:
                skip_reason = (
                    f"success_false:distance_xy={distance_msg},wrong_motion={wrong_msg},"
                    f"threshold={SUCCESS_THRESHOLD:.4f}"
                )
            elif target_reached():
                skip_reason = "target_count_reached"

            if lerobot_dataset is not None and should_save and not target_reached():
                try:
                    frames = validate_episode_frames(episode_record_frames[env_idx])
                    current_pair = layout_scheduler.current_pair_descriptor()
                    if pending_pair_descriptor and pending_pair_descriptor != current_pair:
                        discard_pending_pair(f"pair_changed:{current_pair}")
                    pending_pair_descriptor = current_pair
                    pending_pair_episodes[target_color] = {
                        "frames": frames,
                        "attempt": attempted_episode_count,
                        "reason": reason,
                        "descriptor": layout_scheduler.current_descriptor(),
                        "distance_msg": distance_msg,
                        "wrong_msg": wrong_msg,
                        "frame_count": frame_count,
                        "ctrl_steps": ctrl_steps,
                    }
                    accepted_this_batch += 1
                    print(
                        f"[PairBuffer] accepted "
                        f"(env={env_idx}, attempt={attempted_episode_count}, task={target_color}, reason={reason}, "
                        f"{layout_scheduler.current_descriptor()}, "
                        f"distance_xy={distance_msg}, wrong_motion={wrong_msg}, frames={frame_count}, "
                        f"ctrl_steps={ctrl_steps}, buffered={sorted(pending_pair_episodes.keys())})"
                    )
                    saved_this_batch += flush_pending_pair()
                except Exception as e:
                    bad_episode[env_idx] = True
                    bad_episode_reason[env_idx] = f"save_failed:{e}"
                    if hasattr(lerobot_dataset, "clear_episode_buffer"):
                        lerobot_dataset.clear_episode_buffer()
                    discard_pending_pair(f"save_failed:{e}")
                    print(f"[WARN] env={env_idx} pair save failed; discarding pair: {e}")
            else:
                if not should_save:
                    discarded_episode_count += 1
                label = "Attempt" if is_recording else "Episode attempt"
                print(
                    f"[{label} {attempted_episode_count}] Discarded "
                    f"(env={env_idx}, task={target_color}, reason={reason}, skip={skip_reason or 'not_saved'}, "
                    f"{layout_scheduler.current_descriptor()}, "
                    f"success={success}, distance_xy={distance_msg}, wrong_motion={wrong_msg}, "
                    f"frames={frame_count}, saved={saved_episode_count}/{args_cli.num_episodes})"
                )
        print(
            f"[Batch] attempts={attempted_episode_count}, saved={saved_episode_count}, "
            f"discarded={discarded_episode_count}, accepted_this_batch={accepted_this_batch}, "
            f"saved_this_batch={saved_this_batch}, pending_pair={sorted(pending_pair_episodes.keys())}"
        )
        episode_record_frames = [[] for _ in range(env.num_envs)]
        bad_episode = [False for _ in range(env.num_envs)]
        bad_episode_reason = ["" for _ in range(env.num_envs)]
        return accepted_this_batch, saved_this_batch

    def reset_episode_state():
        nonlocal home_joint_target, current_joint_target, last_moveit_pose
        nonlocal episode_control_step, pending_episode_save, force_policy_update
        nonlocal phase_command_active, phase_hold_counter
        nonlocal episode_record_frames, bad_episode, bad_episode_reason, last_phase, last_record_command_step
        nonlocal target_color, task_instruction, wrong_initial_pos_w

        env.reset()
        layout_scheduler.apply_current_layout()
        configure_current_recovery("episode_reset")
        ensure_current_layout_reachable("episode_reset")
        choice_sm.reset_idx()
        goal_generator.reset()
        follower.reset()
        home_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
        current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
        actions[:] = current_joint_target
        warmup_after_reset("episode_reset")
        home_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
        current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
        actions[:] = current_joint_target
        target_color = layout_scheduler.current_color()
        task_instruction = task_string_for_color(target_color, layout_scheduler.current_prompt_template_id())
        wrong_initial_pos_w = get_root_pos_w(current_wrong_cube())
        print(f"[Task] {task_instruction} ({layout_scheduler.current_descriptor()})")
        last_moveit_pose = None
        episode_record_frames = [[] for _ in range(env.num_envs)]
        bad_episode = [False for _ in range(env.num_envs)]
        bad_episode_reason = ["" for _ in range(env.num_envs)]
        episode_control_step = 0
        pending_episode_save = False
        force_policy_update = True
        phase_command_active = False
        phase_hold_counter = 0
        last_phase = -1
        last_record_command_step = -1

    configure_current_recovery("initial")
    ensure_current_layout_reachable("initial")
    warmup_after_reset("initial")
    home_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
    current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
    actions[:] = current_joint_target
    target_color = layout_scheduler.current_color()
    task_instruction = task_string_for_color(target_color, layout_scheduler.current_prompt_template_id())
    wrong_initial_pos_w = get_root_pos_w(current_wrong_cube())

    show_markers = not is_recording
    ee_marker = goal_marker = None
    if show_markers:
        frame_marker_cfg = FRAME_MARKER_CFG.copy()
        frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))
        goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))

    print(f"\n{'=' * 60}")
    print("Paired-Random Motor-Space SO101 Red/Green Choice State Machine")
    print(f"{'=' * 60}")
    print(f"Environments: {env.num_envs}")
    print(f"Device: {env.device}")
    print(f"Control rate: {control_hz:.1f} Hz")
    print(f"Dataset rate: {DATASET_FPS} Hz (record_interval={record_interval})")
    print(f"Action space: {env.action_manager.total_action_dim}D")
    print(f"Joint order: {ISAAC_SO101_JOINT_NAMES}")
    print(f"Pair order policy: {args_cli.task_sampling}")
    print("Grasp orientation: vertical")
    print("Prompt templates: fixed single red/green instruction")
    print(
        "Recovery demos: "
        f"ratio={np.clip(args_cli.recovery_demo_ratio, 0.0, 1.0):.2f}, "
        f"sigma={args_cli.recovery_offset_sigma:.3f} m, "
        f"max={args_cli.recovery_offset_max:.3f} m, "
        f"pregrasp_h={args_cli.recovery_pregrasp_height:.3f} m, "
        f"recenter_h={args_cli.recovery_recenter_height:.3f} m"
    )
    print(f"Fixed bin XY: ({FIXED_BIN_XY[0]:.3f},{FIXED_BIN_XY[1]:.3f}) m")
    print(f"Random XY jitter: {args_cli.random_xy_jitter:.3f} m")
    print(f"Random yaw jitter: {args_cli.random_yaw_jitter:.3f} rad")
    print(f"Min red/green distance: {args_cli.min_cube_cube_distance:.3f} m")
    print(f"Min cube/bin distance: {args_cli.min_cube_bin_distance:.3f} m")
    print("Pairing: one successful red episode + one successful green episode per sampled layout")
    print(
        "Layout precheck: "
        f"{'OFF' if args_cli.disable_layout_reachability_precheck else 'ON'} "
        f"(pos_tol={args_cli.layout_precheck_pos_tolerance:.3f} m, "
        f"reject_saturation={args_cli.layout_precheck_reject_saturation})"
    )
    print(f"Max failed attempts/layout-task: {args_cli.max_failed_attempts_per_layout_task}")
    print("Dataset joint convention: CoRL-style motor-space with *.radian_urdf0 side channels")
    print(f"Current task: {task_instruction} ({layout_scheduler.current_descriptor()})")
    print(f"MoveIt trajectory time scale: {args_cli.trajectory_time_scale:.3f}")
    print(f"Recording: {'YES' if is_recording else 'NO'}")
    print(f"Markers: {'ON' if show_markers else 'OFF'}")
    if is_recording:
        print(f"Dataset: {args_cli.dataset_dir}")
        print(f"Max episodes: {args_cli.num_episodes}")
        print(f"Video codec: {args_cli.vcodec}")
    print(f"{'=' * 60}\n")

    loop_exit_reason = "not_entered"
    try:
        while True:
            if not simulation_app.is_running():
                loop_exit_reason = "simulation_app_not_running"
                print(
                    "[DIAG] main loop exit: simulation_app.is_running() returned False "
                    f"(attempts={attempted_episode_count}, episode_control_step={episode_control_step}, "
                    f"total_control_step={total_control_step}, pending_episode_save={pending_episode_save})",
                    flush=True,
                )
                break
            with torch.inference_mode():
                if target_reached():
                    count = saved_episode_count if is_recording else attempted_episode_count
                    label = "Saved" if is_recording else "Completed"
                    loop_exit_reason = "target_reached"
                    print(f"\n[Done] {label} {count} episodes. Exiting.")
                    break

                if pending_episode_save and episode_control_step % record_interval == 0:
                    success_mask, success_distance, wrong_motion = compute_episode_success()
                    accepted_this_batch, saved_this_batch = finish_episode_batch(
                        "state_machine_cycle", success_mask, episode_control_step, success_distance, wrong_motion
                    )
                    accepted_episode = accepted_this_batch > 0 if is_recording else bool(torch.any(success_mask).item())
                    if accepted_episode:
                        layout_scheduler.advance_after_accepted_episode()
                    elif layout_scheduler.record_failed_attempt():
                        discard_pending_pair("max_failed_attempts")
                        layout_scheduler.resample_current_layout("max_failed_attempts")
                    if target_reached():
                        episode_control_step = 0
                        pending_episode_save = False
                        continue
                    reset_episode_state()
                    continue

                ee_pos_w = robot.data.body_pos_w[:, ee_idx, :].clone()
                target_cube_pos_w = get_root_pos_w(current_target_cube())
                target_cube_quat_w = get_root_quat_w(current_target_cube())
                box_pos_w = get_root_pos_w(box)

                should_record = False
                cam_data = top_data = None
                is_record_tick = episode_control_step % record_interval == 0
                waiting_for_moveit = args_cli.wait_for_moveit_trajectories and follower.is_active
                policy_update_due = force_policy_update and not waiting_for_moveit
                if force_policy_update and waiting_for_moveit and total_control_step % 100 == 0:
                    print("[MoveIt] holding phase until active trajectory completes")

                if policy_update_due:
                    raw_action_w, step_at_command = choice_sm.compute(target_cube_pos_w, target_cube_quat_w, box_pos_w)
                    command_step = int(step_at_command[0].item())
                    last_record_command_step = command_step
                    current_phase = phase_from_step(command_step)
                    command_is_record_step = RECORD_START_STEP <= command_step < RECORD_END_STEP

                    action = make_joint_goal_action(
                        robot,
                        ordered_jids,
                        current_joint_target[:, : len(ARM_JOINT_NAMES)],
                        raw_action_w[:, -1],
                    )
                    saturated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                    planned = False
                    arm_plan_step = ROS_AVAILABLE and command_step in MOVEIT_COMMAND_STEPS
                    if arm_plan_step and command_step == 250:
                        action = home_joint_target.detach().clone()
                        action[:, len(ARM_JOINT_NAMES) :] = compute_gripper_joint_target(raw_action_w[:, -1])
                        print("[MoveIt] robot step250 uses saved IsaacLab home joint goal")
                    elif arm_plan_step:
                        action, saturated = solve_moveit_joint_goal(
                            env, robot, goal_generator, ordered_jids, raw_action_w, current_joint_target
                        )

                    gripper_ramp_steps = GRIPPER_RAMP_STEPS if command_step in GRIPPER_ONLY_COMMAND_STEPS else 0
                    follower.set_hold_jaw(
                        action[:, len(ARM_JOINT_NAMES) :],
                        ramp_steps=gripper_ramp_steps,
                        current_jaw=current_joint_target[:, len(ARM_JOINT_NAMES) :],
                    )
                    if gripper_ramp_steps > 0:
                        print(f"[Gripper] ramp step={command_step} duration={gripper_ramp_steps} control steps")

                    if command_is_record_step and arm_plan_step and bool(torch.any(saturated).item()):
                        print(
                            f"[WARN] joint limit saturation at step={command_step}; "
                            "keeping episode for success/save evaluation"
                        )

                    if arm_plan_step:
                        plan_due = moveit_joint_goal_changed(action, last_moveit_pose)
                        planned = maybe_start_moveit_plan(
                            ros_node, follower, command_step, plan_due, current_joint_target, action, control_dt
                        )
                        if plan_due:
                            last_moveit_pose = action.detach().clone()

                    force_policy_update = False
                    if current_phase != last_phase:
                        tgt = choice_sm.des_ee_pos[0].cpu().numpy()
                        target_cube_yaw = math_utils.yaw_quat(target_cube_quat_w)[0]
                        yaw_rad = 2.0 * torch.atan2(target_cube_yaw[3], target_cube_yaw[0])
                        print(
                            f" STATE->{PHASE_NAMES[current_phase]} "
                            f"step={command_step} task={target_color} "
                            f"ee=({tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f}) "
                            f"target_yaw={yaw_rad.item():.3f} planned={planned}"
                        )
                        last_phase = current_phase
                    phase_command_active = True
                    phase_hold_counter = 0

                should_record = (
                    is_recording
                    and lerobot_dataset is not None
                    and is_record_tick
                    and RECORD_START_STEP <= last_record_command_step < RECORD_END_STEP
                )
                if should_record:
                    try:
                        env.sim.render()
                        cam_data = gripper_cam.data.output["rgb"]
                        top_data = top_camera.data.output["rgb"] if top_camera is not None else None
                    except Exception as e:
                        print(f"[ERROR] Camera capture failed: {e}")

                current_joint_target = clamp_joint_targets(robot, ordered_jids, follower.step(current_joint_target))
                actions[:] = current_joint_target

                if should_record and cam_data is not None:
                    for idx in range(env.num_envs):
                        if bad_episode[idx]:
                            continue
                        try:
                            episode_record_frames[idx].append(
                                build_lerobot_frame(
                                    robot,
                                    ordered_jids,
                                    cam_data,
                                    top_data,
                                    action=actions,
                                    task=task_instruction,
                                    env_idx=idx,
                                )
                            )
                            fc = len(episode_record_frames[idx])
                            if fc % 100 == 0:
                                print(f"[LeRobot] env={idx} buffered {fc} frames")
                        except Exception as e:
                            bad_episode[idx] = True
                            bad_episode_reason[idx] = f"buffer_failed:{e}"
                            episode_record_frames[idx] = []
                            print(f"[ERROR] env={idx} buffer failed; discarding: {e}")
                elif should_record:
                    for idx in range(env.num_envs):
                        if not bad_episode[idx]:
                            bad_episode[idx] = True
                            bad_episode_reason[idx] = "camera_data_missing"
                            episode_record_frames[idx] = []
                    print("[ERROR] Camera data missing; discarding batch")

                _, _ = env.step(actions)
                total_control_step += 1
                episode_control_step += 1

                if phase_command_active:
                    if follower.is_active:
                        phase_hold_counter = 0
                    else:
                        phase_hold_counter += 1
                        command_step = choice_sm.current_command_step()
                        hold_steps = PHASE_HOLD_STEPS[choice_sm.phase_index]
                        if phase_hold_counter >= hold_steps:
                            if choice_sm.is_final_phase():
                                pending_episode_save = True
                                phase_command_active = False
                            else:
                                choice_sm.advance()
                                force_policy_update = True
                                phase_command_active = False
                                phase_hold_counter = 0
                                last_record_command_step = choice_sm.current_command_step()
                                if command_step in GRIPPER_ONLY_COMMAND_STEPS:
                                    print(f"[Phase] gripper hold complete at step={command_step}")

                if total_control_step % 100 == 0 or total_control_step <= 3:
                    red_pos = get_root_pos_w(red_cube)[0].cpu().numpy()
                    green_pos = get_root_pos_w(blue_cube)[0].cpu().numpy()
                    jaw = robot.data.joint_pos[:, ordered_jids[-1]][0].item()
                    ee = ee_pos_w[0].cpu().numpy()
                    print(
                        f" step={total_control_step} "
                        f"ee=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) "
                        f"red=({red_pos[0]:.3f},{red_pos[1]:.3f},{red_pos[2]:.3f}) "
                        f"green=({green_pos[0]:.3f},{green_pos[1]:.3f},{green_pos[2]:.3f}) "
                        f"jaw={jaw:.3f}"
                    )

                if show_markers:
                    ee_quat_w = robot.data.body_quat_w[:, ee_idx, :].clone()
                    ee_marker.visualize(robot.data.body_pos_w[:, ee_idx, :].clone(), ee_quat_w)
                    goal_marker.visualize(choice_sm.des_ee_pos, choice_sm.des_ee_quat)
    except KeyboardInterrupt:
        loop_exit_reason = "keyboard_interrupt"
        print("\n[Interrupted] Finalizing current episode buffer...")
    except SystemExit as e:
        loop_exit_reason = f"system_exit:{e.code}"
        print(f"\n[DIAG] SystemExit caught in main loop: code={e.code}", flush=True)
    finally:
        try:
            app_running_now = simulation_app.is_running()
        except Exception as e:
            app_running_now = f"error:{e}"
        print(
            "[DIAG] entering finally "
            f"(reason={loop_exit_reason}, app_running={app_running_now}, "
            f"attempts={attempted_episode_count}, saved={saved_episode_count}, "
            f"discarded={discarded_episode_count}, episode_control_step={episode_control_step}, "
            f"total_control_step={total_control_step}, pending_episode_save={pending_episode_save}, "
            f"signals={_DIAG_RECEIVED_SIGNALS})",
            flush=True,
        )
        if lerobot_dataset is not None:
            print("[LeRobot] Finalizing dataset...")
            try:
                if episode_control_step > 0:
                    success_mask, success_distance, wrong_motion = compute_episode_success()
                    finish_episode_batch(
                        "interrupted_or_shutdown", success_mask, episode_control_step, success_distance, wrong_motion
                    )
                discard_pending_pair("finalize_incomplete_pair")
            except Exception as e:
                print(f"[WARN] Failed to save final episode: {e}")
            try:
                lerobot_dataset.finalize()
                print("[LeRobot] Dataset finalized successfully")
            except Exception as e:
                print(f"[WARN] Failed to finalize dataset: {e}")
        if ros_node is not None:
            ros_node.destroy_node()
        if ROS_AVAILABLE and rclpy.ok():
            rclpy.shutdown()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
