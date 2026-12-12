# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paired single SO101 red/green two-cube choice inference with a fine-tuned RLDX-1.1 inference server.

Copy of pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py with only the policy I/O swapped, so the
paired protocol, layouts, metrics and logs stay comparable with the GR00T-N1.5 baseline.

RLDX differences (GENERAL_EMBODIMENT fine-tune, scripts/rldx/so101_two_cube_config.py):

* request is {"observation": {"video": {...}, "state": {...}, "language": {...}}}, response is [action, info].
* video: 4 frames per camera at 10 Hz step offsets [-6, -4, -2, 0] (video_length 4, stride 2), shape (1, 4, H, W, 3).
  The history is filled once per policy tick (10 Hz); at episode start it is padded with the first frame.
* state: (1, 1, D) per key; action: (1, 16, D) per key, absolute CoRL motor space.

Original GR00T notes follow.

The policy observes the single SO101 joint state, gripper camera, top camera, and task string.
It observes and outputs 6D CoRL-style motor-space values in Isaac joint order:
Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw.

The IsaacLab environment still runs in its native joint convention, so this script converts:

* IsaacLab arm radians + normalized Jaw -> CoRL-style motor-space for policy input.
* CoRL-style motor-space policy output -> IsaacLab arm radians + normalized Jaw for env.step().

Unlike the plain inference script, this file evaluates each sampled layout twice:
once with the red-cube prompt and once with the green-cube prompt. This is the
paired prompt-swap evaluation needed to measure same-scene task following.

The GR00T model runs outside IsaacSim as a ZMQ inference server. This keeps the
IsaacSim Python 3.11 environment separate from GR00T's Python/CUDA dependency stack.
"""

import argparse
import io
import json
import os
import signal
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
    description="Run paired RLDX-1.1 inference for single SO101 two-cube choice pick-and-place."
)
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric USD I/O.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments. Only 1 is supported.")
parser.add_argument(
    "--num_episodes",
    type=int,
    default=10,
    help="Number of attempted inference episodes. 0 = infinite.",
)
parser.add_argument("--policy-host", type=str, default="localhost", help="RLDX ZMQ server host.")
parser.add_argument("--policy-port", type=int, default=5557, help="RLDX ZMQ server port.")
parser.add_argument("--policy-timeout-ms", type=int, default=30000, help="GR00T ZMQ request timeout in milliseconds.")
parser.add_argument("--api-token", type=str, default=None, help="Optional GR00T server API token.")
parser.add_argument("--policy-fps", type=int, default=10, help="Policy action rate used by the dataset.")
parser.add_argument(
    "--n-action-steps",
    type=int,
    default=16,
    help="How many predicted GR00T chunk actions to consume before querying the model again.",
)
parser.add_argument("--max_episode_steps", type=int, default=2500, help="Maximum control steps per episode.")
parser.add_argument(
    "--success-threshold",
    type=float,
    default=0.05,
    help="Target cube-bin XY success threshold in meters.",
)
parser.add_argument(
    "--success-hold-steps",
    type=int,
    default=60,
    help=(
        "End an episode after target success is held for this many control steps. "
        "0 disables early success termination."
    ),
)
parser.add_argument(
    "--wrong-cube-motion-threshold",
    type=float,
    default=0.06,
    help="Diagnostic threshold for non-target cube XY motion in meters.",
)
parser.add_argument(
    "--task-sampling",
    choices=("alternate", "random", "red", "green"),
    default="alternate",
    help=(
        "'alternate' and 'random' run paired red/green prompt-swap evaluation per layout. "
        "'red' and 'green' run only that target color."
    ),
)
parser.add_argument(
    "--target-successes",
    type=int,
    default=0,
    help="Stop after this many successful episodes. 0 uses --num_episodes attempt count.",
)
parser.add_argument(
    "--progress-log-interval",
    type=int,
    default=120,
    help="Control-step interval for inference progress logs. 0 disables periodic logs.",
)
parser.add_argument(
    "--layout-mode",
    choices=("training", "close", "offgrid"),
    default="training",
    help=(
        "'training' matches the dataset layout sampler. 'close' keeps training grid cells but places the cubes "
        "closer than the training minimum separation. 'offgrid' samples cube XY outside the jittered training cells."
    ),
)
parser.add_argument(
    "--close-min-dist",
    type=float,
    default=0.045,
    help="Minimum red/green center distance for --layout-mode close (cube size is 0.03 m).",
)
parser.add_argument(
    "--match-dataset-render",
    action="store_true",
    default=False,
    help="Use the dataset collector render settings (FXAA, no DLSS-G, no DL denoiser) instead of the DLSS default.",
)
parser.add_argument(
    "--layout-seed",
    type=int,
    default=None,
    help="Seed torch RNG before layout sampling so A/B runs see the same layouts. Default keeps it unseeded.",
)
parser.add_argument(
    "--snapshot-out",
    type=str,
    default=None,
    help=(
        "Save pre-grasp snapshots (sim state + the GR00T action chunk) to this .npz for residual RL. A snapshot is "
        "taken at a regular chunk query when the jaw is open, the TCP is over a cube, and the new chunk commands a "
        "jaw close. It re-arms after each jaw close/reopen."
    ),
)
parser.add_argument("--snapshot-trigger-dist", type=float, default=0.10, help="Max TCP height above cube center [m].")
parser.add_argument("--snapshot-trigger-xy", type=float, default=0.07, help="Max TCP-to-cube XY distance [m].")
parser.add_argument("--snapshot-max-per-episode", type=int, default=4, help="Maximum snapshots per episode.")
parser.add_argument(
    "--residual-mode",
    choices=("off", "zero", "scripted", "policy"),
    default="off",
    help=(
        "Grasp-window control on top of GR00T, triggered like --snapshot-out. 'zero' runs the window with no residual "
        "(control), 'scripted' lowers the gripper by --residual-scripted-dz, 'policy' uses --residual-policy."
    ),
)
parser.add_argument("--residual-policy", type=str, default=None, help="TorchScript residual policy (exported .pt).")
parser.add_argument("--residual-scripted-dz", type=float, default=-0.01, help="Gripper z offset for 'scripted' [m].")
parser.add_argument(
    "--video-dir", type=str, default=None, help="Save one MP4 per episode (side view with a wrist-camera inset)."
)
parser.add_argument("--video-label", type=str, default="", help="Caption drawn on the recorded video frames.")
parser.add_argument("--video-fps", type=int, default=30, help="Recorded video frame rate.")
parser.add_argument("--debug-actions", action="store_true", default=False, help="Print first policy actions.")
parser.add_argument(
    "--image-scale", type=float, default=1.0, help="Resize camera frames before sending (training used 480x640)."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import msgpack
import numpy as np
import torch
import isaaclab.utils.math as math_utils
from isaacsim.core.utils.rotations import euler_angles_to_quat

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import ManagerBasedEnv
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import PreviewSurfaceCfg

try:
    import zmq

    ZMQ_AVAILABLE = True
except ImportError as exc:
    zmq = None
    ZMQ_AVAILABLE = False
    print(f"[ERROR] pyzmq is not available in this Python environment: {exc}")

from bimanual_config.so101_two_cube_choice_env_cfg import SO101TwoCubeChoiceEnvCfg

import collections

import cv2

# RLDX video history: offsets in policy ticks (10 Hz), from experiment_cfg/conf.yaml video delta_indices.
RLDX_VIDEO_OFFSETS = (-6, -4, -2, 0)
RLDX_LANGUAGE_KEY = "annotation.human.task_description"


CAMERA_HEIGHT = 480
CAMERA_WIDTH = 640
EXPECTED_CONTROL_HZ = 120
ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
ISAAC_SO101_JOINT_NAMES = [*ARM_JOINT_NAMES, "Jaw"]
JOINT_LIMIT_SATURATION_TOL = 1.0e-3

# Recovered from CoRL2026-CSI/Isaaclab-so101_11task_baseCaP_3300epi_10fps by fitting:
#     motor = scale * radian_urdf0 + bias
# The gripper in our IsaacLab env is normalized as 0.0 closed, 1.0 open; the converted dataset maps it to 0..30.
CORL_RAD_TO_MOTOR_SCALE = np.asarray(
    [62.38264564, 55.26906717, 58.96867011, 56.29521991, 31.83876176],
    dtype=np.float32,
)
CORL_RAD_TO_MOTOR_BIAS = np.asarray(
    [-2.583732054, 0.3815176007, 10.26684756, 4.663212439, 0.02442002364],
    dtype=np.float32,
)
CORL_GRIPPER_MOTOR_OPEN = 30.0

TOP_CAMERA_POS = (0.50, 0.00, 0.72)
TOP_CAMERA_FOCAL_LENGTH = 20.0
TOP_CAMERA_ROT_EULER_DEG = (28.0, 0.0, 90.0)
FIXED_BIN_XY = (0.28, 0.02)
FIXED_BIN_Z = 0.0
CUBE_Z = 0.015
LAYOUT_GRID_XS = (0.17, 0.1975, 0.225, 0.2525, 0.28)
LAYOUT_GRID_YS = (-0.13, -0.08, -0.03, 0.02, 0.07)
LAYOUT_GRID_POINTS = tuple((x, y) for x in LAYOUT_GRID_XS for y in LAYOUT_GRID_YS)
CUBE_ALLOWED_GRID_INDICES = tuple(
    idx for idx, (x, y) in enumerate(LAYOUT_GRID_POINTS) if not (x >= 0.2525 and y <= -0.13)
)
RANDOM_XY_JITTER = 0.012
RANDOM_YAW_JITTER = 0.0
REACH_DISTANCE = (0.16, 0.37)
MIN_CUBE_CUBE_DISTANCE = 0.09
MIN_CUBE_BIN_DISTANCE = 0.10
MAX_LAYOUT_SAMPLE_TRIES = 1000
OFFGRID_X_RANGE = (LAYOUT_GRID_XS[0], LAYOUT_GRID_XS[-1])
OFFGRID_Y_RANGE = (LAYOUT_GRID_YS[0], LAYOUT_GRID_YS[-1])
# TCP in the "gripper" body frame; same value as TCP_OFFSET_FROM_GRIPPER in so101_two_cube_choice_rl_env_cfg.py.
TCP_OFFSET_IN_GRIPPER = (0.0, -0.01, -0.105)


def get_ordered_joint_ids(robot, joint_names: Sequence[str] = ISAAC_SO101_JOINT_NAMES) -> list[int]:
    missing = [joint_name for joint_name in joint_names if joint_name not in robot.joint_names]
    if missing:
        raise ValueError(f"Robot missing joints: {missing}")
    return [robot.joint_names.index(joint_name) for joint_name in joint_names]


def clamp_joint_targets(
    robot, joint_ids: Sequence[int], joint_targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    limits = robot.data.soft_joint_pos_limits[:, joint_ids, :]
    clamped = torch.maximum(torch.minimum(joint_targets, limits[..., 1]), limits[..., 0])
    saturated = torch.any(torch.abs(joint_targets - clamped) > JOINT_LIMIT_SATURATION_TOL, dim=-1)
    return clamped, saturated


def isaac_joint_to_corl_motor(joint_values: np.ndarray) -> np.ndarray:
    """Convert IsaacLab arm radians + normalized Jaw to CoRL-style motor-space values."""
    values = np.asarray(joint_values, dtype=np.float32)
    if values.shape[-1] != len(ISAAC_SO101_JOINT_NAMES):
        raise ValueError(f"Expected SO101 joint shape (..., 6), got {values.shape}")
    motor = values.copy()
    motor[..., :5] = values[..., :5] * CORL_RAD_TO_MOTOR_SCALE + CORL_RAD_TO_MOTOR_BIAS
    motor[..., 5] = np.clip(values[..., 5], 0.0, 1.0) * CORL_GRIPPER_MOTOR_OPEN
    return motor.astype(np.float32, copy=False)


def corl_motor_to_isaac_joint(action_motor: torch.Tensor) -> torch.Tensor:
    """Convert CoRL-style motor-space actions to IsaacLab arm radians + normalized Jaw."""
    if action_motor.shape[-1] != len(ISAAC_SO101_JOINT_NAMES):
        raise ValueError(f"Expected SO101 action shape (..., 6), got {tuple(action_motor.shape)}")
    scale = torch.as_tensor(CORL_RAD_TO_MOTOR_SCALE, dtype=action_motor.dtype, device=action_motor.device)
    bias = torch.as_tensor(CORL_RAD_TO_MOTOR_BIAS, dtype=action_motor.dtype, device=action_motor.device)
    joint_target = action_motor.clone()
    joint_target[..., :5] = (action_motor[..., :5] - bias) / scale
    joint_target[..., 5] = torch.clamp(action_motor[..., 5] / CORL_GRIPPER_MOTOR_OPEN, 0.0, 1.0)
    return joint_target


def get_root_pos_w(asset) -> torch.Tensor:
    if hasattr(asset, "data") and hasattr(asset.data, "root_pos_w"):
        return asset.data.root_pos_w[:, :3].clone()
    pos, _ = asset.get_world_poses()
    return pos[:, :3].clone()


def _sample_allowed_grid_id(allowed_grid_indices: Sequence[int], device: str) -> int:
    allowed = torch.tensor(allowed_grid_indices, dtype=torch.long, device=device)
    selected = torch.randint(0, allowed.shape[0], (), device=device)
    return int(allowed[selected].item())


def _jittered_grid_xy(grid_id: int, jitter: float, device: str) -> torch.Tensor:
    xy = torch.tensor(LAYOUT_GRID_POINTS[grid_id], dtype=torch.float32, device=device)
    if jitter <= 0.0:
        return xy
    return xy + math_utils.sample_uniform(-jitter, jitter, (2,), device=device)


def _sample_yaw(jitter: float, device: str) -> torch.Tensor:
    if jitter <= 0.0:
        return torch.zeros((), dtype=torch.float32, device=device)
    return math_utils.sample_uniform(-jitter, jitter, (1,), device=device)[0]


def _format_xy(xy: torch.Tensor) -> str:
    return f"({xy[0].item():.3f},{xy[1].item():.3f})"


def _write_dynamic_root_pose(asset, positions: torch.Tensor, orientations: torch.Tensor, env_ids: torch.Tensor) -> None:
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    zero_velocity = torch.zeros((len(env_ids), 6), dtype=positions.dtype, device=positions.device)
    asset.write_root_velocity_to_sim(zero_velocity, env_ids=env_ids)


def _write_kinematic_root_pose(asset, positions: torch.Tensor, orientations: torch.Tensor, env_ids: torch.Tensor) -> None:
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)


def _sample_offgrid_xy(device: str) -> torch.Tensor:
    """Uniform XY in the grid bounding box, rejecting the jittered training cells and the excluded corner."""
    grid = torch.tensor(LAYOUT_GRID_POINTS, dtype=torch.float32, device=device)
    lo = torch.tensor((OFFGRID_X_RANGE[0], OFFGRID_Y_RANGE[0]), dtype=torch.float32, device=device)
    hi = torch.tensor((OFFGRID_X_RANGE[1], OFFGRID_Y_RANGE[1]), dtype=torch.float32, device=device)
    for _ in range(MAX_LAYOUT_SAMPLE_TRIES):
        xy = lo + (hi - lo) * torch.rand(2, device=device)
        in_training_cell = torch.any(torch.all((grid - xy).abs() <= RANDOM_XY_JITTER, dim=-1))
        in_excluded_corner = (
            xy[0] >= LAYOUT_GRID_XS[3] - RANDOM_XY_JITTER and xy[1] <= LAYOUT_GRID_YS[0] + RANDOM_XY_JITTER
        )
        if not bool(in_training_cell) and not bool(in_excluded_corner):
            return xy
    raise RuntimeError("Failed to sample an off-grid cube position.")


def sample_training_layout(env: ManagerBasedEnv, layout_mode: str = "training") -> dict:
    device = env.device
    robot = env.scene["robot"]
    env_id = torch.tensor(0, dtype=torch.long, device=device)
    origin_xy = env.scene.env_origins[env_id, :2]
    robot_xy = robot.data.root_pos_w[env_id, :2]
    reach_min, reach_max = REACH_DISTANCE
    bin_xy = torch.tensor(FIXED_BIN_XY, dtype=torch.float32, device=device)
    bin_w = bin_xy + origin_xy

    for sample_try in range(1, MAX_LAYOUT_SAMPLE_TRIES + 1):
        if layout_mode == "offgrid":
            red_grid = green_grid = -1
            red_xy = _sample_offgrid_xy(device)
            green_xy = _sample_offgrid_xy(device)
        else:
            red_grid = _sample_allowed_grid_id(CUBE_ALLOWED_GRID_INDICES, device)
            green_grid = _sample_allowed_grid_id(CUBE_ALLOWED_GRID_INDICES, device)
            red_xy = _jittered_grid_xy(red_grid, RANDOM_XY_JITTER, device)
            green_xy = _jittered_grid_xy(green_grid, RANDOM_XY_JITTER, device)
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
        if layout_mode == "close":
            separation_ok = args_cli.close_min_dist <= red_green_dist.item() < MIN_CUBE_CUBE_DISTANCE
        else:
            separation_ok = bool((red_green_dist >= MIN_CUBE_CUBE_DISTANCE).item())
        valid = (
            separation_ok
            and bool((red_bin_dist >= MIN_CUBE_BIN_DISTANCE).item())
            and bool((green_bin_dist >= MIN_CUBE_BIN_DISTANCE).item())
            and bool(torch.all((reaches >= reach_min) & (reaches <= reach_max)).item())
        )
        if valid:
            return {
                "red_grid": red_grid,
                "green_grid": green_grid,
                "red_xy": red_xy,
                "green_xy": green_xy,
                "bin_xy": bin_xy,
                "red_yaw": _sample_yaw(RANDOM_YAW_JITTER, device),
                "green_yaw": _sample_yaw(RANDOM_YAW_JITTER, device),
                "bin_yaw": torch.zeros((), dtype=torch.float32, device=device),
                "sample_try": sample_try,
                "red_green_dist": float(red_green_dist.item()),
                "red_bin_dist": float(red_bin_dist.item()),
                "green_bin_dist": float(green_bin_dist.item()),
            }
    raise RuntimeError("Failed to sample an inference layout matching the training layout constraints.")


def apply_training_layout(env: ManagerBasedEnv, red_cube, green_cube, box, layout: dict) -> None:
    env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    origin = env.scene.env_origins[env_ids]
    red_pos = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
    green_pos = torch.zeros_like(red_pos)
    bin_pos = torch.zeros_like(red_pos)
    red_pos[:, :2] = layout["red_xy"]
    green_pos[:, :2] = layout["green_xy"]
    bin_pos[:, :2] = layout["bin_xy"]
    red_pos[:, 2] = CUBE_Z
    green_pos[:, 2] = CUBE_Z
    bin_pos[:, 2] = FIXED_BIN_Z
    red_pos += origin
    green_pos += origin
    bin_pos += origin
    zeros = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
    red_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["red_yaw"])
    green_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["green_yaw"])
    bin_quat = math_utils.quat_from_euler_xyz(zeros, zeros, zeros + layout["bin_yaw"])
    _write_dynamic_root_pose(red_cube, red_pos, red_quat, env_ids)
    _write_dynamic_root_pose(green_cube, green_pos, green_quat, env_ids)
    _write_kinematic_root_pose(box, bin_pos, bin_quat, env_ids)
    print(
        "[Layout] applied "
        f"red_grid={layout['red_grid']} red={_format_xy(red_pos[0, :2])} "
        f"green_grid={layout['green_grid']} green={_format_xy(green_pos[0, :2])} "
        f"bin=fixed{_format_xy(bin_pos[0, :2])} "
        f"red_green={layout['red_green_dist']:.3f} "
        f"red_bin={layout['red_bin_dist']:.3f} green_bin={layout['green_bin_dist']:.3f} "
        f"tries={layout['sample_try']} mode={args_cli.layout_mode}",
        flush=True,
    )


def compute_xy_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(a[:, :2] - b[:, :2], dim=-1)


def compute_point_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(a[:, :3] - b[:, :3], dim=-1)


def format_xyz(pos_w: torch.Tensor) -> str:
    values = pos_w[0].detach().cpu().tolist()
    return f"({values[0]:.3f},{values[1]:.3f},{values[2]:.3f})"


def camera_rgb_to_uint8(camera_data: torch.Tensor, env_idx: int = 0) -> np.ndarray:
    rgb_frame = camera_data[env_idx].detach().cpu().numpy().copy()
    if rgb_frame.shape[-1] > 3:
        rgb_frame = rgb_frame[..., :3]
    if rgb_frame.dtype != np.uint8:
        if rgb_frame.max() > 1.0:
            rgb_frame = rgb_frame / 255.0
        rgb_frame = np.clip(rgb_frame * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb_frame).copy()


class Gr00tMsgSerializer:
    @staticmethod
    def to_bytes(data: dict) -> bytes:
        return msgpack.packb(data, default=Gr00tMsgSerializer.encode_custom_classes, use_bin_type=True)

    @staticmethod
    def from_bytes(data: bytes) -> dict:
        return msgpack.unpackb(data, object_hook=Gr00tMsgSerializer.decode_custom_classes, raw=False)

    @staticmethod
    def decode_custom_classes(obj):
        if "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        # The GR00T get_modality_config endpoint returns ModalityConfig custom classes. This script only needs
        # get_action, but keep unknown custom-class payloads JSON-compatible for debug printing.
        if "__ModalityConfig_class__" in obj:
            return json.loads(obj["as_json"])
        return obj

    @staticmethod
    def encode_custom_classes(obj):
        if isinstance(obj, np.ndarray):
            output = io.BytesIO()
            np.save(output, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": output.getvalue()}
        return obj


class Gr00tZmqClient:
    def __init__(self, host: str, port: int, timeout_ms: int, api_token: str | None = None):
        if not ZMQ_AVAILABLE:
            raise RuntimeError(
                "pyzmq is required for the GR00T ZMQ client. Install pyzmq in the isaacsim environment "
                "or restart the GR00T server with --http-server and add an HTTP client path."
            )
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.connect(f"tcp://{host}:{port}")

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()

    def _call_endpoint(self, endpoint: str, data: dict | None = None, requires_input: bool = True) -> dict:
        request = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token
        try:
            self.socket.send(Gr00tMsgSerializer.to_bytes(request))
            response = Gr00tMsgSerializer.from_bytes(self.socket.recv())
        except zmq.error.Again as exc:
            raise TimeoutError(
                f"Timed out calling GR00T endpoint={endpoint!r} at {self.host}:{self.port} "
                f"after {self.timeout_ms} ms."
            ) from exc
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"RLDX server error: {response['error']}")
        return response

    def ping(self) -> bool:
        response = self._call_endpoint("ping", requires_input=False)
        return response.get("status") == "ok"

    def get_action(self, observation: dict) -> dict:
        response = self._call_endpoint("get_action", {"observation": observation})
        # RLDX returns [action_dict, info_dict].
        if isinstance(response, (list, tuple)):
            return response[0]
        return response


def get_record_interval(control_dt: float, policy_fps: int) -> tuple[int, float]:
    control_hz = 1.0 / control_dt
    record_interval = int(round(control_hz / policy_fps))
    if record_interval <= 0:
        raise ValueError(f"Invalid policy interval {record_interval} from control_hz={control_hz:.3f}")
    if abs(control_hz - record_interval * policy_fps) > 1e-3:
        raise ValueError(f"Control rate {control_hz:.3f} Hz is not an integer multiple of policy_fps={policy_fps}.")
    if abs(control_hz - EXPECTED_CONTROL_HZ) > 1e-3:
        print(f"[Timing] WARNING: expected control_hz={EXPECTED_CONTROL_HZ}, got {control_hz:.3f}")
    return record_interval, control_hz


def add_top_camera_to_scene_cfg(scene_cfg) -> None:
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


# Side view for --video-dir recordings, in the env frame [m].
VIDEO_CAMERA_EYE = (0.50, -0.36, 0.30)
VIDEO_CAMERA_TARGET = (0.15, 0.0, 0.06)


def look_at_quat_opengl(eye: Sequence[float], target: Sequence[float]) -> tuple[float, float, float, float]:
    """(w, x, y, z) of an OpenGL camera (looks along -Z, +Y up) at eye looking at target, world +Z up."""
    eye_v, target_v = np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)
    z_axis = eye_v - target_v
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross([0.0, 0.0, 1.0], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = torch.tensor(np.stack([x_axis, y_axis, z_axis], axis=1), dtype=torch.float32)
    return tuple(float(v) for v in math_utils.quat_from_matrix(rot))


def add_video_camera_to_scene_cfg(scene_cfg) -> None:
    """Recording-only side camera (not part of the policy observation)."""
    scene_cfg.camera_video = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraVideo",
        update_period=0.0,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(projection_type="pinhole", f_stop=1000.0, focal_length=18.0),
        offset=TiledCameraCfg.OffsetCfg(
            pos=VIDEO_CAMERA_EYE, rot=look_at_quat_opengl(VIDEO_CAMERA_EYE, VIDEO_CAMERA_TARGET), convention="opengl"
        ),
    )


def choose_pair_order(layout_index: int) -> list[str]:
    if args_cli.task_sampling == "random":
        return ["red", "green"] if int(torch.randint(0, 2, ()).item()) == 0 else ["green", "red"]
    if args_cli.task_sampling == "red":
        return ["red"]
    if args_cli.task_sampling == "green":
        return ["green"]
    return ["red", "green"] if layout_index % 2 == 0 else ["green", "red"]


def task_string_for_color(color: str) -> str:
    return f"Pick the {color} cube and place it in the bin."


def push_video_history(
    history: collections.deque, gripper_cam_data: torch.Tensor, top_cam_data: torch.Tensor, env_idx: int = 0
) -> None:
    """Append the current (front, wrist) frames; called once per 10 Hz policy tick."""
    frames = {
        "front": camera_rgb_to_uint8(top_cam_data, env_idx),
        "wrist": camera_rgb_to_uint8(gripper_cam_data, env_idx),
    }
    if args_cli.image_scale != 1.0:
        frames = {
            k: cv2.resize(v, None, fx=args_cli.image_scale, fy=args_cli.image_scale, interpolation=cv2.INTER_AREA)
            for k, v in frames.items()
        }
    history.append(frames)
    while len(history) < history.maxlen:
        history.appendleft(history[0])


def build_policy_observation(
    robot,
    ordered_joint_ids: Sequence[int],
    history: collections.deque,
    task_instruction: str,
    env_idx: int = 0,
) -> dict:
    state_isaac = robot.data.joint_pos[env_idx, ordered_joint_ids].detach().cpu().numpy().astype(np.float32, copy=True)
    state = isaac_joint_to_corl_motor(state_isaac)
    pick = [history[len(history) - 1 + k] for k in RLDX_VIDEO_OFFSETS]
    return {
        # (B=1, T=4, H, W, 3) uint8
        "video": {key: np.stack([f[key] for f in pick])[None] for key in ("front", "wrist")},
        # (B=1, T=1, D) CoRL motor units
        "state": {"single_arm": state[:5].reshape(1, 1, 5), "gripper": state[5:6].reshape(1, 1, 1)},
        "language": {RLDX_LANGUAGE_KEY: [[task_instruction]]},
    }


def parse_rldx_action_chunk(action_response: dict) -> np.ndarray:
    if "single_arm" not in action_response or "gripper" not in action_response:
        raise RuntimeError(f"RLDX action response missing expected keys: {sorted(action_response.keys())}")
    arm = np.asarray(action_response["single_arm"], dtype=np.float32)
    gripper = np.asarray(action_response["gripper"], dtype=np.float32)
    if arm.ndim == 3 and arm.shape[0] == 1:
        arm = arm[0]
    if gripper.ndim == 3 and gripper.shape[0] == 1:
        gripper = gripper[0]
    if arm.ndim != 2 or arm.shape[-1] != 5:
        raise RuntimeError(f"Expected action.single_arm shape (T, 5), got {arm.shape}")
    if gripper.ndim == 1:
        gripper = gripper.reshape(-1, 1)
    if gripper.ndim != 2 or gripper.shape[-1] != 1:
        raise RuntimeError(f"Expected action.gripper shape (T, 1), got {gripper.shape}")
    if arm.shape[0] != gripper.shape[0]:
        raise RuntimeError(f"Action chunk length mismatch: arm={arm.shape}, gripper={gripper.shape}")
    return np.concatenate([arm, gripper], axis=-1).astype(np.float32, copy=False)


def main():
    print("[DIAG] main() entered", flush=True)
    if args_cli.n_action_steps <= 0:
        raise ValueError("--n-action-steps must be positive.")
    if args_cli.success_hold_steps < 0:
        raise ValueError("--success-hold-steps must be non-negative.")
    if args_cli.target_successes < 0:
        raise ValueError("--target-successes must be non-negative.")
    if args_cli.wrong_cube_motion_threshold < 0.0:
        raise ValueError("--wrong-cube-motion-threshold must be non-negative.")
    paired_eval_mode = args_cli.task_sampling in ("alternate", "random")
    if paired_eval_mode and args_cli.target_successes > 0:
        raise ValueError("Paired inference keeps red/green layout pairs intact; use --num_episodes instead.")
    if paired_eval_mode and args_cli.num_episodes > 0 and args_cli.num_episodes % 2 != 0:
        raise ValueError("Paired inference requires an even --num_episodes value.")

    env_cfg = SO101TwoCubeChoiceEnvCfg()
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.use_fabric = not args_cli.disable_fabric
    if args_cli.match_dataset_render:
        # Same as the recovery_paired collector; DLSS/TAA reuse previous frames and change camera images.
        env_cfg.sim.render.antialiasing_mode = "FXAA"
        env_cfg.sim.render.enable_dlssg = False
        env_cfg.sim.render.enable_dl_denoiser = False
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
    if env_cfg.scene.num_envs != 1:
        raise RuntimeError("RLDX inference script currently supports exactly one Isaac Lab environment.")
    env_cfg.num_rerenders_on_reset = max(env_cfg.num_rerenders_on_reset, 20)
    # The environment asset is still named blue_cube, but the 10 Hz dataset was recorded with this cube colored green.
    env_cfg.scene.blue_cube.spawn.visual_material = PreviewSurfaceCfg(diffuse_color=(0.02, 0.65, 0.08))
    add_top_camera_to_scene_cfg(env_cfg.scene)
    if args_cli.video_dir is not None:
        add_video_camera_to_scene_cfg(env_cfg.scene)

    control_dt = env_cfg.sim.dt * env_cfg.decimation
    policy_interval, control_hz = get_record_interval(control_dt, args_cli.policy_fps)

    print("[DIAG] connecting to RLDX policy server", flush=True)
    policy_client = Gr00tZmqClient(
        host=args_cli.policy_host,
        port=args_cli.policy_port,
        timeout_ms=args_cli.policy_timeout_ms,
        api_token=args_cli.api_token,
    )
    if not policy_client.ping():
        raise RuntimeError(f"RLDX policy server did not respond OK at {args_cli.policy_host}:{args_cli.policy_port}")
    print("[DIAG] RLDX policy server connected", flush=True)

    print("[DIAG] creating ManagerBasedEnv", flush=True)
    env = ManagerBasedEnv(cfg=env_cfg)
    print("[DIAG] ManagerBasedEnv created", flush=True)
    env.reset()
    print("[DIAG] env.reset() completed", flush=True)

    robot = env.scene["robot"]
    red_cube = env.scene["red_cube"]
    green_cube = env.scene["blue_cube"]
    box = env.scene["box"]
    if args_cli.layout_seed is not None:
        torch.manual_seed(args_cli.layout_seed)
    current_layout = sample_training_layout(env, args_cli.layout_mode)
    apply_training_layout(env, red_cube, green_cube, box, current_layout)
    gripper_cam = env.scene["camera_ego"]
    top_camera = env.scene["camera_top"]
    video = None
    if args_cli.video_dir is not None:
        import cv2
        import imageio.v2 as imageio

        os.makedirs(args_cli.video_dir, exist_ok=True)
        video_cam = env.scene["camera_video"]
        video = {"writer": None, "path": None}
    ee_idx = robot.body_names.index("gripper")
    ordered_jids = get_ordered_joint_ids(robot)

    actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), dtype=torch.float32, device=env.device)
    current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
    actions[:] = current_joint_target

    print(f"\n{'=' * 60}", flush=True)
    print("Paired SO101 Red/Green Two-Cube Choice RLDX-1.1 (LoRA FT) CoRL-Motor Inference")
    print(f"{'=' * 60}")
    print(f"Policy server: {args_cli.policy_host}:{args_cli.policy_port}")
    print(f"Control rate: {control_hz:.1f} Hz")
    print(f"Policy rate: {args_cli.policy_fps} Hz (interval={policy_interval} control steps)")
    print(f"n_action_steps: {args_cli.n_action_steps}")
    print(f"Max episode steps: {args_cli.max_episode_steps}")
    print(f"Success threshold: {args_cli.success_threshold:.3f} m")
    print(f"Success hold steps: {args_cli.success_hold_steps}")
    print(f"Task sampling: {args_cli.task_sampling}")
    if paired_eval_mode:
        print("Pairing: each sampled layout runs once with red prompt and once with green prompt")
    else:
        print(f"Single-color evaluation: each sampled layout runs only the {args_cli.task_sampling} prompt")
    print(f"Fixed bin XY: ({FIXED_BIN_XY[0]:.3f},{FIXED_BIN_XY[1]:.3f}) m")
    print(
        f"Layout constraints: xy_jitter={RANDOM_XY_JITTER:.3f} yaw_jitter={RANDOM_YAW_JITTER:.3f} "
        f"min_red_green={MIN_CUBE_CUBE_DISTANCE:.3f} min_cube_bin={MIN_CUBE_BIN_DISTANCE:.3f} "
        f"layout_mode={args_cli.layout_mode} close_min_dist={args_cli.close_min_dist:.3f} "
        f"match_dataset_render={args_cli.match_dataset_render}"
    )
    print(f"Action space: {env.action_manager.total_action_dim}D")
    print(f"Joint order: {ISAAC_SO101_JOINT_NAMES}")
    print("Policy convention: CoRL-style motor-space; env convention: IsaacLab radians + normalized Jaw")
    print(f"{'=' * 60}\n", flush=True)

    saved_successes = 0
    attempted_episodes = 0
    completed_pairs = 0
    paired_successes = 0
    layout_index = 0
    pair_order = choose_pair_order(layout_index)
    pair_slot = 0
    pair_episode_results: list[dict] = []
    episode_step = 0
    total_control_step = 0
    policy_query_count = 0
    saturation_count = 0
    success_hold_count = 0
    last_action_wall_time = 0.0
    current_action_chunk: np.ndarray | None = None
    current_action_chunk_index = 0
    current_action_chunk_len = 0
    video_history: collections.deque = collections.deque(maxlen=-RLDX_VIDEO_OFFSETS[0] + 1)
    loop_exit_reason = "not_entered"
    target_color = pair_order[pair_slot]
    task_instruction = task_string_for_color(target_color)
    wrong_initial_pos_w = get_root_pos_w(green_cube if target_color == "red" else red_cube)
    target_initial_z = get_root_pos_w(red_cube if target_color == "red" else green_cube)[:, 2].clone()
    max_target_z = target_initial_z.clone()
    min_target_bin_xy = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
    min_wrong_bin_xy = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
    min_ee_target = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
    milestone_flags = {
        "ee_near_target": False,
        "jaw_opened": False,
        "jaw_closing": False,
        "target_lifted": False,
        "target_near_bin": False,
        "success_zone": False,
        "wrong_cube_moved": False,
        "wrong_cube_near_bin": False,
    }
    tcp_offset_b = torch.tensor(TCP_OFFSET_IN_GRIPPER, dtype=torch.float32, device=env.device).repeat(env.num_envs, 1)

    def new_grasp_diag() -> dict:
        # Scalars for env 0. "close_*" are TCP distances at the first jaw close after opening.
        return {
            "min_tcp_target": float("inf"),
            "min_tcp_wrong": float("inf"),
            "max_target_motion": 0.0,
            "close_tcp_target": float("nan"),
            "close_tcp_wrong": float("nan"),
            "close_tcp_target_xy": float("nan"),
            "close_tcp_wrong_xy": float("nan"),
            "close_tcp_dz": float("nan"),
            "close_tcp_x": float("nan"),
            "close_tcp_y": float("nan"),
            "dz_per_close": [],
            "close_cycles": 0,
            "jaw_armed": False,
        }

    grasp_diag = new_grasp_diag()
    snapshots: list[dict] = []
    # armed: next trigger may fire; close_cycles_at_snapshot: re-arm only after a new jaw close.
    snapshot_state = {"armed": True, "count": 0, "close_cycles_at_snapshot": -1}

    def save_snapshots() -> None:
        if args_cli.snapshot_out is None or not snapshots:
            return
        keys = snapshots[0].keys()
        arrays = {key: np.stack([np.asarray(snap[key]) for snap in snapshots]) for key in keys}
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.snapshot_out)), exist_ok=True)
        np.savez_compressed(args_cli.snapshot_out, **arrays)

    def local_pose(asset) -> np.ndarray:
        pos = get_root_pos_w(asset)[0] - env.scene.env_origins[0]
        quat = asset.data.root_quat_w[0, :4]
        return torch.cat([pos, quat]).detach().cpu().numpy().astype(np.float32)

    def grasp_trigger_due(metrics: dict[str, torch.Tensor], chunk_isaac: torch.Tensor) -> bool:
        """Shared by snapshot recording and the residual window, so deployment triggers like the training data."""
        if args_cli.snapshot_out is None and args_cli.residual_mode == "off":
            return False
        if snapshot_state["count"] >= args_cli.snapshot_max_per_episode:
            return False
        # Ignore the tilted home pose (its TCP is near the table) and chunks that do not attempt a grasp.
        if episode_step < control_hz or not bool((chunk_isaac[:, -1] < 0.5).any()):
            return False
        jaw = robot.data.joint_pos[0, ordered_jids[-1]].item()
        if not snapshot_state["armed"]:
            if grasp_diag["close_cycles"] > snapshot_state["close_cycles_at_snapshot"] and jaw > 0.75:
                snapshot_state["armed"] = True
            else:
                return False
        if jaw <= 0.75:
            return False
        tcp = metrics["tcp_pos_w"][0]
        for cube_key, xy_key in (("target_pos_w", "tcp_target_xy"), ("wrong_pos_w", "tcp_wrong_xy")):
            dz = (tcp[2] - metrics[cube_key][0, 2]).item()
            # Over the cube (not the tilted home pose, whose TCP is also close to the table).
            if metrics[xy_key][0].item() < args_cli.snapshot_trigger_xy and -0.02 < dz < args_cli.snapshot_trigger_dist:
                return True
        return False

    def mark_trigger() -> None:
        snapshot_state["armed"] = False
        snapshot_state["count"] += 1
        snapshot_state["close_cycles_at_snapshot"] = grasp_diag["close_cycles"]

    def record_snapshot(metrics: dict[str, torch.Tensor], chunk_isaac: torch.Tensor) -> None:
        target_is_red = target_color == "red"
        nearest_is_target = metrics["tcp_target_dist"][0].item() <= metrics["tcp_wrong_dist"][0].item()
        snapshots.append(
            {
                "episode": attempted_episodes + 1,
                "layout": layout_index,
                "step": episode_step,
                "target_is_red": target_is_red,
                # Cube nearest to the TCP at trigger time; residual RL grasps this one (no color info).
                "grasp_is_red": target_is_red == nearest_is_target,
                "nearest_is_target": nearest_is_target,
                "close_cycles_before": grasp_diag["close_cycles"],
                "joint_pos": robot.data.joint_pos[0, ordered_jids].detach().cpu().numpy().astype(np.float32),
                "joint_vel": robot.data.joint_vel[0, ordered_jids].detach().cpu().numpy().astype(np.float32),
                "joint_target": current_joint_target[0].detach().cpu().numpy().astype(np.float32),
                "red_pose": local_pose(red_cube),
                "green_pose": local_pose(green_cube),
                "box_pose": local_pose(box),
                "chunk": chunk_isaac.cpu().numpy().astype(np.float32),
                "chunk_close_index": int(torch.nonzero(chunk_isaac[:, -1] < 0.5)[0, 0].item()),
                "episode_success": False,
            }
        )
        if len(snapshots) % 25 == 0:
            save_snapshots()
    target_initial_pos_w = get_root_pos_w(red_cube if target_color == "red" else green_cube)
    print(
        f"[Task] {task_instruction} "
        f"(layout={layout_index} pair_slot={pair_slot + 1}/{len(pair_order)} pair_order={'/'.join(pair_order)})",
        flush=True,
    )

    residual = None
    if args_cli.residual_mode != "off":
        import math

        from isaaclab_tasks.direct.so101_residual_grasp.residual_grasp_env import (
            SO101ResidualGraspEnvCfg,
            chunk_base_action,
            dls_lift_dq,
            residual_observation,
            tcp_position,
        )

        if args_cli.residual_mode == "policy" and args_cli.residual_policy is None:
            raise ValueError("--residual-mode policy requires --residual-policy.")
        rcfg = SO101ResidualGraspEnvCfg()
        policy_dt = rcfg.sim.dt * rcfg.decimation
        residual = {
            "cfg": rcfg,
            "policy": (
                torch.jit.load(args_cli.residual_policy, map_location=env.device).eval()
                if args_cli.residual_mode == "policy"
                else None
            ),
            "tcp_offset": torch.tensor(rcfg.tcp_offset, device=env.device).view(1, 3),
            "scale": torch.tensor([rcfg.residual_scale_arm] * 5 + [rcfg.residual_scale_jaw], device=env.device),
            # DirectRLEnv times out at max_episode_length - 1 policy steps.
            "window_steps": (math.ceil(rcfg.episode_length_s / policy_dt) - 1) * rcfg.decimation,
            "lift_start": int(round(rcfg.lift_test_start_s / rcfg.sim.dt)),
            "lift_ramp": max(int(round(rcfg.lift_test_ramp_s / rcfg.sim.dt)), 1),
            "jac_body_idx": ee_idx - 1 if robot.is_fixed_base else ee_idx,
            "active": False,
        }
        if abs(rcfg.sim.dt - 1.0 / control_hz) > 1e-9:
            raise RuntimeError("Residual env and inference env must share the control rate.")
        print(
            f"[Residual] mode={args_cli.residual_mode} window_steps={residual['window_steps']} "
            f"lift_start={residual['lift_start']} policy={args_cli.residual_policy}",
            flush=True,
        )

    def arm_jacobian() -> torch.Tensor:
        jac = robot.root_physx_view.get_jacobians()[:, residual["jac_body_idx"], :3, :]
        return jac[:, :, ordered_jids[:5]]

    def start_residual_window(metrics: dict[str, torch.Tensor], chunk_isaac: torch.Tensor) -> None:
        nearest_is_target = metrics["tcp_target_dist"][0].item() <= metrics["tcp_wrong_dist"][0].item()
        grasp_cube = current_target_cube() if nearest_is_target else current_wrong_cube()
        other_cube = current_wrong_cube() if nearest_is_target else current_target_cube()
        chunk = chunk_isaac.to(env.device).unsqueeze(0)
        residual.update(
            {
                "active": True,
                "step": 0,
                "chunk": chunk,
                "close_idx": int(torch.nonzero(chunk[0, :, -1] < 0.5)[0, 0].item()),
                "grasp": grasp_cube,
                "other": other_cube,
                "grasp_init": get_root_pos_w(grasp_cube).clone(),
                "act": torch.zeros((1, 6), device=env.device),
                "lift_dq": torch.zeros((1, 6), device=env.device),
                "scripted_dq": (
                    dls_lift_dq(arm_jacobian(), args_cli.residual_scripted_dz)
                    if args_cli.residual_mode == "scripted"
                    else torch.zeros((1, 6), device=env.device)
                ),
            }
        )
        print(
            f"[Residual] start step={episode_step} nearest_is_target={nearest_is_target} "
            f"close_idx={residual['close_idx']}",
            flush=True,
        )

    def residual_window_target() -> tuple[torch.Tensor, bool]:
        """Same base/residual/lift-test composition as SO101ResidualGraspEnv._apply_action."""
        rcfg = residual["cfg"]
        k = residual["step"]
        ks = torch.tensor([k], device=env.device)
        base = chunk_base_action(residual["chunk"], ks, rcfg.base_hold_steps)
        if k % rcfg.decimation == 0:
            if residual["policy"] is not None:
                q = robot.data.joint_pos[:, ordered_jids]
                qd = robot.data.joint_vel[:, ordered_jids]
                tcp = tcp_position(
                    robot.data.body_pos_w[:, ee_idx], robot.data.body_quat_w[:, ee_idx], residual["tcp_offset"]
                )
                grasp_pos = get_root_pos_w(residual["grasp"])
                other_pos = get_root_pos_w(residual["other"])
                root_quat = robot.data.root_quat_w
                t = torch.tensor([k * rcfg.sim.dt], device=env.device)
                close_time = residual["close_idx"] * rcfg.base_hold_steps * rcfg.sim.dt
                obs = residual_observation(
                    q,
                    qd,
                    base,
                    chunk_base_action(residual["chunk"], ks, rcfg.base_hold_steps, step_offset=36),
                    math_utils.quat_apply_inverse(root_quat, grasp_pos - tcp),
                    grasp_pos[:, 2] - residual["grasp_init"][:, 2],
                    math_utils.quat_apply_inverse(root_quat, other_pos - tcp),
                    residual["act"],
                    t / rcfg.episode_length_s,
                    close_time - t,
                )
                residual["act"] = residual["policy"](obs).clamp(-1.0, 1.0)
        if k == residual["lift_start"]:
            residual["lift_dq"] = dls_lift_dq(arm_jacobian(), rcfg.lift_test_height)
        ramp = min(max((k - residual["lift_start"]) / residual["lift_ramp"], 0.0), 1.0)
        scripted_ramp = min(k / 36.0, 1.0)
        target = (
            base
            + residual["act"] * residual["scale"]
            + ramp * residual["lift_dq"]
            + scripted_ramp * residual["scripted_dq"]
        )
        target[:, 5] = target[:, 5].clamp(0.0, 1.0)
        residual["step"] += 1
        done = residual["step"] >= residual["window_steps"]
        if done:
            lift = (get_root_pos_w(residual["grasp"])[0, 2] - residual["grasp_init"][0, 2]).item()
            print(f"[Residual] end step={episode_step} grasp_cube_lift={lift:.4f}", flush=True)
        return target, done

    def current_target_cube():
        return red_cube if target_color == "red" else green_cube

    def current_wrong_cube():
        return green_cube if target_color == "red" else red_cube

    def reset_episode_state() -> None:
        nonlocal episode_step, policy_query_count, saturation_count, success_hold_count
        nonlocal current_joint_target, actions, target_color, task_instruction, wrong_initial_pos_w, current_layout
        nonlocal target_initial_z, max_target_z, min_target_bin_xy, min_wrong_bin_xy, min_ee_target, milestone_flags
        nonlocal layout_index, pair_order, pair_slot, pair_episode_results, target_initial_pos_w
        nonlocal current_action_chunk, current_action_chunk_index, current_action_chunk_len
        env.reset()
        if pair_slot >= len(pair_order):
            layout_index += 1
            pair_order = choose_pair_order(layout_index)
            pair_slot = 0
            pair_episode_results = []
            current_layout = sample_training_layout(env, args_cli.layout_mode)
        apply_training_layout(env, red_cube, green_cube, box, current_layout)
        current_joint_target = robot.data.joint_pos[:, ordered_jids].clone()
        actions[:] = current_joint_target
        episode_step = 0
        policy_query_count = 0
        saturation_count = 0
        success_hold_count = 0
        current_action_chunk = None
        current_action_chunk_index = 0
        current_action_chunk_len = 0
        video_history.clear()
        target_color = pair_order[pair_slot]
        task_instruction = task_string_for_color(target_color)
        wrong_initial_pos_w = get_root_pos_w(current_wrong_cube())
        target_initial_z = get_root_pos_w(current_target_cube())[:, 2].clone()
        max_target_z = target_initial_z.clone()
        min_target_bin_xy = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
        min_wrong_bin_xy = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
        min_ee_target = torch.full((env.num_envs,), float("inf"), dtype=torch.float32, device=env.device)
        milestone_flags = {key: False for key in milestone_flags}
        grasp_diag.clear()
        grasp_diag.update(new_grasp_diag())
        snapshot_state.update({"armed": True, "count": 0, "close_cycles_at_snapshot": -1})
        if residual is not None:
            residual["active"] = False
        target_initial_pos_w = get_root_pos_w(current_target_cube())
        print(
            f"[Task] {task_instruction} "
            f"(layout={layout_index} pair_slot={pair_slot + 1}/{len(pair_order)} pair_order={'/'.join(pair_order)})",
            flush=True,
        )

    def collect_episode_metrics() -> dict[str, torch.Tensor]:
        target_pos_w = get_root_pos_w(current_target_cube())
        wrong_pos_w = get_root_pos_w(current_wrong_cube())
        box_pos_w = get_root_pos_w(box)
        ee_pos_w = robot.data.body_pos_w[:, ee_idx, :].clone()
        target_bin_xy = compute_xy_distance(target_pos_w, box_pos_w)
        wrong_bin_xy = compute_xy_distance(wrong_pos_w, box_pos_w)
        wrong_motion_xy = compute_xy_distance(wrong_pos_w, wrong_initial_pos_w)
        ee_target_dist = compute_point_distance(ee_pos_w, target_pos_w)
        ee_quat_w = robot.data.body_quat_w[:, ee_idx, :]
        tcp_pos_w = ee_pos_w + math_utils.quat_apply(ee_quat_w, tcp_offset_b)
        return {
            "tcp_pos_w": tcp_pos_w,
            "tcp_target_dist": compute_point_distance(tcp_pos_w, target_pos_w),
            "tcp_wrong_dist": compute_point_distance(tcp_pos_w, wrong_pos_w),
            "tcp_target_xy": compute_xy_distance(tcp_pos_w, target_pos_w),
            "tcp_wrong_xy": compute_xy_distance(tcp_pos_w, wrong_pos_w),
            "target_motion_xy": compute_xy_distance(target_pos_w, target_initial_pos_w),
            "target_pos_w": target_pos_w,
            "wrong_pos_w": wrong_pos_w,
            "box_pos_w": box_pos_w,
            "ee_pos_w": ee_pos_w,
            "target_bin_xy": target_bin_xy,
            "wrong_bin_xy": wrong_bin_xy,
            "wrong_motion_xy": wrong_motion_xy,
            "ee_target_dist": ee_target_dist,
        }

    def update_episode_metrics(metrics: dict[str, torch.Tensor]) -> None:
        nonlocal max_target_z, min_target_bin_xy, min_wrong_bin_xy, min_ee_target
        max_target_z = torch.maximum(max_target_z, metrics["target_pos_w"][:, 2])
        min_target_bin_xy = torch.minimum(min_target_bin_xy, metrics["target_bin_xy"])
        min_wrong_bin_xy = torch.minimum(min_wrong_bin_xy, metrics["wrong_bin_xy"])
        min_ee_target = torch.minimum(min_ee_target, metrics["ee_target_dist"])
        grasp_diag["min_tcp_target"] = min(grasp_diag["min_tcp_target"], metrics["tcp_target_dist"][0].item())
        grasp_diag["min_tcp_wrong"] = min(grasp_diag["min_tcp_wrong"], metrics["tcp_wrong_dist"][0].item())
        grasp_diag["max_target_motion"] = max(grasp_diag["max_target_motion"], metrics["target_motion_xy"][0].item())
        jaw = robot.data.joint_pos[:, ordered_jids[-1]][0].item()
        if jaw > 0.75:
            grasp_diag["jaw_armed"] = True
        elif grasp_diag["jaw_armed"] and jaw < 0.45:
            grasp_diag["jaw_armed"] = False
            grasp_diag["close_cycles"] += 1
            # Signed TCP height relative to the target cube center (negative = below center).
            close_dz = (metrics["tcp_pos_w"][0, 2] - metrics["target_pos_w"][0, 2]).item()
            grasp_diag["dz_per_close"].append(round(close_dz, 4))
            if grasp_diag["close_cycles"] == 1:
                for key in ("tcp_target_dist", "tcp_wrong_dist", "tcp_target_xy", "tcp_wrong_xy"):
                    out_key = "close_" + key.replace("_dist", "")
                    grasp_diag[out_key] = metrics[key][0].item()
                grasp_diag["close_tcp_dz"] = close_dz
                tcp_local = metrics["tcp_pos_w"][0] - env.scene.env_origins[0]
                grasp_diag["close_tcp_x"] = tcp_local[0].item()
                grasp_diag["close_tcp_y"] = tcp_local[1].item()

    def print_progress(metrics: dict[str, torch.Tensor], sat_this_step: bool = False) -> None:
        jaw = robot.data.joint_pos[:, ordered_jids[-1]][0].item()
        target_jaw = current_joint_target[:, -1][0].item()
        target_lift = metrics["target_pos_w"][0, 2].item() - target_initial_z[0].item()
        print(
            f"[Progress] step={episode_step:04d} t={episode_step / control_hz:05.2f}s "
            f"task={target_color} query={policy_query_count:03d} inf_ms={last_action_wall_time * 1000.0:05.1f} "
            f"target={format_xyz(metrics['target_pos_w'])} dz={target_lift:+.3f} "
            f"wrong={format_xyz(metrics['wrong_pos_w'])} "
            f"bin={format_xyz(metrics['box_pos_w'])} "
            f"target_bin_xy={metrics['target_bin_xy'][0].item():.3f} "
            f"wrong_bin_xy={metrics['wrong_bin_xy'][0].item():.3f} "
            f"wrong_motion={metrics['wrong_motion_xy'][0].item():.3f} "
            f"ee_target={metrics['ee_target_dist'][0].item():.3f} "
            f"tcp_target={metrics['tcp_target_dist'][0].item():.3f} "
            f"tcp_wrong={metrics['tcp_wrong_dist'][0].item():.3f} "
            f"jaw={jaw:.3f}->{target_jaw:.3f} "
            f"success_hold={success_hold_count}/{args_cli.success_hold_steps} "
            f"sat_total={saturation_count} sat_now={sat_this_step}",
            flush=True,
        )

    def capture_video_frame(rendered: bool) -> None:
        """Append one frame: side view, wrist-camera inset, caption, and a marker while the residual acts."""
        if not rendered:
            env.sim.render()
        frame = camera_rgb_to_uint8(video_cam.data.output["rgb"], 0)
        wrist = camera_rgb_to_uint8(gripper_cam.data.output["rgb"], 0)
        h, w = frame.shape[:2]
        iw, ih = w // 3, h // 3
        frame[8 : 8 + ih, w - iw - 8 : w - 8] = cv2.resize(wrist, (iw, ih), interpolation=cv2.INTER_AREA)
        cv2.rectangle(frame, (w - iw - 9, 7), (w - 8, 8 + ih), (255, 255, 255), 1)
        lines = [args_cli.video_label, f"\"{task_instruction}\"", f"t = {episode_step / control_hz:4.1f} s"]
        for i, text in enumerate(line for line in lines if line):
            y = 28 + 24 * i
            scale = 0.7 if i == 0 else 0.5
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if residual is not None and residual["active"]:
            cv2.rectangle(frame, (8, h - 40), (232, h - 10), (235, 104, 52), -1)
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, "residual RL active", (16, h - 18), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if video["writer"] is None:
            video["path"] = os.path.join(args_cli.video_dir, f"ep{attempted_episodes + 1:03d}.partial.mp4")
            video["writer"] = imageio.get_writer(video["path"], fps=args_cli.video_fps, codec="libx264", quality=7)
        video["writer"].append_data(frame)

    def close_video(name: str | None) -> None:
        if video is None or video["writer"] is None:
            return
        video["writer"].close()
        video["writer"] = None
        if name is not None:
            os.replace(video["path"], os.path.join(args_cli.video_dir, name))

    def finish_episode(success: bool, reason: str, metrics: dict[str, torch.Tensor]) -> None:
        nonlocal attempted_episodes, saved_successes, completed_pairs, paired_successes, pair_slot, pair_episode_results
        episode_number = attempted_episodes + 1
        close_video(
            f"ep{episode_number:03d}_layout{layout_index}_{target_color}_{'success' if success else 'fail'}.mp4"
        )
        attempted_episodes += 1
        saved_successes += int(success)
        for snap in snapshots:
            if snap["episode"] == episode_number:
                snap["episode_success"] = success
        wrong_success_like = metrics["wrong_bin_xy"] < args_cli.success_threshold
        pair_episode_results.append(
            {
                "layout": layout_index,
                "task": target_color,
                "success": success,
                "reason": reason,
                "target_bin_xy": metrics["target_bin_xy"][0].item(),
                "wrong_bin_xy": metrics["wrong_bin_xy"][0].item(),
                "wrong_motion": metrics["wrong_motion_xy"][0].item(),
                "wrong_success_like": bool(wrong_success_like[0].item()),
                "steps": episode_step,
            }
        )
        print(
            f"[Episode {episode_number}] "
            f"layout={layout_index} pair_slot={pair_slot + 1}/{len(pair_order)} "
            f"success={success} reason={reason} task={target_color} "
            f"target_bin_xy={metrics['target_bin_xy'][0].item():.4f} "
            f"wrong_bin_xy={metrics['wrong_bin_xy'][0].item():.4f} "
            f"wrong_success_like={bool(wrong_success_like[0].item())} "
            f"wrong_motion={metrics['wrong_motion_xy'][0].item():.4f} "
            f"min_target_bin_xy={min_target_bin_xy[0].item():.4f} "
            f"min_wrong_bin_xy={min_wrong_bin_xy[0].item():.4f} "
            f"max_target_z={max_target_z[0].item():.4f} "
            f"min_ee_target={min_ee_target[0].item():.4f} "
            f"min_tcp_target={grasp_diag['min_tcp_target']:.4f} min_tcp_wrong={grasp_diag['min_tcp_wrong']:.4f} "
            f"close_tcp_target={grasp_diag['close_tcp_target']:.4f} "
            f"close_tcp_wrong={grasp_diag['close_tcp_wrong']:.4f} "
            f"close_tcp_target_xy={grasp_diag['close_tcp_target_xy']:.4f} "
            f"close_tcp_wrong_xy={grasp_diag['close_tcp_wrong_xy']:.4f} "
            f"close_tcp_dz={grasp_diag['close_tcp_dz']:.4f} "
            f"close_tcp_x={grasp_diag['close_tcp_x']:.4f} close_tcp_y={grasp_diag['close_tcp_y']:.4f} "
            f"dz_per_close={','.join(str(v) for v in grasp_diag['dz_per_close']) or 'none'} "
            f"close_cycles={grasp_diag['close_cycles']} max_target_motion={grasp_diag['max_target_motion']:.4f} "
            f"layout_mode={args_cli.layout_mode} "
            f"policy_queries={policy_query_count} saturations={saturation_count} "
            f"steps={episode_step}",
            flush=True,
        )
        pair_slot += 1
        if pair_slot >= len(pair_order):
            completed_pairs += 1
            pair_success = all(bool(result["success"]) for result in pair_episode_results)
            paired_successes += int(pair_success)
            result_text = ", ".join(
                (
                    f"{result['task']}:success={result['success']},"
                    f"target={result['target_bin_xy']:.4f},wrong={result['wrong_bin_xy']:.4f},"
                    f"wrong_like={result['wrong_success_like']}"
                )
                for result in pair_episode_results
            )
            result_label = "Pair" if len(pair_order) == 2 else "Layout"
            success_label = "pair_success" if len(pair_order) == 2 else "layout_success"
            print(
                f"[{result_label} {completed_pairs}] layout={layout_index} {success_label}={pair_success} "
                f"order={'/'.join(pair_order)} results=[{result_text}]",
                flush=True,
            )

    def maybe_print_milestones(metrics: dict[str, torch.Tensor]) -> None:
        nonlocal milestone_flags
        target_lift = metrics["target_pos_w"][0, 2].item() - target_initial_z[0].item()
        jaw = robot.data.joint_pos[:, ordered_jids[-1]][0].item()
        if jaw > 0.75:
            milestone_flags["jaw_opened"] = True
        checks = [
            ("ee_near_target", metrics["ee_target_dist"][0].item() < 0.055, "EE is near target cube"),
            (
                "jaw_closing",
                milestone_flags["jaw_opened"] and jaw < 0.45,
                "Jaw is closing/closed after opening",
            ),
            ("target_lifted", target_lift > 0.035, "Target cube is lifted"),
            ("target_near_bin", metrics["target_bin_xy"][0].item() < 0.100, "Target cube is near bin"),
            (
                "success_zone",
                metrics["target_bin_xy"][0].item() < args_cli.success_threshold,
                "Target cube is in success zone",
            ),
            (
                "wrong_cube_moved",
                metrics["wrong_motion_xy"][0].item() > args_cli.wrong_cube_motion_threshold,
                "Wrong cube moved beyond diagnostic threshold",
            ),
            (
                "wrong_cube_near_bin",
                metrics["wrong_bin_xy"][0].item() < args_cli.success_threshold,
                "Wrong cube is in success zone",
            ),
        ]
        for key, passed, message in checks:
            if passed and not milestone_flags[key]:
                milestone_flags[key] = True
                print(
                    f"[Milestone] step={episode_step:04d} t={episode_step / control_hz:05.2f}s "
                    f"task={target_color} {message}: "
                    f"target_bin_xy={metrics['target_bin_xy'][0].item():.3f} "
                    f"wrong_bin_xy={metrics['wrong_bin_xy'][0].item():.3f} "
                    f"wrong_motion={metrics['wrong_motion_xy'][0].item():.3f} "
                    f"ee_target={metrics['ee_target_dist'][0].item():.3f} jaw={jaw:.3f}",
                    flush=True,
                )

    try:
        print("[DIAG] entering inference loop", flush=True)
        while True:
            if not simulation_app.is_running():
                loop_exit_reason = "simulation_app_not_running"
                print("[DIAG] main loop exit: simulation_app.is_running() returned False", flush=True)
                break
            if args_cli.target_successes > 0 and saved_successes >= args_cli.target_successes:
                loop_exit_reason = "target_successes_reached"
                print(f"\n[Done] Saved {saved_successes} successful episodes. attempts={attempted_episodes}")
                break
            if args_cli.num_episodes > 0 and attempted_episodes >= args_cli.num_episodes:
                loop_exit_reason = "target_reached"
                print(
                    f"\n[Done] Completed {attempted_episodes} episodes. "
                    f"successes={saved_successes} pairs={completed_pairs} pair_successes={paired_successes}"
                )
                break

            with torch.inference_mode():
                rendered_now = False
                if episode_step >= args_cli.max_episode_steps:
                    metrics = collect_episode_metrics()
                    update_episode_metrics(metrics)
                    success = bool((metrics["target_bin_xy"] < args_cli.success_threshold)[0].item())
                    finish_episode(success, "max_steps", metrics)
                    if args_cli.num_episodes > 0 and attempted_episodes >= args_cli.num_episodes:
                        continue
                    reset_episode_state()
                    continue

                if residual is not None and residual["active"]:
                    window_target, window_done = residual_window_target()
                    current_joint_target, _ = clamp_joint_targets(robot, ordered_jids, window_target)
                    actions[:] = current_joint_target
                    sat_this_step = False
                    if window_done:
                        residual["active"] = False
                        current_action_chunk = None  # GR00T replans from the post-window state
                elif episode_step % policy_interval == 0:
                    env.sim.render()
                    rendered_now = True
                    push_video_history(video_history, gripper_cam.data.output["rgb"], top_camera.data.output["rgb"])
                    if current_action_chunk is None or current_action_chunk_index >= min(
                        args_cli.n_action_steps, current_action_chunk_len
                    ):
                        observation = build_policy_observation(
                            robot,
                            ordered_jids,
                            video_history,
                            task_instruction=task_instruction,
                        )
                        action_start_time = time.perf_counter()
                        current_action_chunk = parse_rldx_action_chunk(policy_client.get_action(observation))
                        last_action_wall_time = time.perf_counter() - action_start_time
                        current_action_chunk_len = int(current_action_chunk.shape[0])
                        if args_cli.n_action_steps > current_action_chunk_len:
                            raise RuntimeError(
                                f"--n-action-steps={args_cli.n_action_steps} exceeds GR00T action chunk length "
                                f"{current_action_chunk_len}."
                            )
                        current_action_chunk_index = 0
                        policy_query_count += 1
                        if args_cli.snapshot_out is not None or residual is not None:
                            chunk_isaac = corl_motor_to_isaac_joint(
                                torch.as_tensor(current_action_chunk[: args_cli.n_action_steps], dtype=torch.float32)
                            )
                            trigger_metrics = collect_episode_metrics()
                            if grasp_trigger_due(trigger_metrics, chunk_isaac):
                                if args_cli.snapshot_out is not None:
                                    record_snapshot(trigger_metrics, chunk_isaac)
                                if residual is not None:
                                    start_residual_window(trigger_metrics, chunk_isaac)
                                mark_trigger()
                    if residual is not None and residual["active"]:
                        window_target, _ = residual_window_target()
                        current_joint_target, _ = clamp_joint_targets(robot, ordered_jids, window_target)
                        actions[:] = current_joint_target
                        sat_this_step = False
                    else:
                        action_cpu = current_action_chunk[current_action_chunk_index]
                        current_action_chunk_index += 1

                        action_motor = torch.as_tensor(action_cpu, dtype=torch.float32, device=env.device)
                        action_motor = action_motor.reshape(1, -1)
                        if action_motor.shape[-1] != env.action_manager.total_action_dim:
                            raise RuntimeError(
                                f"Policy action shape {tuple(action_motor.shape)} does not match env action dim "
                                f"{env.action_manager.total_action_dim}."
                            )
                        action = corl_motor_to_isaac_joint(action_motor)
                        current_joint_target, saturated = clamp_joint_targets(robot, ordered_jids, action)
                        sat_this_step = bool(saturated[0].item())
                        saturation_count += int(saturated[0].item())
                        actions[:] = current_joint_target

                        if args_cli.debug_actions and policy_query_count <= 5:
                            print(
                                f"[Policy] ep_step={episode_step} query={policy_query_count} "
                                f"chunk_index={current_action_chunk_index}/{current_action_chunk_len} "
                                f"inference_ms={last_action_wall_time * 1000.0:.2f} "
                                f"action_motor={[round(x, 4) for x in action_motor[0].detach().cpu().tolist()]} "
                                f"action_isaac={[round(x, 4) for x in actions[0].detach().cpu().tolist()]}",
                                flush=True,
                            )
                else:
                    sat_this_step = False

                metrics = collect_episode_metrics()
                update_episode_metrics(metrics)
                maybe_print_milestones(metrics)
                current_success = bool((metrics["target_bin_xy"] < args_cli.success_threshold)[0].item())
                if current_success:
                    success_hold_count += 1
                else:
                    success_hold_count = 0
                if args_cli.progress_log_interval > 0 and episode_step % args_cli.progress_log_interval == 0:
                    print_progress(metrics, sat_this_step=sat_this_step)

                if args_cli.success_hold_steps > 0 and success_hold_count >= args_cli.success_hold_steps:
                    finish_episode(True, f"success_hold:{success_hold_count}", metrics)
                    if args_cli.num_episodes > 0 and attempted_episodes >= args_cli.num_episodes:
                        continue
                    reset_episode_state()
                    continue

                if video is not None and episode_step % max(1, round(control_hz / args_cli.video_fps)) == 0:
                    capture_video_frame(rendered_now)
                _, _ = env.step(actions)
                total_control_step += 1
                episode_step += 1

    except KeyboardInterrupt:
        loop_exit_reason = "keyboard_interrupt"
        print("\n[INFO] Interrupted by user.", flush=True)
    finally:
        print(
            f"[Summary] exit={loop_exit_reason} attempts={attempted_episodes} "
            f"successes={saved_successes} pairs={completed_pairs} pair_successes={paired_successes} "
            f"total_control_steps={total_control_step} "
            f"signals={_DIAG_RECEIVED_SIGNALS}",
            flush=True,
        )
        close_video(None)
        save_snapshots()
        if args_cli.snapshot_out is not None:
            print(f"[Snapshot] saved {len(snapshots)} snapshots to {args_cli.snapshot_out}", flush=True)
        policy_client.close()
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", flush=True)
        raise
