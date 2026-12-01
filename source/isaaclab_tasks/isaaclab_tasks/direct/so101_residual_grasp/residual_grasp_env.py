# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Residual RL on top of a frozen GR00T action chunk for the SO101 grasp phase.

Each episode starts from a pre-grasp snapshot recorded from GR00T rollouts
(``--snapshot-out`` of ``pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py``). The snapshot stores the sim
state and the GR00T chunk (16 x 10 Hz joint targets) that commands a jaw close. The base action replays that chunk
with the same zero-order hold as GR00T inference (then holds its last entry). The policy adds a bounded joint-space
residual at 30 Hz.

The grasped cube is the one nearest to the TCP at snapshot time, so no target-color information reaches the policy;
instruction grounding stays with GR00T.
"""

from __future__ import annotations

import glob
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

_STATE_MACHINE_DIR = Path(__file__).resolve().parents[5] / "scripts" / "environments" / "state_machine"
if str(_STATE_MACHINE_DIR) not in sys.path:
    sys.path.append(str(_STATE_MACHINE_DIR))

from bimanual_config.so101_two_cube_choice_env_cfg import SO101TwoCubeChoiceEnvCfg  # noqa: E402

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
# Snapshots recorded by scripts/residual_rl/collect_snapshots.sh (overridable with SO101_RESIDUAL_SNAPSHOTS or the
# env.snapshot_glob Hydra override).
DEFAULT_SNAPSHOT_GLOB = os.environ.get(
    "SO101_RESIDUAL_SNAPSHOTS", str(Path(__file__).resolve().parents[5] / "residual_rl" / "snapshots" / "*.npz")
)


# --------------------------------------------------------------------------------------------------------------------
# Shared with the GR00T inference script (residual deployment) so training and deployment compute the same things.
# --------------------------------------------------------------------------------------------------------------------
def chunk_base_action(chunk: torch.Tensor, ctrl_step: torch.Tensor, hold_steps: int, step_offset: int = 0):
    """GR00T chunk [n, L, 6] with zero-order hold; after the chunk ends, hold the arm and command the jaw closed.

    Every snapshot chunk commands a close, but often only the start of the jaw ramp fits in the chunk (GR00T's next
    chunk would finish it). Holding a half-open jaw target would be an artifact of the window.
    """
    chunk_len = chunk.shape[1]
    raw = (ctrl_step + step_offset) // hold_steps
    rows = torch.arange(chunk.shape[0], device=chunk.device)
    base = chunk[rows, torch.clamp(raw, max=chunk_len - 1)].clone()
    base[:, 5] = torch.where(raw >= chunk_len, torch.zeros_like(base[:, 5]), base[:, 5])
    return base


def dls_lift_dq(jac_pos_arm: torch.Tensor, height: float) -> torch.Tensor:
    """Damped least-squares arm joint offset [m, 6] (jaw 0) that moves the body up by ``height`` in world z.

    jac_pos_arm: [m, 3, 5] linear Jacobian of the gripper body w.r.t. the 5 arm joints.
    """
    dx = torch.zeros((jac_pos_arm.shape[0], 3, 1), device=jac_pos_arm.device)
    dx[:, 2, 0] = height
    jjt = jac_pos_arm @ jac_pos_arm.transpose(1, 2) + 1.0e-4 * torch.eye(3, device=jac_pos_arm.device)
    dq = jac_pos_arm.transpose(1, 2) @ torch.linalg.solve(jjt, dx)
    out = torch.zeros((jac_pos_arm.shape[0], 6), device=jac_pos_arm.device)
    out[:, :5] = dq.squeeze(-1)
    return out


def tcp_position(body_pos_w: torch.Tensor, body_quat_w: torch.Tensor, tcp_offset: torch.Tensor) -> torch.Tensor:
    return body_pos_w + math_utils.quat_apply(body_quat_w, tcp_offset)


def residual_observation(
    q: torch.Tensor,
    qd: torch.Tensor,
    base_now: torch.Tensor,
    base_ahead: torch.Tensor,
    grasp_minus_tcp_b: torch.Tensor,
    lift: torch.Tensor,
    other_minus_tcp_b: torch.Tensor,
    actions: torch.Tensor,
    time_frac: torch.Tensor,
    time_to_close: torch.Tensor,
) -> torch.Tensor:
    """39-D policy observation. Vectors ending in _b are expressed in the robot root frame."""
    return torch.cat(
        [
            q,
            0.1 * qd,
            base_now - q,
            base_ahead - q,
            grasp_minus_tcp_b,
            lift.unsqueeze(-1),
            other_minus_tcp_b,
            actions,
            time_frac.unsqueeze(-1),
            time_to_close.unsqueeze(-1),
        ],
        dim=-1,
    )


def _two_cube_scene_cfg() -> InteractiveSceneCfg:
    """Same robot/cubes/bin/physics as the GR00T inference env, without cameras."""
    scene = SO101TwoCubeChoiceEnvCfg().scene
    scene.camera_ego = None
    scene.num_envs = 1024
    scene.env_spacing = 1.5
    scene.replicate_physics = True
    return scene


@configclass
class SO101ResidualGraspEnvCfg(DirectRLEnvCfg):
    # 120 Hz physics (same as GR00T inference), 30 Hz residual policy.
    decimation = 4
    episode_length_s = 3.0
    action_space = 6
    observation_space = 39
    state_space = 0

    # The bin mesh generates many contact pairs; default GPU buffers drop contacts at >=1024 envs.
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        physx=PhysxCfg(gpu_collision_stack_size=2**29, gpu_max_rigid_patch_count=2**19),
    )
    scene: InteractiveSceneCfg = _two_cube_scene_cfg()

    snapshot_glob: str = DEFAULT_SNAPSHOT_GLOB
    # Evaluation: env i always starts from snapshot i % N (instead of uniform sampling).
    sequential_snapshots: bool = False
    # GR00T chunk timing: one chunk entry per 12 control steps (10 Hz), 16 entries.
    base_hold_steps: int = 12
    # Residual bounds: arm [rad], jaw [normalized 0 closed .. 1 open].
    residual_scale_arm: float = 0.2
    residual_scale_jaw: float = 1.0
    # Reset perturbations.
    cube_xy_noise: float = 0.005
    joint_noise: float = 0.01
    # Grasp point (TCP) in the "gripper" body frame, calibrated from the cube center while GR00T holds it lifted
    # (y is the jaw-sliding axis, std ~1 cm).
    tcp_offset: tuple[float, float, float] = (0.0075, 0.0, -0.1075)
    # Lift test: from this time the base adds an IK joint offset that raises the gripper by lift_test_height
    # (GR00T lifts only in its next chunk, which is not available here). A weak grasp drops the cube.
    lift_test_start_s: float = 2.3
    lift_test_ramp_s: float = 0.6
    lift_test_height: float = 0.04
    # Success: cube lifted this much while held at the end of the window.
    success_lift: float = 0.02
    # Reward weights.
    w_reach: float = 0.5
    w_lift: float = 4.0
    w_success: float = 2.0
    w_residual: float = 0.02
    w_action_rate: float = 0.02
    w_other_cube: float = 1.0
    # Hand-off: during the lift test the arm residual must return to zero, so GR00T resumes from a state on its own
    # trajectory (a residual-shifted hand-off made GR00T release the cube early in the deployed loop).
    # The released policy: 400 iterations with 0.0, then 300 more resumed with env.w_handoff=2.0.
    w_handoff: float = 0.0


class SO101ResidualGraspEnv(DirectRLEnv):
    cfg: SO101ResidualGraspEnvCfg

    def __init__(self, cfg: SO101ResidualGraspEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._jids = [self._robot.joint_names.index(name) for name in JOINT_NAMES]
        self._ee_idx = self._robot.body_names.index("gripper")
        self._tcp_offset = torch.tensor(self.cfg.tcp_offset, device=self.device).repeat(self.num_envs, 1)
        self._limits = self._robot.data.soft_joint_pos_limits[:, self._jids, :]
        self._residual_scale = torch.tensor(
            [self.cfg.residual_scale_arm] * 5 + [self.cfg.residual_scale_jaw], device=self.device
        )
        self._load_snapshots()
        self._jacobi_body_idx = self._ee_idx - 1 if self._robot.is_fixed_base else self._ee_idx
        self._lift_start_step = int(round(self.cfg.lift_test_start_s / self.cfg.sim.dt))
        self._lift_ramp_steps = max(int(round(self.cfg.lift_test_ramp_s / self.cfg.sim.dt)), 1)

        n = self.num_envs
        self._snap_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        self._ctrl_step = torch.zeros(n, dtype=torch.long, device=self.device)
        self._grasp_is_red = torch.ones(n, dtype=torch.bool, device=self.device)
        self._grasp_init_pos = torch.zeros(n, 3, device=self.device)
        self._other_init_pos = torch.zeros(n, 3, device=self.device)
        self._actions = torch.zeros(n, 6, device=self.device)
        self._prev_actions = torch.zeros(n, 6, device=self.device)
        self._joint_target = torch.zeros(n, 6, device=self.device)
        self._lift_dq = torch.zeros(n, 6, device=self.device)

    # ------------------------------------------------------------------ setup
    def _setup_scene(self):
        self._robot: Articulation = self.scene["robot"]
        self._red: RigidObject = self.scene["red_cube"]
        self._green: RigidObject = self.scene["blue_cube"]
        self._box: RigidObject = self.scene["box"]

    def _load_snapshots(self):
        paths = sorted(glob.glob(self.cfg.snapshot_glob))
        if not paths:
            raise FileNotFoundError(f"No snapshot files match {self.cfg.snapshot_glob}")
        data: dict[str, list[np.ndarray]] = {}
        for path in paths:
            with np.load(path) as npz:
                for key in npz.files:
                    data.setdefault(key, []).append(npz[key])
        snap = {key: np.concatenate(vals) for key, vals in data.items()}
        to_t = lambda key, dtype=torch.float32: torch.as_tensor(snap[key], dtype=dtype, device=self.device)  # noqa
        self._snap_joint_pos = to_t("joint_pos")
        self._snap_joint_vel = to_t("joint_vel")
        self._snap_red = to_t("red_pose")
        self._snap_green = to_t("green_pose")
        self._snap_box = to_t("box_pose")
        self._snap_chunk = to_t("chunk")  # [N, 16, 6] Isaac joint targets (arm rad, jaw 0..1)
        self._snap_close_idx = to_t("chunk_close_index", torch.long)
        self._snap_grasp_is_red = to_t("grasp_is_red", torch.bool)
        self.num_snapshots = self._snap_chunk.shape[0]
        print(f"[ResidualGrasp] loaded {self.num_snapshots} snapshots from {len(paths)} files", flush=True)

    # ------------------------------------------------------------------ helpers
    def _base_action(self, step_offset: int = 0) -> torch.Tensor:
        return chunk_base_action(
            self._snap_chunk[self._snap_idx], self._ctrl_step, self.cfg.base_hold_steps, step_offset
        )

    def _compute_lift_dq(self, mask: torch.Tensor) -> torch.Tensor:
        jac = self._robot.root_physx_view.get_jacobians()[mask, self._jacobi_body_idx, :3, :]
        return dls_lift_dq(jac[:, :, self._jids[:5]], self.cfg.lift_test_height)

    def _tcp_pos(self) -> torch.Tensor:
        body_pos = self._robot.data.body_pos_w[:, self._ee_idx]
        return tcp_position(body_pos, self._robot.data.body_quat_w[:, self._ee_idx], self._tcp_offset)

    def _cube_pos(self) -> tuple[torch.Tensor, torch.Tensor]:
        red = self._red.data.root_pos_w
        green = self._green.data.root_pos_w
        mask = self._grasp_is_red.unsqueeze(-1)
        return torch.where(mask, red, green), torch.where(mask, green, red)

    def _to_robot_frame(self, vec_w: torch.Tensor) -> torch.Tensor:
        return math_utils.quat_apply_inverse(self._robot.data.root_quat_w, vec_w)

    def _grasp_state(self):
        tcp = self._tcp_pos()
        grasp, other = self._cube_pos()
        dist = torch.linalg.norm(grasp - tcp, dim=-1)
        jaw = self._robot.data.joint_pos[:, self._jids[5]]
        # A 3 cm cube stops the jaw near 0.18; fully closed is 0.
        held = (dist < 0.03) & (jaw > 0.05) & (jaw < 0.5)
        lift = grasp[:, 2] - self._grasp_init_pos[:, 2]
        other_motion = torch.linalg.norm(other[:, :2] - self._other_init_pos[:, :2], dim=-1)
        return tcp, grasp, other, dist, held, lift, other_motion

    # ------------------------------------------------------------------ step
    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_actions[:] = self._actions
        self._actions[:] = actions.clamp(-1.0, 1.0)

    def _apply_action(self):
        at_start = self._ctrl_step == self._lift_start_step
        if torch.any(at_start):
            self._lift_dq[at_start] = self._compute_lift_dq(at_start)
        ramp = ((self._ctrl_step - self._lift_start_step).float() / self._lift_ramp_steps).clamp(0.0, 1.0)
        target = self._base_action() + self._actions * self._residual_scale + ramp.unsqueeze(-1) * self._lift_dq
        target[:, 5] = target[:, 5].clamp(0.0, 1.0)
        self._joint_target[:] = torch.maximum(torch.minimum(target, self._limits[..., 1]), self._limits[..., 0])
        self._robot.set_joint_position_target(self._joint_target, joint_ids=self._jids)
        self._ctrl_step += 1

    def _get_observations(self) -> dict:
        tcp, grasp, other, _, _, lift, _ = self._grasp_state()
        q = self._robot.data.joint_pos[:, self._jids]
        qd = self._robot.data.joint_vel[:, self._jids]
        t = self._ctrl_step.float() * self.cfg.sim.dt
        close_time = self._snap_close_idx[self._snap_idx].float() * self.cfg.base_hold_steps * self.cfg.sim.dt
        obs = residual_observation(
            q,
            qd,
            self._base_action(),
            self._base_action(step_offset=36),  # base target 0.3 s ahead
            self._to_robot_frame(grasp - tcp),
            lift,
            self._to_robot_frame(other - tcp),
            self._actions,
            t / self.cfg.episode_length_s,
            close_time - t,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        _, _, _, dist, held, lift, other_motion = self._grasp_state()
        lift_frac = (lift / self.cfg.success_lift).clamp(0.0, 1.5)
        success = held & (lift > self.cfg.success_lift)
        handoff = torch.sum(self._actions[:, :5] ** 2, dim=-1) * (self._ctrl_step >= self._lift_start_step).float()
        reward = (
            self.cfg.w_reach * (1.0 - torch.tanh(dist / 0.02))
            + self.cfg.w_lift * held.float() * lift_frac
            + self.cfg.w_success * success.float()
            - self.cfg.w_residual * torch.sum(self._actions**2, dim=-1)
            - self.cfg.w_action_rate * torch.sum((self._actions - self._prev_actions) ** 2, dim=-1)
            - self.cfg.w_other_cube * (other_motion > 0.01).float()
            - self.cfg.w_handoff * handoff
        )
        self.extras.setdefault("log", {})
        self.extras["log"]["held_rate"] = held.float().mean()
        self.extras["log"]["success_now"] = success.float().mean()
        self.extras["log"]["residual_abs"] = self._actions.abs().mean()
        self.extras["log"]["handoff_arm_res2"] = handoff.mean()  # zero outside the lift test
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        _, grasp, _, _, held, lift, _ = self._grasp_state()
        if torch.any(time_out):
            done_success = (held & (lift > self.cfg.success_lift))[time_out]
            self.extras.setdefault("log", {})
            self.extras["log"]["episode_success"] = done_success.float().mean()
        # Cube knocked off the table area.
        fell = grasp[:, 2] < self._grasp_init_pos[:, 2] - 0.05
        return fell, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        k = len(env_ids)
        if self.cfg.sequential_snapshots:
            idx = env_ids % self.num_snapshots
        else:
            idx = torch.randint(0, self.num_snapshots, (k,), device=self.device)
        self._snap_idx[env_ids] = idx
        self._ctrl_step[env_ids] = 0
        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._lift_dq[env_ids] = 0.0
        self._grasp_is_red[env_ids] = self._snap_grasp_is_red[idx]

        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        snap_q = self._snap_joint_pos[idx].clone()
        snap_q[:, :5] += math_utils.sample_uniform(-1.0, 1.0, (k, 5), self.device) * self.cfg.joint_noise
        joint_pos[:, self._jids] = snap_q
        joint_vel[:, self._jids] = self._snap_joint_vel[idx]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self._robot.set_joint_position_target(self._snap_chunk[idx, 0], joint_ids=self._jids, env_ids=env_ids)

        origins = self.scene.env_origins[env_ids]
        zeros_vel = torch.zeros((k, 6), device=self.device)
        placed = []
        for asset, poses in ((self._red, self._snap_red), (self._green, self._snap_green)):
            pose = poses[idx].clone()
            pose[:, :2] += math_utils.sample_uniform(-1.0, 1.0, (k, 2), self.device) * self.cfg.cube_xy_noise
            pose[:, :3] += origins
            asset.write_root_pose_to_sim(pose, env_ids=env_ids)
            asset.write_root_velocity_to_sim(zeros_vel, env_ids=env_ids)
            placed.append(pose[:, :3])
        box_pose = self._snap_box[idx].clone()
        box_pose[:, :3] += origins
        self._box.write_root_pose_to_sim(box_pose, env_ids=env_ids)

        red_w, green_w = placed
        mask = self._grasp_is_red[env_ids].unsqueeze(-1)
        self._grasp_init_pos[env_ids] = torch.where(mask, red_w, green_w)
        self._other_init_pos[env_ids] = torch.where(mask, green_w, red_w)
