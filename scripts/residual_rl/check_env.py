"""Sanity-check the residual grasp env: zero-residual (GR00T chunk only) success and TCP calibration.

Run: ./isaaclab.sh -p scripts/residual_rl/check_env.py --headless --num_envs 256
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--episodes", type=int, default=2, help="Number of full 3 s windows per env.")
parser.add_argument("--snapshot_glob", type=str, default=None)
parser.add_argument("--sequential", action="store_true", help="Env i starts from snapshot i % N.")
parser.add_argument("--no_noise", action="store_true", help="Disable reset perturbations (snapshot fidelity check).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-SO101-ResidualGrasp-Direct-v0"


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    if args_cli.snapshot_glob:
        env_cfg.snapshot_glob = args_cli.snapshot_glob
    env_cfg.sequential_snapshots = args_cli.sequential
    if args_cli.no_noise:
        env_cfg.cube_xy_noise = 0.0
        env_cfg.joint_noise = 0.0
    env = gym.make(TASK, cfg=env_cfg).unwrapped
    env.reset()
    # DirectRLEnv times out when episode_length_buf reaches max_episode_length - 1.
    steps = env.max_episode_length - 1
    zeros = torch.zeros((env.num_envs, 6), device=env.device)
    successes, held_any, body_frame_cube = [], [], []
    for _ in range(args_cli.episodes):
        ever_held = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for t in range(steps):
            # Measure success right before the time-out step resets the envs.
            if t == steps - 1:
                _, grasp, _, _, held, lift, _ = env._grasp_state()
                successes.append((held & (lift > env.cfg.success_lift)).float().cpu())
                print(
                    f"[episode] success={successes[-1].mean():.3f} held={held.float().mean():.3f} "
                    f"ctrl_step_range=({int(env._ctrl_step.min())},{int(env._ctrl_step.max())}) "
                    f"ep_len_range=({int(env.episode_length_buf.min())},{int(env.episode_length_buf.max())})"
                )
                lifted = held & (lift > 0.01)
                if lifted.any():
                    body_pos = env._robot.data.body_pos_w[lifted, env._ee_idx]
                    body_quat = env._robot.data.body_quat_w[lifted, env._ee_idx]
                    body_frame_cube.append(math_utils.quat_apply_inverse(body_quat, grasp[lifted] - body_pos).cpu())
            if t == int(env.cfg.lift_test_start_s * 30) - 1:
                tcp0, _, _, d0, held0, _, _ = env._grasp_state()
                jaw0 = env._robot.data.joint_pos[:, env._jids[5]].clone()
                body_z0 = env._robot.data.body_pos_w[:, env._ee_idx, 2].clone()
            if t == steps - 1:
                tcp1, _, _, d1, held1, lift1, _ = env._grasp_state()
                jaw1 = env._robot.data.joint_pos[:, env._jids[5]]
                rise = env._robot.data.body_pos_w[:, env._ee_idx, 2] - body_z0
                for i in range(min(0, env.num_envs)):
                    print(
                        f"[diag] env{i} before_lift: held={bool(held0[i])} d={d0[i]:.3f} jaw={jaw0[i]:.2f} | "
                        f"end: gripper_rise={rise[i]:.3f} cube_lift={lift1[i]:.3f} d={d1[i]:.3f} jaw={jaw1[i]:.2f}"
                    )
            env.step(zeros)
            ever_held |= env._grasp_state()[4]
        held_any.append(ever_held.float().cpu())
    if args_cli.sequential:
        per_snap = torch.stack(successes).mean(0)[: env.num_snapshots * (env.num_envs // env.num_snapshots)]
        per_snap = per_snap.view(-1, env.num_snapshots).mean(0)
        print(f"[per_snapshot] {[round(v, 2) for v in per_snap.tolist()]}")
    succ = torch.cat(successes)
    print(f"[check] snapshots={env.num_snapshots} windows={succ.numel()}")
    print(f"[check] zero-residual success (held & lift>{env.cfg.success_lift}) = {succ.mean():.3f}")
    print(f"[check] ever held during window = {torch.cat(held_any).mean():.3f}")
    if body_frame_cube:
        c = torch.cat(body_frame_cube)
        print(f"[check] cube center in gripper body frame (n={len(c)}):")
        print(f"        mean={c.mean(0).tolist()} std={c.std(0).tolist()}")
        print(f"[check] current tcp_offset={env.cfg.tcp_offset}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
