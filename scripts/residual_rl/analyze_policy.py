"""What does the residual policy change? Compare zero vs policy on the same snapshots (no reset noise).

Per env records the TCP-cube offset (robot frame) when the jaw first closes below 0.3, the residual per joint
before that moment, and the final success.
Run: ./isaaclab.sh -p scripts/residual_rl/analyze_policy.py --headless --device cpu --policy .../policy.pt
"""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", type=str, required=True)
parser.add_argument("--snapshot_glob", type=str, default="residual_rl/snapshots/training_seed103.npz")
parser.add_argument("--out", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-SO101-ResidualGrasp-Direct-v0"
JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]


@torch.inference_mode()
def rollout(env, act_fn) -> dict[str, torch.Tensor]:
    n = env.num_envs
    obs = env.reset()[0]["policy"]
    steps = env.max_episode_length - 1
    close_rel = torch.full((n, 3), float("nan"), device=env.device)
    res_sum = torch.zeros((n, 6), device=env.device)
    res_cnt = torch.zeros((n, 1), device=env.device)
    closed = torch.zeros(n, dtype=torch.bool, device=env.device)
    for t in range(steps):
        if t == steps - 1:
            _, _, _, _, held, lift, _ = env._grasp_state()
            success = held & (lift > env.cfg.success_lift)
        act = act_fn(obs)
        open_now = ~closed
        res_sum[open_now] += act[open_now] * env._residual_scale
        res_cnt[open_now] += 1
        obs = env.step(act)[0]["policy"]
        tcp, grasp, *_ = env._grasp_state()
        jaw = env._robot.data.joint_pos[:, env._jids[5]]
        first = (~closed) & (jaw < 0.3)
        if first.any():
            close_rel[first] = env._to_robot_frame(tcp - grasp)[first]
            closed |= first
    return {"success": success.float(), "close_rel": close_rel, "residual_mean": res_sum / res_cnt.clamp(min=1)}


def stats(x: torch.Tensor) -> dict[str, float]:
    x = x[~torch.isnan(x)]
    return {"mean_mm": round(1000 * x.mean().item(), 1), "median_mm": round(1000 * x.median().item(), 1)}


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    env_cfg.snapshot_glob = args_cli.snapshot_glob
    env_cfg.sequential_snapshots = True
    env_cfg.cube_xy_noise = 0.0
    env_cfg.joint_noise = 0.0
    import glob

    import numpy as np

    env_cfg.scene.num_envs = sum(len(np.load(p)["episode"]) for p in glob.glob(args_cli.snapshot_glob))
    env = gym.make(TASK, cfg=env_cfg).unwrapped
    policy = torch.jit.load(args_cli.policy, map_location=env.device).eval()
    zeros = torch.zeros((env.num_envs, 6), device=env.device)
    res = {"zero": rollout(env, lambda o: zeros), "policy": rollout(env, lambda o: policy(o))}
    z, p = res["zero"]["success"].bool(), res["policy"]["success"].bool()
    groups = {"all": torch.ones_like(z), "fixed": ~z & p, "both_fail": ~z & ~p, "both_ok": z & p}
    report = {
        "num_snapshots": env.num_envs,
        "zero_success": z.float().mean().item(),
        "policy_success": p.float().mean().item(),
    }
    for g, m in groups.items():
        report[g] = {"count": int(m.sum())}
        if m.sum() == 0:
            continue
        for name in ("zero", "policy"):
            rel = res[name]["close_rel"][m]
            report[g][name] = {
                "close_tcp_minus_cube_z": stats(rel[:, 2]),
                "close_tcp_minus_cube_xy_norm": stats(torch.linalg.norm(rel[:, :2], dim=-1)),
            }
        report[g]["policy_residual_before_close_rad"] = dict(
            zip(JOINTS, [round(v, 4) for v in res["policy"]["residual_mean"][m].mean(0).tolist()])
        )
    print(json.dumps(report, indent=1))
    if args_cli.out:
        with open(args_cli.out, "w") as f:
            json.dump(report, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
