"""Export a trained residual policy to TorchScript and compare it with zero residual inside the snapshot env.

The exported file (<checkpoint dir>/exported/policy.pt) is the one used by the GR00T inference script
(--residual-mode policy --residual-policy ...), so this also checks the deployable artifact.

Run: ./isaaclab.sh -p scripts/residual_rl/export_and_eval.py --headless --checkpoint logs/rsl_rl/so101_residual_grasp/<run>/model_699.pt
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--snapshot_glob", type=str, default=None)
parser.add_argument("--no_noise", action="store_true")
parser.add_argument("--sequential", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import importlib.metadata as metadata

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

TASK = "Isaac-SO101-ResidualGrasp-Direct-v0"


@torch.inference_mode()
def run(env, act_fn, episodes: int) -> tuple[torch.Tensor, float]:
    """Success per env per episode (measured right before the time-out step) and mean |arm residual| [rad] there."""
    obs = env.reset()[0]["policy"]
    steps = env.max_episode_length - 1
    out, handoff = [], []
    for _ in range(episodes):
        for t in range(steps):
            if t == steps - 1:
                _, _, _, _, held, lift, _ = env._grasp_state()
                out.append((held & (lift > env.cfg.success_lift)).float())
                handoff.append((env._actions[:, :5] * env._residual_scale[:5]).abs().mean())
            obs = env.step(act_fn(obs))[0]["policy"]
    return torch.stack(out), float(torch.stack(handoff).mean())  # [episodes, num_envs]


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.sequential_snapshots = args_cli.sequential
    if args_cli.snapshot_glob:
        env_cfg.snapshot_glob = args_cli.snapshot_glob
    if args_cli.no_noise:
        env_cfg.cube_xy_noise = 0.0
        env_cfg.joint_noise = 0.0
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    gym_env = gym.make(TASK, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    export_dir = os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "exported")
    runner.export_policy_to_jit(path=export_dir, filename="policy.pt")
    jit_path = os.path.join(export_dir, "policy.pt")
    policy = torch.jit.load(jit_path, map_location=env_cfg.sim.device).eval()
    print(f"[export] {jit_path}", flush=True)

    env = gym_env.unwrapped
    zeros = torch.zeros((env.num_envs, 6), device=env.device)
    results = {}
    for name, fn in (("zero", lambda obs: zeros), ("policy", lambda obs: policy(obs))):
        succ, handoff = run(env, fn, args_cli.episodes)
        results[name] = {"success": float(succ.mean()), "handoff_arm_residual_rad": handoff}
        if args_cli.sequential:
            n = env.num_snapshots * (env.num_envs // env.num_snapshots)
            per_snap = succ[:, :n].reshape(-1, env.num_snapshots).mean(0)
            results[name]["per_snapshot"] = [round(v, 3) for v in per_snap.tolist()]
        print(f"[eval] {name}: success={results[name]['success']:.3f} handoff_arm_res={handoff:.4f} rad", flush=True)
    if args_cli.sequential:
        z = torch.tensor(results["zero"]["per_snapshot"])
        p = torch.tensor(results["policy"]["per_snapshot"])
        results["fixed"] = int(((z < 0.5) & (p >= 0.5)).sum())
        results["broken"] = int(((z >= 0.5) & (p < 0.5)).sum())
        print(f"[eval] snapshots fixed={results['fixed']} broken={results['broken']} of {len(z)}", flush=True)
    results.update(
        {"checkpoint": args_cli.checkpoint, "no_noise": args_cli.no_noise, "num_snapshots": env.num_snapshots}
    )
    with open(os.path.join(export_dir, f"eval_{'nonoise' if args_cli.no_noise else 'noise'}.json"), "w") as f:
        json.dump(results, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
