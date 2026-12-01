# IsaacLab SO101 Two-Cube Pick-and-Place

This repository contains the project-specific files for a single SO101 arm task-conditioned two-cube pick-and-place experiment in Isaac Lab.

The task places one SO101 arm, a red cube, a green cube, and a fixed bin in the scene. A language-conditioned policy must pick the cube named by the task prompt and place it in the bin. The repository focuses on paired red/green data generation and inference with SmolVLA or GR00T-N1.5.

On top of the fine-tuned GR00T-N1.5 policy, it adds a **residual RL stage**: a small PPO policy that corrects the
frozen GR00T action chunks only during the grasp. In the paired evaluation it raises task success from 52.5% to
71.25% and pair success from 25% to 47.5% (see [Residual RL on the Grasp Phase](#residual-rl-on-the-grasp-phase)).

## Results at a Glance

![GR00T-N1.5 alone vs. GR00T-N1.5 with the residual grasp policy on the same layout and prompt](docs/residual_rl_comparison.gif)

Same layout and prompt. Left: GR00T-N1.5 alone closes the jaw above the cube and lifts an empty gripper. Right: the
residual policy acts during the orange-labeled window, the grasp holds, and GR00T completes the placement. More
episodes, including both prompts on one layout: [docs/residual_rl_comparison.mp4](docs/residual_rl_comparison.mp4)
(4 episodes, 56 s). The clips are episodes where the two runs differ; in that 24-episode recording GR00T alone
succeeded 9 times and with the residual 18 times.

![Paired GR00T evaluation with and without the residual grasp policy](docs/residual_rl_results.png)

| Same 40 layouts x {red, green} prompt | GR00T only | + scripted -1 cm | + PPO residual | + PPO residual, hand-off penalty |
|---|---|---|---|---|
| Task success | 52.5% | 60.0% | 67.5% | **71.25%** |
| Pair success (both colors) | 25.0% | 30.0% | 45.0% | **47.5%** |
| Grasp failures | 31 | 28 | 8 | 9 |
| Lifted, then released short of the bin | 2 | 2 | 16 | 10 |
| Pairs where the prompt changed the chosen cube | 97% | 97% | 100% | 100% |

- GR00T-only failures are mostly grasp precision: the jaw closes too high above the cube center or misses in XY.
  Color grounding errors appear only when the two cubes are closer than ~6.5 cm.
- The residual policy learned exactly that correction: on held-out snapshots it closes ~11 mm deeper (median TCP-cube
  height +4.1 mm -> -11.0 mm) and cuts the XY error of rescued grasps from 20 mm to 6.5 mm.
- Handing control back to GR00T is the remaining bottleneck: some rescued grasps are released before the bin.
  Penalizing the arm residual at hand-off reduced these failures from 16 to 10.
- Each condition is one 80-episode run on one layout seed, so differences of a few points are within run-to-run
  variation.

This is not a full Isaac Lab fork. Copy or overlay these files into an existing Isaac Lab checkout.

## Included Files

```text
assets/robots/SO-ARM101-USD-NO-CAMERA.usd
source/isaaclab_assets/isaaclab_assets/robots/so_arm101.py
scripts/environments/state_machine/bimanual_config/so101_two_cube_choice_env_cfg.py
scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_green_motor_paired_random_recovery_moveit_phase.py
scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py
scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py
scripts/tools/convert_lerobot_v3_to_gr00t_n15.py
scripts/tools/analyze_paired_log.py
scripts/tools/run_gr00t_layout_modes.sh
scripts/tools/gr00t_server_env.sh
scripts/residual_rl/collect_snapshots.sh
scripts/residual_rl/check_env.py
scripts/residual_rl/export_and_eval.py
scripts/residual_rl/analyze_policy.py
scripts/residual_rl/deploy_eval.sh
scripts/residual_rl/record_comparison.sh
scripts/tools/compose_comparison_video.py
source/isaaclab_tasks/isaaclab_tasks/direct/so101_residual_grasp/
residual_rl/snapshots/training_seed{101,102,103}.npz
residual_rl/policy/policy.pt
residual_rl/policy/model_699.pt
residual_rl/policy/params/{env,agent}.yaml
patches/rsl_rl_train_no_random_initial_episode_length.patch
docs/residual_rl_results.png
docs/residual_rl_comparison.{gif,mp4}
```

The old red/blue, non-paired, oblique-45, and intermediate diagnostic scripts are intentionally not included.

## File Roles

- `so101_two_cube_choice_env_cfg.py`: Isaac Lab ManagerBasedEnv configuration for the single SO101 two-cube scene.
- `so_arm101.py`: SO101 articulation asset configuration. It loads `SO-ARM101-USD-NO-CAMERA.usd`.
- `pick_and_place_so101_two_cube_choice_green_motor_paired_random_recovery_moveit_phase.py`: teacher/data-generation script. It uses DiffIK for pose-to-joint proposals and ROS2/MoveIt for joint-space path planning.
- `pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py`: paired SmolVLA inference/evaluation script.
- `pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py`: paired GR00T-N1.5 inference/evaluation script using an external ZMQ inference server.
- `convert_lerobot_v3_to_gr00t_n15.py`: narrow converter from the generated LeRobot v3 dataset layout to the per-episode GR00T-N1.5 dataset layout.
- `analyze_paired_log.py`: turns a GR00T inference log into a JSON summary: success/pair success, failure categories,
  prompt sensitivity, milestone timing, and grasp geometry at the first jaw close.
- `run_gr00t_layout_modes.sh` / `gr00t_server_env.sh`: start one GR00T server and evaluate several layout modes;
  the env file holds the shared server settings (`GR00T_REPO`, `GR00T_CKPT`, ...).
- `so101_residual_grasp/`: Isaac Lab DirectRLEnv `Isaac-SO101-ResidualGrasp-Direct-v0` and its rsl_rl PPO config.
- `scripts/residual_rl/`: snapshot collection, env sanity check, policy export + held-out eval, behavior analysis,
  the deployed (GR00T-in-the-loop) evaluation, and paired video recording.
- `compose_comparison_video.py`: puts two runs' per-episode videos side by side (MP4, optional GIF).
- `residual_rl/`: recorded snapshots, the released residual policy, and its training params.

## Setup

Start from a working Isaac Lab installation. From the root of this repository:

```bash
rsync -a assets/ /home/keuntek/IsaacLab/assets/
rsync -a source/ /home/keuntek/IsaacLab/source/
rsync -a scripts/ /home/keuntek/IsaacLab/scripts/
rsync -a residual_rl/ /home/keuntek/IsaacLab/residual_rl/
# Residual RL training only: adds --no_random_initial_episode_length to the rsl_rl train script.
(cd /home/keuntek/IsaacLab && git apply /path/to/this/repo/patches/rsl_rl_train_no_random_initial_episode_length.patch)
```

If your Isaac Lab checkout is not `/home/keuntek/IsaacLab`, set the SO101 asset root before running scripts:

```bash
export SO101_ASSET_ROOT=/path/to/IsaacLab/assets/robots
```

The scripts assume they are launched from the Isaac Lab root with `./isaaclab.sh`.

## Common Isaac Lab Environment

Use the Isaac Sim conda environment and ROS2 bridge exports before running Isaac Lab scripts that interact with ROS2:

```bash
cd /home/keuntek/IsaacLab
source /home/keuntek/miniforge3/bin/activate isaacsim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/keuntek/miniforge3/envs/isaacsim/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISTRO=humble
export PYTHONUNBUFFERED=1
```

## ROS2 / MoveIt Bridge

The data-generation script does not plan trajectories internally. It publishes joint planning requests to ROS2 and waits for planned trajectories from the MoveIt bridge.

External workspace:

```text
/home/keuntek/Research/SO-ARM101_MoveIt_IsaacSim
```

That workspace was originally cloned from `MuammerBay/SO-ARM101_MoveIt_IsaacSim`. The project-specific IsaacLab bridge script is:

```text
/home/keuntek/Research/SO-ARM101_MoveIt_IsaacSim/scripts/isaaclab_ompl_bridge.py
```

The IsaacLab data-generation script uses these topics by default:

```text
/isaaclab/joint_goal          std_msgs/Float64MultiArray
/isaaclab/planned_trajectory  trajectory_msgs/JointTrajectory
/isaaclab/plan_status         std_msgs/String
/joint_states                 sensor_msgs/JointState
/isaac_joint_states           sensor_msgs/JointState
```

Flow:

1. Isaac Lab samples a red/green/bin layout.
2. The scripted phase controller computes target EE poses.
3. DiffIK converts each target pose into a candidate SO101 joint goal.
4. Isaac Lab publishes `Float64MultiArray(start + goal)` to `/isaaclab/joint_goal`.
5. `isaaclab_ompl_bridge.py` requests a MoveIt plan from `/plan_kinematic_path`.
6. The bridge publishes `/isaaclab/planned_trajectory`.
7. Isaac Lab densifies the trajectory and executes it at the simulation control rate.
8. Successful paired red/green episodes are written to LeRobot when `--dataset_dir` is set.

Typical ROS terminals:

```bash
# Terminal 1: MoveIt
cd /home/keuntek/Research/SO-ARM101_MoveIt_IsaacSim
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch so_arm_moveit_config demo.launch.py
```

```bash
# Terminal 2: IsaacLab <-> MoveIt bridge
cd /home/keuntek/Research/SO-ARM101_MoveIt_IsaacSim
source /opt/ros/humble/setup.bash
source install/setup.bash
python scripts/isaaclab_ompl_bridge.py \
  --use-sim-time \
  --group-name arm \
  --pipeline-id ompl \
  --joint-goal-topic /isaaclab/joint_goal \
  --planned-trajectory-topic /isaaclab/planned_trajectory \
  --plan-status-topic /isaaclab/plan_status
```

## Data Generation

This script saves motor-space LeRobot episodes. It samples a fresh layout and records a paired red/green supervision pair only after both colors succeed on the same layout.

### Paired Counterfactual Collection

The main data-generation feature is paired counterfactual supervision. For each accepted scene layout, the collector records two successful episodes:

```text
same robot + same red cube pose + same green cube pose + same bin pose
  + prompt: "place the red block ..."
  -> red trajectory

same robot + same red cube pose + same green cube pose + same bin pose
  + prompt: "place the green block ..."
  -> green trajectory
```

Only the language instruction changes. The visual observation is intentionally held fixed across the pair. This makes the target color a causal input to the policy instead of an incidental correlate of the sampled layout.

Why this is used:

- It prevents layout shortcuts. In an unpaired random dataset, red episodes and green episodes can accidentally occupy different position distributions, letting the policy infer the target from pose priors instead of reading the prompt.
- It creates a direct contrastive signal for instruction following. The same image must map to different action chunks depending on the prompt.
- It keeps the distractor object present in both demonstrations. The policy cannot solve the dataset by learning a single-cube pick behavior.
- It keeps class balance exact at the layout level. Each saved layout contributes one red episode and one green episode.
- It avoids storing half-pairs. If red succeeds but green fails on a layout, the buffered red episode is discarded so the dataset does not accumulate asymmetric supervision.

This is not meant to duplicate the same trajectory many times. The script saves one red/green pair per accepted layout, then samples a new layout. The pair is a counterfactual task contrast, not a repetition multiplier.

The implementation details are:

- `PairedRandomEpisodeScheduler` samples one valid red/green/bin layout and chooses the red/green order.
- `--task-sampling alternate` alternates which color is attempted first by layout id. `--task-sampling random` randomizes the order per layout.
- `--min-cube-cube-distance` and `--min-cube-bin-distance` keep the two cubes and bin separated enough for reliable grasping and visual disambiguation.
- The bin pose is fixed to match the training/evaluation distribution.
- DiffIK reachability precheck rejects layouts that are unlikely to be reachable before spending collection time on them.
- Successful episodes are first buffered in memory. They are written to LeRobot only when both `red` and `green` exist for the same layout.
- `--max-failed-attempts-per-layout-task` resamples a layout if one color repeatedly fails, preventing one bad layout from blocking long collection runs.

Related work and motivation:

- [Language Conditioned Imitation Learning over Unstructured Data](https://arxiv.org/abs/2005.07648) shows why robot policies should be trained on trajectories paired with language so that free-form commands can select different skills from visual observations.
- [Language-Conditioned Imitation Learning for Robot Manipulation Tasks](https://arxiv.org/abs/2010.12083) frames language as a way to reduce ambiguity in manipulation demonstrations, such as specifying which object property or target object matters.
- [Robotic Skill Acquisition via Instruction Augmentation with Vision-Language Models](https://arxiv.org/abs/2211.11736) motivates stronger language coverage for robot demonstration datasets and highlights that language labels are part of the supervision, not just metadata.
- [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817) emphasizes that language-conditioned robot policies benefit from diverse task-agnostic data with consistent task annotations.
- [Grounding Language Plans in Demonstrations Through Counterfactual Perturbations](https://arxiv.org/abs/2403.17124) is not the same algorithm as this collector, but it motivates the same principle: counterfactual perturbations can make the connection between language, state, and physically valid behavior more explicit.

In this project, the paired layout is the smallest practical counterfactual unit: the scene stays fixed, the instruction changes, and the demonstrated target trajectory changes accordingly.

The generated state/action order is:

```text
Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw
```

The first five values are CoRL-style motor-space values fitted from the CoRL2026-CSI SO101 dataset. The gripper is saved as `0..30` motor-space.

Example 200-episode collection:

```bash
cd /home/keuntek/IsaacLab
source /home/keuntek/miniforge3/bin/activate isaacsim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/keuntek/miniforge3/envs/isaacsim/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISTRO=humble

LIVESTREAM=1 ./isaaclab.sh -p \
  scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_green_motor_paired_random_recovery_moveit_phase.py \
  --num_envs 1 \
  --num_episodes 200 \
  --device cpu \
  --enable_cameras \
  --dataset_dir ./dataset/so101_two_cube_green_red_recovery_paired \
  --task-sampling alternate \
  --trajectory-time-scale 1.0
```

Important collection behavior:

- `--num_episodes` counts saved successful episodes, not failed attempts.
- Failed attempts are discarded unless `--save_failed_episodes` is used.
- The bin is fixed at the training pose.
- Red/green cube positions are randomly sampled with spacing constraints.
- `--max-failed-attempts-per-layout-task` prevents one unreachable layout/task from blocking collection forever.
- Recording is 30 Hz in this script. If training a 10 Hz policy, downsample the LeRobot dataset before training.

## SmolVLA Inference

The SmolVLA inference script expects a LeRobot `pretrained_model` directory and evaluates paired prompt swaps.

```bash
cd /home/keuntek/IsaacLab
source /home/keuntek/miniforge3/bin/activate isaacsim

LIVESTREAM=1 ./isaaclab.sh -p \
  scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py \
  --num_envs 1 \
  --num_episodes 10 \
  --device cpu \
  --policy-device cuda \
  --checkpoint /home/keuntek/Research/robotics/outputs/so101_two_cube_green_red_recovery_paired_10hz/checkpoints/040000/pretrained_model \
  --n-action-steps 20 \
  --max_episode_steps 2000 \
  --task-sampling alternate \
  --enable_cameras
```

Use `--task-sampling red` or `--task-sampling green` to evaluate one prompt color repeatedly. Use `alternate` for paired red/green same-layout evaluation.

## GR00T-N1.5 Dataset Conversion

After creating a LeRobot v3 dataset, convert it to the GR00T-N1.5 per-episode layout:

```bash
cd /home/keuntek/IsaacLab
python scripts/tools/convert_lerobot_v3_to_gr00t_n15.py \
  --source ./dataset/so101_two_cube_green_red_recovery_paired_10hz \
  --target ./dataset/so101_two_cube_green_red_recovery_paired_10hz_gr00t
```

The converter keeps:

```text
video.front
video.wrist
state.single_arm
state.gripper
action.single_arm
action.gripper
annotation.human.task_description
```

## GR00T-N1.5 Inference

GR00T runs in a separate Python/CUDA environment as a ZMQ server. Start it first from the Isaac-GR00T repository:

```bash
cd /home/keuntek/Research/robotics/Isaac-GR00T
source /home/keuntek/miniforge3/bin/activate gr00t

python scripts/inference_service.py --server \
  --model-path /home/keuntek/Research/robotics/outputs/so101_two_cube_green_red_gr00t_n15_action_lora/checkpoint-3000 \
  --embodiment-tag new_embodiment \
  --data-config so100_dualcam \
  --denoising-steps 4 \
  --host 0.0.0.0 \
  --port 5555
```

Then run Isaac Lab:

```bash
cd /home/keuntek/IsaacLab
source /home/keuntek/miniforge3/bin/activate isaacsim

LIVESTREAM=1 ./isaaclab.sh -p \
  scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py \
  --num_envs 1 \
  --num_episodes 10 \
  --device cpu \
  --policy-host localhost \
  --policy-port 5555 \
  --policy-fps 10 \
  --n-action-steps 16 \
  --max_episode_steps 2500 \
  --task-sampling alternate \
  --enable_cameras
```

`--n-action-steps` must not exceed the chunk length returned by the GR00T server. With the included `so100_dualcam` data config, the action horizon is 16.

### Evaluation Options

All options default to the original behavior.

- `--layout-mode {training,close,offgrid}`: `training` samples the data-generation grid; `close` places the cubes
  closer than in training (`--close-min-dist`, default 4.5 cm) to stress color grounding; `offgrid` samples positions
  between the training grid cells.
- `--layout-seed N`: fixes the layout sequence, so different policies are compared on identical layouts.
- `--match-dataset-render`: uses the data-generation render settings (FXAA instead of DLSS).
- Each `[Episode N]` line includes grasp diagnostics at the first jaw close (TCP-cube distance, signed height,
  number of close cycles) that `scripts/tools/analyze_paired_log.py` aggregates.
- `--snapshot-out`, `--residual-mode {off,zero,scripted,policy}`, `--residual-policy`: see the residual RL section.
- `--video-dir DIR`, `--video-label TEXT`: save one MP4 per episode from an extra side camera (not part of the policy
  input) with a wrist-camera inset, the prompt, and a marker while the residual acts. Recording renders every 4
  control steps, so rollouts are not bit-identical to runs without video.

### Layout-Mode Evaluation

```bash
export GR00T_REPO=/path/to/Isaac-GR00T GR00T_CKPT=/path/to/gr00t_checkpoint
export GR00T_PYTHON=/path/to/envs/gr00t/bin/python ISAACSIM_PREFIX=/path/to/envs/isaacsim
NUM_EPISODES=80 ./scripts/tools/run_gr00t_layout_modes.sh training close offgrid
```

GR00T-only results (80 episodes each):

| Layout mode | Task success | Pair success | Pairs where the prompt changed the chosen cube | Main failure |
|---|---|---|---|---|
| training | 52.5% | 20.0% | 100% | grasp failed (32/80) |
| close | 48.75% | 25.0% | 86% (5 pairs ignored the prompt, 4 of them picked green) | grasp failed (33/80) |
| offgrid | 46.25% | 17.5% | 100% | grasp failed (30/80), no grasp attempt (12/80) |

Grasp precision, not language grounding, is the dominant failure. In the 80-episode training-layout run used as the
residual baseline, failed grasps close a median 9 mm higher than successful ones, relative to the cube center.

## Residual RL on the Grasp Phase

### Idea

GR00T already chooses the right cube and gets close to it; it mainly fails the last centimeter. Instead of
retraining the VLA or learning pick-and-place from scratch with staged heuristic rewards, a small PPO policy learns
a bounded correction on top of the frozen GR00T action chunks, only around the grasp. This is residual policy learning
([Silver et al. 2018](https://arxiv.org/abs/1812.06298), [Johannink et al. 2019](https://arxiv.org/abs/1812.03201))
applied to a chunked VLA policy, similar to [ResiP](https://arxiv.org/abs/2407.16677) and
[Policy Decorator](https://arxiv.org/abs/2412.13630). RL episodes start from states recorded in the real GR00T loop
([Nair et al. 2018](https://arxiv.org/abs/1709.10089)), so the reward can stay simple.

### Method

- **Trigger.** At a regular GR00T chunk query, the residual window starts when the new chunk contains a jaw close
  and the TCP is above one of the cubes. Collection and deployment use the same trigger function.
- **Window.** 3 s. The base action replays the GR00T chunk with the same 10 Hz zero-order hold as deployment. The policy
  runs at 30 Hz and adds a bounded residual (arm +-0.2 rad, jaw +-1.0). GR00T replans from the resulting state
  when the window ends.
- **Observation (39-D).** Joint positions/velocities, current and 0.3 s-ahead base action relative to the joints,
  grasp cube and other cube relative to the TCP (robot frame), cube lift, last action, window time, time to the
  chunk's close.
- **Lift test.** GR00T lifts only in its next chunk, so in the last 0.7 s the env adds an IK offset that raises the
  gripper by 4 cm. A weak grasp drops the cube here.
- **Reward.** TCP-cube reach, held-and-lifted, success (held with lift > 2 cm at the end), and small penalties on
  the residual magnitude, action rate, and disturbing the other cube. Stage 2 adds a hand-off penalty on the arm
  residual during the lift test.
- **Snapshots.** 331 pre-grasp states from 240 GR00T episodes (`residual_rl/snapshots/`), recorded from 3 layout
  seeds. Seeds 101/102 (216) are used for training; seed 103 (115) is held out.
- **Env fidelity.** With zero residual and no reset noise, the env reproduces 7 of the 8 GR00T successes on a
  25-snapshot check set (27.5% vs. 32% in the GR00T loop).
- **Training.** rsl_rl PPO with 2048 envs on one RTX 3090: 400 iterations (about 65 min), then 300 more with the
  hand-off penalty.

### Reproduce

```bash
cd /path/to/IsaacLab
export GR00T_REPO=/path/to/Isaac-GR00T GR00T_CKPT=/path/to/gr00t_checkpoint
export GR00T_PYTHON=/path/to/envs/gr00t/bin/python ISAACSIM_PREFIX=/path/to/envs/isaacsim

# 1. Record pre-grasp snapshots from GR00T rollouts (already included in residual_rl/snapshots/).
NUM_EPISODES=80 SEEDS="101 102 103" ./scripts/residual_rl/collect_snapshots.sh

# 2. Optional: zero-residual sanity check of the snapshot env.
./isaaclab.sh -p scripts/residual_rl/check_env.py --headless --num_envs 115 --episodes 1 --sequential --no_noise \
  --snapshot_glob residual_rl/snapshots/training_seed103.npz

# 3. Train (stage 1), then fine-tune with the hand-off penalty (stage 2).
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-SO101-ResidualGrasp-Direct-v0 \
  --headless --num_envs 2048 --no_random_initial_episode_length --max_iterations 400 --run_name stage1 \
  "env.snapshot_glob='$PWD/residual_rl/snapshots/training_seed10[12].npz'"
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-SO101-ResidualGrasp-Direct-v0 \
  --headless --num_envs 2048 --no_random_initial_episode_length --max_iterations 300 --run_name stage2_handoff \
  --resume --load_run <stage1 run dir name> --checkpoint model_400.pt env.w_handoff=2.0 \
  "env.snapshot_glob='$PWD/residual_rl/snapshots/training_seed10[12].npz'"

# 4. Export to TorchScript and compare with zero residual on the held-out snapshots.
./isaaclab.sh -p scripts/residual_rl/export_and_eval.py --headless --num_envs 460 --episodes 2 --sequential \
  --checkpoint logs/rsl_rl/so101_residual_grasp/<stage2 run>/model_699.pt \
  --snapshot_glob residual_rl/snapshots/training_seed103.npz
./isaaclab.sh -p scripts/residual_rl/analyze_policy.py --headless --device cpu \
  --policy logs/rsl_rl/so101_residual_grasp/<stage2 run>/exported/policy.pt

# 5. Deployed evaluation in the GR00T loop (same layouts for every mode).
POLICY=residual_rl/policy/policy.pt NUM_EPISODES=80 ./scripts/residual_rl/deploy_eval.sh zero scripted policy

# 6. Paired videos (GR00T only vs. + residual, same layouts), then side-by-side clips of chosen episodes.
NUM_EPISODES=24 ./scripts/residual_rl/record_comparison.sh
python scripts/tools/compose_comparison_video.py --left residual_rl/videos/gr00t_only \
  --right residual_rl/videos/residual_rl --episodes 5 6 7 18 --max-seconds 14 --out docs/residual_rl_comparison.mp4
```

Notes:

- The Hydra glob override must be quoted as shown; `[12]` is otherwise parsed as a list.
- The env enlarges the PhysX GPU collision stack (`2**29`). With the default buffers, 2048 envs drop contacts
  without a crash, which silently breaks grasp physics.
- `--no_random_initial_episode_length` is required: the observation contains the window time, so episode clocks
  must start at zero (`patches/` adds the flag to the rsl_rl train script).
- `residual_rl/policy/policy.pt` is the released stage-2 policy (TorchScript, includes observation normalization).
  `model_699.pt` is the matching rsl_rl checkpoint.

### Deployment Modes

`--residual-mode` in the GR00T inference script:

- `off`: original behavior.
- `zero`: the residual window runs with zero residual. This is the fair baseline because it includes the window's
  chunk replay and lift test.
- `scripted`: a fixed rule that lowers the gripper by 1 cm (`--residual-scripted-dz`).
- `policy`: the learned residual (`--residual-policy path/to/policy.pt`).

### Results

Held-out snapshots (seed 103, 115 snapshots, 2 rollouts each with reset noise):

| | Zero residual | Stage 1 (iter 400) | Stage 2 (iter 699) |
|---|---|---|---|
| Grasp-and-lift success | 29% | 69% | **75%** |
| Snapshots fixed / broken | - | 45 / 0 | 57 / 1 |
| Mean arm residual at hand-off | 0 | 0.050 rad | 0.041 rad |

What the policy changed (no reset noise):

| At the first jaw close | Zero residual | Residual policy |
|---|---|---|
| TCP height relative to cube center (median) | +4.1 mm | -11.0 mm |
| TCP-cube XY error on the 58 rescued snapshots (median) | 20.3 mm | 6.5 mm |

In the GR00T loop, see [Results at a Glance](#results-at-a-glance). The scripted "close 1 cm lower" rule recovers
less than half of the learned policy's gain (+7.5 vs. +18.75 points). The learned residual also corrects XY and the
jaw timing.

**Hand-off shift.** The residual policy almost doubled the number of cubes lifted within the window (33 -> 64 of 80
episodes), but only 75% of those were then completed by GR00T, versus 91% in `zero` mode. The extra failures
are mostly cubes that GR00T alone would not have grasped. GR00T resumes from a state its own rollouts rarely reach and
opens the jaw ~6 cm before the bin. Cube location and grasp depth do not separate these failures from successes;
the arm residual left at the hand-off does matter. Penalizing it raised GR00T's completion rate after hand-off to 85% (55 of 65).

Limitations: simulation only; one 80-episode run per condition on one layout seed; the GR00T checkpoint is not
included (see Notes).

## Notes

- Datasets and checkpoints are not included in this repository.
- The bin USD is loaded from Isaac Lab Nucleus assets: `Mimic/nut_pour_task/nut_pour_assets/sorting_bin_blue.usd`.
- The green cube is internally still named `blue_cube` in the environment cfg for compatibility with earlier scripts.
- The scripts use top and wrist/gripper cameras and hide debug markers during dataset recording.
- GR00T inference requires `pyzmq` in the Isaac Sim Python environment.
- The GR00T-N1.5 checkpoint used for the evaluation and residual RL results was fine-tuned for 5000 steps with the
  visual encoder, projector, and diffusion action head trainable and the LLM frozen
  (`tune_visual/tune_projector/tune_diffusion_model=true`, `tune_llm=false`, `so100_dualcam`, action horizon 16).
- The residual policy is tied to that GR00T checkpoint: its snapshots and base actions come from that policy.
