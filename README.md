# IsaacLab SO101 Two-Cube Pick-and-Place: GR00T-N1.5, RLDX-1.1, and Residual RL

Language-conditioned pick-and-place in Isaac Lab. One SO101 arm, a red cube, a green cube, a fixed bin, and a prompt
that names the cube to place ("Pick the green cube and place it in the bin.").

The repository covers the whole pipeline:

1. **Paired counterfactual data generation.** A DiffIK + ROS2/MoveIt teacher records red and green demonstrations
   on the same layout, so only the prompt differs within a pair.
2. **VLA fine-tuning.** GR00T-N1.5 (and SmolVLA) are trained on that data with the upstream repositories; this
   repository provides the dataset converter and the inference/evaluation scripts. RLDX-1.1 is fine-tuned with LoRA
   on the same data (training script included, checkpoint on Hugging Face).
3. **Failure diagnosis.** Paired evaluation tools show that GR00T's failures are mostly grasp precision, not color
   grounding.
4. **Residual RL.** A small PPO policy corrects GR00T's action chunks during the grasp.
5. **In-loop evaluation.** The same layouts and prompts are run with and without the residual policy.

```mermaid
flowchart LR
  A["MoveIt teacher<br/>paired red/green demos"] --> B["GR00T-N1.5 fine-tune<br/>(upstream Isaac-GR00T)"]
  B --> C["Paired eval<br/>failure diagnosis"]
  C --> D["Pre-grasp snapshots<br/>from GR00T rollouts"]
  D --> E["PPO residual policy<br/>(GR00T frozen)"]
  E --> F["In-loop eval<br/>GR00T + residual"]
```

**Two ways to fix GR00T's grasp failures.** (a) Residual RL, below, leaves GR00T frozen. (b) A LoRA fine-tune of
[RLDX-1.1](https://huggingface.co/RLWRLD/RLDX-1.1-PT) on the same 300 demonstrations reaches 88.75% task and 77.5%
pair success on the same layouts ([RLDX-1.1 LoRA Fine-Tune](#rldx-11-lora-fine-tune)).

**In the residual RL stage the VLA itself is not modified.** GR00T-N1.5 weights stay frozen. RL trains a separate ~110k-parameter MLP
(39-D state in, 6 joint corrections out) that is active only for 3 s around each grasp attempt. In the paired
evaluation this raises task success from 52.5% to 71.25% and pair success from 25% to 47.5%.

## Contents

- [Results at a Glance](#results-at-a-glance)
- [Requirements and Model Availability](#requirements-and-model-availability)
- [Setup](#setup)
- [Repository Layout](#repository-layout)
- [Common Isaac Lab Environment](#common-isaac-lab-environment), [ROS2 / MoveIt Bridge](#ros2--moveit-bridge),
  [Data Generation](#data-generation)
- [SmolVLA Inference](#smolvla-inference)
- [GR00T-N1.5 Dataset Conversion](#gr00t-n15-dataset-conversion)
- [GR00T-N1.5 Inference and Evaluation](#gr00t-n15-inference-and-evaluation)
- [Residual RL on the Grasp Phase](#residual-rl-on-the-grasp-phase)
- [RLDX-1.1 LoRA Fine-Tune](#rldx-11-lora-fine-tune)
- [Future Work](#future-work)
- [Notes](#notes)

## Results at a Glance

![GR00T-N1.5 alone vs. GR00T-N1.5 with the residual grasp policy on the same layout and prompt](docs/residual_rl_comparison.gif)

Same layout and prompt. Left: GR00T-N1.5 alone closes the jaw above the cube and lifts an empty gripper. Right: the
residual policy acts during the orange-labeled window, the grasp holds, and GR00T completes the placement. More
episodes, including both prompts on one layout: [docs/residual_rl_comparison.mp4](docs/residual_rl_comparison.mp4)
(4 episodes, 56 s). The clips are episodes where the two runs differ; in that 24-episode recording GR00T alone
succeeded 9 times and with the residual 18 times.

![GR00T-N1.5 alone vs. the RLDX-1.1 LoRA fine-tune on the same layout and prompt](docs/rldx_comparison.gif)

Same recording setup with a different VLA instead of the residual. Left: GR00T-N1.5 alone closes the jaw but misses the
red cube. Right: the RLDX-1.1 LoRA fine-tune (no RL) grasps it and places it in the bin. More episodes, including
both prompts on one layout: [docs/rldx_comparison.mp4](docs/rldx_comparison.mp4) (4 episodes). On the same 24
episodes RLDX succeeded 18 times (7 of 12 pairs), GR00T alone 9 times (1 of 12 pairs).

![Paired evaluation: GR00T-N1.5 with and without the residual grasp policy, and the RLDX-1.1 LoRA fine-tune](docs/results.png)

| Same 40 layouts x {red, green} prompt | GR00T only (zero residual)* | + scripted -1 cm | + PPO residual | + PPO residual, hand-off penalty |
|---|---|---|---|---|
| Task success | 52.5% | 60.0% | 67.5% | **71.25%** |
| Pair success (both colors) | 25.0% | 30.0% | 45.0% | **47.5%** |
| Grasp failures | 31 | 28 | 8 | 9 |
| Lifted, then released short of the bin | 2 | 2 | 16 | 10 |
| Pairs where the prompt changed the chosen cube | 97% | 97% | 100% | 100% |

\* `--residual-mode zero`: the grasp window runs with a zero residual, i.e. GR00T's own chunk plus the same 4 cm lift
test, so all columns share the same control flow. Plain GR00T without the window (`off`) on the same layouts gave
52.5% task and 22.5% pair success.

- GR00T-only failures are mostly grasp precision: the jaw closes too high above the cube center or misses in XY.
  Color grounding errors appear only when the two cubes are closer than ~6.5 cm.
- The residual policy learned exactly that correction. On held-out snapshots it closes the jaw 11 mm below the cube
  center instead of 4 mm above it (medians), and cuts the XY error of rescued grasps from 20 mm to 6.5 mm.
- Handing control back to GR00T is the remaining bottleneck: some rescued grasps are released before the bin.
  Penalizing the arm residual at hand-off reduced these failures from 16 to 10.
- Each condition is one 80-episode run on one layout seed, so differences of a few points are within run-to-run
  variation.

Same 80 episodes with a different VLA instead of a residual:

| Same 40 layouts x {red, green} prompt | GR00T-N1.5 (plain) | GR00T-N1.5 + PPO residual | RLDX-1.1 LoRA (8k steps) |
|---|---|---|---|
| Task success | 52.5% | 71.25% | **88.75%** |
| Pair success (both colors) | 22.5% | 47.5% | **77.5%** |
| Grasp failures | 29 | 9 | **6** |

The RLDX-1.1 fine-tune uses the same 300 demonstrations as GR00T-N1.5 and no RL; details and the checkpoint sweep are
in [RLDX-1.1 LoRA Fine-Tune](#rldx-11-lora-fine-tune).

## Requirements and Model Availability

Tested with:

| Component | Version |
|---|---|
| Isaac Sim | 5.1.0 |
| Isaac Lab | 2.3.2 |
| rsl-rl-lib | 5.0.1 (residual RL training) |
| PyTorch | 2.7.0 (CUDA 12.8) |
| GPU | 1x RTX 3090 (24 GB): GR00T server + 3 Isaac Lab clients, or 2048-env PPO training |
| GR00T | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) N1.5 in its own Python env, served over ZMQ |
| RLDX | [RLDX-1](https://github.com/RLWRLD/RLDX-1/tree/v1.1.0) v1.1.0 in its own uv env, served over ZMQ |
| Data generation | ROS2 Humble + MoveIt ([SO-ARM101_MoveIt_IsaacSim](https://github.com/MuammerBay/SO-ARM101_MoveIt_IsaacSim)) |

| Artifact | In this repository |
|---|---|
| Residual policy (`residual_rl/policy/policy.pt`, TorchScript) | yes |
| Pre-grasp snapshots used for RL (`residual_rl/snapshots/`) | yes |
| Generated datasets | no |
| Fine-tuned GR00T-N1.5 checkpoint (7.1 GB) | **no, not yet published** |
| Fine-tuned RLDX-1.1 LoRA checkpoint (13 GB) | on Hugging Face: [HAEILx/RLDX-1.1-FT-SO101-TwoCube-LoRA](https://huggingface.co/HAEILx/RLDX-1.1-FT-SO101-TwoCube-LoRA) |
| Two-cube training dataset (10 Hz, GR00T layout) | on Hugging Face: [HAEILx/isaaclab_two_cube_counterfactual_gr00t](https://huggingface.co/datasets/HAEILx/isaaclab_two_cube_counterfactual_gr00t) |

The residual policy only works on top of the GR00T checkpoint it was trained with; its snapshots and base actions
come from that policy (training details in [Notes](#notes)). Reproducing the residual results therefore needs that
checkpoint, or retraining the residual against your own GR00T fine-tune with the same scripts.

## Setup

This is not a full Isaac Lab fork. Overlay these files onto an existing Isaac Lab checkout. The commands below use
these placeholders:

```bash
export ISAACLAB_ROOT=/path/to/IsaacLab                       # Isaac Lab checkout
export ISAACSIM_PREFIX=/path/to/miniforge3/envs/isaacsim     # conda env with Isaac Sim / Isaac Lab
export MOVEIT_WS=/path/to/SO-ARM101_MoveIt_IsaacSim          # ROS2 MoveIt workspace (data generation only)
export GR00T_REPO=/path/to/Isaac-GR00T                       # GR00T inference server
export GR00T_PYTHON=/path/to/miniforge3/envs/gr00t/bin/python
export GR00T_CKPT=/path/to/gr00t_n15_checkpoint
```

From the root of this repository:

```bash
for d in assets source scripts residual_rl; do rsync -a "$d/" "$ISAACLAB_ROOT/$d/"; done
# Residual RL training only: adds --no_random_initial_episode_length to the rsl_rl train script.
git -C "$ISAACLAB_ROOT" apply "$PWD/patches/rsl_rl_train_no_random_initial_episode_length.patch"
```

The robot asset is loaded from `$ISAACLAB_ROOT/assets/robots`; set `SO101_ASSET_ROOT` to use another directory.
All scripts are launched from `$ISAACLAB_ROOT` with `./isaaclab.sh`. The GR00T helper scripts read `GR00T_REPO`,
`GR00T_CKPT`, `GR00T_PYTHON`, and `ISAACSIM_PREFIX` (see `scripts/tools/gr00t_server_env.sh`).

## Repository Layout

Scene and robot:

- `assets/robots/SO-ARM101-USD-NO-CAMERA.usd`, `source/isaaclab_assets/isaaclab_assets/robots/so_arm101.py`:
  SO101 asset and articulation config.
- `scripts/environments/state_machine/bimanual_config/so101_two_cube_choice_env_cfg.py`: ManagerBasedEnv config
  of the single-arm two-cube scene.

Data generation and VLA inference:

- `scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_green_motor_paired_random_recovery_moveit_phase.py`:
  teacher / data generation (DiffIK pose-to-joint proposals, ROS2/MoveIt joint-space planning, paired LeRobot output).
- `scripts/tools/convert_lerobot_v3_to_gr00t_n15.py`: LeRobot v3 to per-episode GR00T-N1.5 dataset layout.
- `scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py`:
  paired SmolVLA inference.
- `scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py`: paired GR00T-N1.5
  inference over ZMQ, with layout modes, grasp diagnostics, snapshot recording, residual deployment, and video.

RLDX-1.1:

- `scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_rldx_inference.py`: copy of the GR00T
  paired inference script with only the policy I/O swapped (same layouts, metrics, and log format).
- `scripts/rldx/so101_two_cube_config.py`: RLDX modality config for the dataset (`GENERAL_EMBODIMENT` slot).
- `scripts/rldx/train_lora.sh`, `scripts/rldx/eval_ckpts.sh`: LoRA training and the checkpoint evaluation loop.
- `scripts/rldx/record_videos.sh`: RLDX rollout videos on the same layouts as the GR00T recordings.

Evaluation tools (`scripts/tools/`):

- `analyze_paired_log.py`: GR00T inference log to a JSON summary (success / pair success, failure categories,
  prompt sensitivity, milestone timing, grasp geometry at the first jaw close).
- `run_gr00t_layout_modes.sh`, `gr00t_server_env.sh`: one GR00T server, several layout modes; shared server settings.
- `compose_comparison_video.py`: two runs' per-episode videos side by side (MP4, optional GIF).
- `plot_results.py`: the results figure in `docs/results.png`.

Residual RL:

- `source/isaaclab_tasks/isaaclab_tasks/direct/so101_residual_grasp/`: DirectRLEnv
  `Isaac-SO101-ResidualGrasp-Direct-v0` and its rsl_rl PPO config.
- `scripts/residual_rl/`: `collect_snapshots.sh`, `check_env.py`, `export_and_eval.py`, `analyze_policy.py`,
  `deploy_eval.sh`, `record_comparison.sh`.
- `residual_rl/snapshots/training_seed{101,102,103}.npz`: pre-grasp states recorded in the GR00T loop.
- `residual_rl/policy/`: `policy.pt` (TorchScript actor + observation normalizer, used for deployment),
  `model_699.pt` (full rsl_rl checkpoint: actor, critic, optimizer; for resuming or re-exporting), `params/` (training
  config).
- `patches/rsl_rl_train_no_random_initial_episode_length.patch`.
- `docs/`: result figure and comparison videos.

The old red/blue, non-paired, oblique-45, and intermediate diagnostic scripts are intentionally not included.

## Common Isaac Lab Environment

Use the Isaac Sim conda environment and ROS2 bridge exports before running Isaac Lab scripts that interact with ROS2:

```bash
cd "$ISAACLAB_ROOT"
conda activate isaacsim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$ISAACSIM_PREFIX/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISTRO=humble
export PYTHONUNBUFFERED=1
```

## ROS2 / MoveIt Bridge

The data-generation script does not plan trajectories internally. It publishes joint planning requests to ROS2 and waits for planned trajectories from the MoveIt bridge.

External workspace:

```text
$MOVEIT_WS  (e.g. a clone of SO-ARM101_MoveIt_IsaacSim)
```

That workspace was originally cloned from `MuammerBay/SO-ARM101_MoveIt_IsaacSim`. The project-specific IsaacLab bridge script is:

```text
$MOVEIT_WS/scripts/isaaclab_ompl_bridge.py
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
cd "$MOVEIT_WS"
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch so_arm_moveit_config demo.launch.py
```

```bash
# Terminal 2: IsaacLab <-> MoveIt bridge
cd "$MOVEIT_WS"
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
cd "$ISAACLAB_ROOT"
conda activate isaacsim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$ISAACSIM_PREFIX/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib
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
SmolVLA was an earlier baseline; the evaluation and residual RL results in this README use GR00T-N1.5.

```bash
cd "$ISAACLAB_ROOT"
conda activate isaacsim

LIVESTREAM=1 ./isaaclab.sh -p \
  scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py \
  --num_envs 1 \
  --num_episodes 10 \
  --device cpu \
  --policy-device cuda \
  --checkpoint /path/to/smolvla_run/checkpoints/040000/pretrained_model \
  --n-action-steps 20 \
  --max_episode_steps 2000 \
  --task-sampling alternate \
  --enable_cameras
```

Use `--task-sampling red` or `--task-sampling green` to evaluate one prompt color repeatedly. Use `alternate` for paired red/green same-layout evaluation.

## GR00T-N1.5 Dataset Conversion

After creating a LeRobot v3 dataset, convert it to the GR00T-N1.5 per-episode layout:

```bash
cd "$ISAACLAB_ROOT"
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

## GR00T-N1.5 Inference and Evaluation

GR00T runs in a separate Python/CUDA environment as a ZMQ server. Start it first from the Isaac-GR00T repository:

```bash
cd "$GR00T_REPO"
conda activate gr00t

python scripts/inference_service.py --server \
  --model-path "$GR00T_CKPT" \
  --embodiment-tag new_embodiment \
  --data-config so100_dualcam \
  --denoising-steps 4 \
  --host 0.0.0.0 \
  --port 5555
```

The results in this README were produced with the checkpoint described in [Notes](#notes).

Then run Isaac Lab:

```bash
cd "$ISAACLAB_ROOT"
conda activate isaacsim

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
# With the Setup placeholders exported:
NUM_EPISODES=80 ./scripts/tools/run_gr00t_layout_modes.sh training close offgrid
```

GR00T-only results (plain GR00T, `--residual-mode off`, 80 episodes each, layouts not seeded, so the numbers differ
slightly from the seed-7 table in [Results at a Glance](#results-at-a-glance)):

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
# From $ISAACLAB_ROOT, with the Setup placeholders exported.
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
the arm residual left at the hand-off does matter. Penalizing it raised GR00T's completion rate after hand-off to
85% (55 of 65).

Limitations: simulation only; one 80-episode run per condition on one layout seed; the residual acts in a fixed 3 s
window and cannot fix color grounding; the GR00T checkpoint is not published yet (see
[Requirements and Model Availability](#requirements-and-model-availability)).

## RLDX-1.1 LoRA Fine-Tune

[RLDX-1.1-PT](https://huggingface.co/RLWRLD/RLDX-1.1-PT) is a 6.6B VLA (Qwen3-VL backbone + a multi-stream
flow-matching action transformer, MSAT) that takes 4 video frames per camera. Its pre-trained heads only cover
OXE robots, so a new embodiment needs fine-tuning; full fine-tuning does not fit a 24 GB GPU. Here the LLM stays
frozen and only LoRA adapters on the action model train (rank 16, 86M trainable parameters, batch 8,
~18.5 GiB peak, ~0.8 s/step on an RTX 3090).

Data and I/O are the GR00T ones: the same converted 10 Hz dataset (300 episodes, 45,937 frames), top (`front`) and
wrist cameras, 5 arm joints + gripper in CoRL motor units, 16-step absolute action chunks. Video uses 4 frames at
10 Hz step offsets [-6, -4, -2, 0].

### Results

Paired evaluation on the same 40 layouts x {red, green} prompts as the GR00T baseline (layout seed 7, 80 episodes,
30 s limit):

| Policy | Task success | Pair success | Red / green | Grasp failures | Prompt changed the chosen cube |
|---|---|---|---|---|---|
| GR00T-N1.5 (5k steps) | 52.5% | 22.5% | - | 29 | 94% (34/36) |
| RLDX-1.1 LoRA, 4k steps (0.7 epochs) | 47.5% | 20.0% | 55 / 40% | 37 | 95% (36/38) |
| **RLDX-1.1 LoRA, 8k steps (1.4 epochs)** | **88.75%** | **77.5%** | 85 / 92.5% | **6** | **100% (38/38)** |
| RLDX-1.1 LoRA, 12k steps (2.1 epochs) | 78.75% | 65.0% | 70 / 87.5% | 16 | 100% (39/39) |

- 8k vs. GR00T on the same episodes: 34 solved only by RLDX, 5 only by GR00T (exact McNemar p < 0.0001).
- 8k vs. 12k: 14 vs. 6 discordant episodes (p = 0.12). Training loss kept falling after 8k, but the extra steps did
  not help closed-loop success; the difference is not significant at n = 80.
- RLDX's remaining failures are the same kind as GR00T's (grasp precision: the jaw closes slightly above the cube),
  just much rarer. No color-grounding errors at 8k or 12k.
- The released checkpoint is step 8000.

### Reproduce

```bash
# Train (RLDX-1 checkout with its uv env; RLDX-1.1-PT weights; dataset from Hugging Face).
RLDX_REPO=/path/to/RLDX-1 RLDX_BASE=/path/to/RLDX-1.1-PT \
  DATASET=/path/to/isaaclab_two_cube_counterfactual_gr00t OUT=/path/to/rldx_runs \
  ./scripts/rldx/train_lora.sh 12000 4000

# Or download the released checkpoint.
huggingface-cli download HAEILx/RLDX-1.1-FT-SO101-TwoCube-LoRA --local-dir RLDX-1.1-FT-SO101-TwoCube-LoRA

# Paired evaluation (starts and stops one RLDX server per checkpoint).
RLDX_REPO=/path/to/RLDX-1 ISAACSIM_PREFIX=$ISAACSIM_PREFIX \
  ./scripts/rldx/eval_ckpts.sh /path/to/RLDX-1.1-FT-SO101-TwoCube-LoRA

# Videos on the GR00T recording layouts, then GR00T only vs. RLDX side by side.
RLDX_REPO=/path/to/RLDX-1 ISAACSIM_PREFIX=$ISAACSIM_PREFIX CKPT=/path/to/RLDX-1.1-FT-SO101-TwoCube-LoRA \
  LABEL="RLDX-1.1 LoRA (8k)" ./scripts/rldx/record_videos.sh
python scripts/tools/compose_comparison_video.py --left residual_rl/videos/gr00t_only \
  --right residual_rl/videos/rldx_lora --episodes 1 2 16 18 --max-seconds 14 --out docs/rldx_comparison.mp4
```

To run the client against a server you started yourself:

```bash
cd "$RLDX_REPO"
uv run python rldx/eval/run_rldx_server.py --model-path /path/to/RLDX-1.1-FT-SO101-TwoCube-LoRA \
  --embodiment-tag GENERAL_EMBODIMENT --port 5557 --runtime-profile eager

cd "$ISAACLAB_ROOT"
./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_rldx_inference.py \
  --headless --enable_cameras --num_episodes 80 --task-sampling alternate --max_episode_steps 3600 \
  --layout-mode training --layout-seed 7 --policy-port 5557
```

Notes:

- The server needs ~14.7 GB of GPU memory (~125 ms per query on an RTX 3090), so one Isaac Lab client fits next to it.
- RLDX's video decoding uses torchcodec, which needs FFmpeg shared libraries on `LD_LIBRARY_PATH` for training.
- Gradient accumulation > 1 runs out of memory on 24 GB (ZeRO-2); keep batch 8 with accumulation 1.
- The checkpoint is licensed under the RLWRLD Model License v2.0 (non-commercial, share-alike), inherited from
  RLDX-1.1-PT. The code in this repository keeps its own license.

## Future Work

- **Distill the residual back into the VLA.** Collect successful GR00T + residual rollouts and fine-tune GR00T on
  them (as in [RLDG](https://arxiv.org/abs/2412.09858)), so a single model grasps precisely and the hand-off problem
  disappears.
- **Steer GR00T instead of adding to it.** Learn the flow-matching noise with RL
  ([DSRL](https://arxiv.org/abs/2506.15799)), which keeps actions on GR00T's own action manifold.
- **Cover the rest of the task.** Extend the residual window through transport and release, and target the
  close-cube color grounding errors.

## Notes

- Datasets and the GR00T / SmolVLA checkpoints are not included in this repository. The RLDX-1.1 checkpoint and the
  two-cube GR00T-layout dataset are on Hugging Face (see [Requirements and Model Availability](#requirements-and-model-availability)).
- The bin USD is loaded from Isaac Lab Nucleus assets: `Mimic/nut_pour_task/nut_pour_assets/sorting_bin_blue.usd`.
- The green cube is internally still named `blue_cube` in the environment cfg for compatibility with earlier scripts.
- The scripts use top and wrist/gripper cameras and hide debug markers during dataset recording.
- GR00T inference requires `pyzmq` in the Isaac Sim Python environment.
- The GR00T-N1.5 checkpoint used for the evaluation and residual RL results was fine-tuned for 5000 steps with the
  visual encoder, projector, and diffusion action head trainable and the LLM frozen
  (`tune_visual/tune_projector/tune_diffusion_model=true`, `tune_llm=false`, `so100_dualcam`, action horizon 16).
- The residual policy is tied to that GR00T checkpoint: its snapshots and base actions come from that policy.
