# IsaacLab SO101 Two-Cube Pick-and-Place

This repository contains the project-specific files for a single SO101 arm task-conditioned two-cube pick-and-place experiment in Isaac Lab.

The task places one SO101 arm, a red cube, a green cube, and a fixed bin in the scene. A language-conditioned policy must pick the cube named by the task prompt and place it in the bin. The repository focuses on paired red/green data generation and inference with SmolVLA or GR00T-N1.5.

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
```

The old red/blue, non-paired, oblique-45, and intermediate diagnostic scripts are intentionally not included.

## File Roles

- `so101_two_cube_choice_env_cfg.py`: Isaac Lab ManagerBasedEnv configuration for the single SO101 two-cube scene.
- `so_arm101.py`: SO101 articulation asset configuration. It loads `SO-ARM101-USD-NO-CAMERA.usd`.
- `pick_and_place_so101_two_cube_choice_green_motor_paired_random_recovery_moveit_phase.py`: teacher/data-generation script. It uses DiffIK for pose-to-joint proposals and ROS2/MoveIt for joint-space path planning.
- `pick_and_place_so101_two_cube_choice_smolvla_green_red_10hz_paired_inference.py`: paired SmolVLA inference/evaluation script.
- `pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py`: paired GR00T-N1.5 inference/evaluation script using an external ZMQ inference server.
- `convert_lerobot_v3_to_gr00t_n15.py`: narrow converter from the generated LeRobot v3 dataset layout to the per-episode GR00T-N1.5 dataset layout.

## Setup

Start from a working Isaac Lab installation. From the root of this repository:

```bash
rsync -a assets/ /home/keuntek/IsaacLab/assets/
rsync -a source/ /home/keuntek/IsaacLab/source/
rsync -a scripts/ /home/keuntek/IsaacLab/scripts/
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

## Notes

- Datasets and checkpoints are not included in this repository.
- The bin USD is loaded from Isaac Lab Nucleus assets: `Mimic/nut_pour_task/nut_pour_assets/sorting_bin_blue.usd`.
- The green cube is internally still named `blue_cube` in the environment cfg for compatibility with earlier scripts.
- The scripts use top and wrist/gripper cameras and hide debug markers during dataset recording.
- GR00T inference requires `pyzmq` in the Isaac Sim Python environment.
