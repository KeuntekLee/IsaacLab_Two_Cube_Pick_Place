"""RLDX modality config for the SO101 red/green two-cube dataset (GR00T-style LeRobot, 10 Hz, CoRL motor units).

Dataset: dataset/so101_two_cube_green_red_recovery_paired_10hz_gr00t (meta/modality.json: single_arm 0:5, gripper 5:6,
video front=observation.images.top, wrist=observation.images.gripper, annotation human.task_description).
Video delta_indices stay [0]; the launcher expands them with --video-length / --video-stride.
"""

from rldx.configs.data.embodiment_configs import register_modality_config
from rldx.data.embodiment_tags import EmbodimentTag
from rldx.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

_ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

so101_two_cube_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["single_arm", "gripper"]),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=["single_arm", "gripper"],
        action_configs=[_ABS, _ABS],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(so101_two_cube_config, EmbodimentTag.GENERAL_EMBODIMENT)
