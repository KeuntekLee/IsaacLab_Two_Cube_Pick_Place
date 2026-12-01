# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO101 residual grasp on top of frozen GR00T action chunks."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-SO101-ResidualGrasp-Direct-v0",
    entry_point=f"{__name__}.residual_grasp_env:SO101ResidualGraspEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.residual_grasp_env:SO101ResidualGraspEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101ResidualGraspPPORunnerCfg",
    },
)
