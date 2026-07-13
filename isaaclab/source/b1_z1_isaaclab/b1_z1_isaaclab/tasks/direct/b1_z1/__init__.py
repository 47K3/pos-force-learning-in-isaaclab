"""Gymnasium registration for the B1+Z1 compliance task."""

import gymnasium as gym

TASK_ID = "Isaac-B1-Z1-Compliance-Direct-v0"

gym.register(
    id=TASK_ID,
    entry_point="b1_z1_isaaclab.tasks.direct.b1_z1.b1_z1_env:B1Z1ComplianceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "b1_z1_isaaclab.tasks.direct.b1_z1.b1_z1_env_cfg:B1Z1ComplianceEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "b1_z1_isaaclab.tasks.direct.b1_z1.agents.rsl_rl_ppo_cfg:B1Z1PPORunnerCfg"
        ),
    },
)

__all__ = ["TASK_ID"]

