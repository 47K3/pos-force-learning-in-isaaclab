"""Train the migrated Isaac Lab environment with the original PPO+CSE architecture."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=4000)
    parser.add_argument("--max_iterations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--wandb_project", default="b1-loco-z1-manip-isaaclab")
    parser.add_argument("--wandb_group", default="wbc")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--save_interval", type=int, default=400)
    parser.add_argument("--resume", type=Path, default=None, help="Full ac_weights_*.pt checkpoint to resume from")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args = parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import wandb

SCRIPT_DIR = Path(__file__).resolve().parent
MIGRATION_ROOT = SCRIPT_DIR.parent
REPOSITORY_ROOT = MIGRATION_ROOT.parent
sys.path.insert(0, str(MIGRATION_ROOT / "source" / "b1_z1_isaaclab"))
sys.path.insert(0, str(REPOSITORY_ROOT))

from b1_gym_learn.ppo_cse import Runner, RunnerArgs
from b1_gym_learn.ppo_cse.actor_critic import AC_Args
from b1_gym_learn.ppo_cse.ppo import PPO_Args
from b1_z1_isaaclab import TASK_ID
from b1_z1_isaaclab.legacy_runner_adapter import LegacyRunnerAdapter
from b1_z1_isaaclab.tasks.direct.b1_z1.b1_z1_env_cfg import B1Z1ComplianceEnvCfg


def main():
    torch.manual_seed(args.seed)
    cfg = B1Z1ComplianceEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed

    AC_Args.actor_hidden_dims = [512, 256, 128]
    AC_Args.critic_hidden_dims = [512, 256, 128]
    AC_Args.adaptation_module_branch_hidden_dims = [256, 128]
    AC_Args.adaptation_labels = [
        "motion_loss", "dynamics_loss", "force_loss", "friction_loss",
        "gripper_pos_loss", "gripper_target_pos_loss",
    ]
    AC_Args.adaptation_dims = [3, 3, 3, 1, 3, 3]
    AC_Args.adaptation_weights = [1.0, 1.0, 0.05, 1.0, 10.0, 1.0]
    AC_Args.init_noise_std = 1.0

    PPO_Args.entropy_coef = 0.005
    PPO_Args.learning_rate = 1.0e-3
    PPO_Args.adaptation_module_learning_rate = 1.0e-3
    PPO_Args.num_learning_epochs = 5
    PPO_Args.num_mini_batches = 4
    RunnerArgs.num_steps_per_env = 48
    RunnerArgs.save_interval = args.save_interval
    RunnerArgs.save_video_interval = 0

    gym_env = gym.make(TASK_ID, cfg=cfg)
    env = LegacyRunnerAdapter(gym_env)
    wandb.init(
        project=args.wandb_project,
        group=args.wandb_group,
        name=args.run_name,
        config={"task": TASK_ID, "num_envs": args.num_envs, "seed": args.seed, "isaac_lab": "2.3.x"},
    )
    try:
        runner = Runner(env, device=args.device)
        if args.resume is not None:
            state_dict = torch.load(args.resume, map_location=args.device)
            runner.alg.actor_critic.load_state_dict(state_dict)
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True, eval_freq=100)
    finally:
        env.close()
        wandb.finish()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
