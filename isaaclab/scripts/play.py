"""Run a migrated B1+Z1 JIT policy in Isaac Lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=9)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--mode", choices=["mixed", "position", "force"], default="mixed")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args = parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
MIGRATION_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(MIGRATION_ROOT / "source" / "b1_z1_isaaclab"))

from b1_z1_isaaclab import TASK_ID
from b1_z1_isaaclab.tasks.direct.b1_z1.b1_z1_env_cfg import B1Z1ComplianceEnvCfg


def load_policy(checkpoint_dir: Path, device: str):
    adaptation_path = checkpoint_dir / "adaptation_module_latest.jit"
    body_path = checkpoint_dir / "body_latest.jit"
    if not adaptation_path.is_file() or not body_path.is_file():
        raise FileNotFoundError(
            f"Expected {adaptation_path.name} and {body_path.name} under {checkpoint_dir.resolve()}"
        )
    adaptation = torch.jit.load(str(adaptation_path), map_location=device).eval()
    body = torch.jit.load(str(body_path), map_location=device).eval()

    def policy(observation_history: torch.Tensor) -> torch.Tensor:
        latent = adaptation(observation_history)
        return body(torch.cat([observation_history, latent], dim=-1))

    return policy


def main():
    cfg = B1Z1ComplianceEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.add_observation_noise = False
    env = gym.make(TASK_ID, cfg=cfg)
    policy = load_policy(args.checkpoint_dir, args.device)
    observations, _ = env.reset()
    if args.mode != "mixed":
        env.unwrapped.commands[:, 22] = float(args.mode == "force")
    try:
        for _ in range(args.steps):
            with torch.inference_mode():
                actions = policy(observations["policy"])
            observations, _, _, _, _ = env.step(actions)
            if args.mode != "mixed":
                env.unwrapped.commands[:, 22] = float(args.mode == "force")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
