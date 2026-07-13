"""Quantitatively evaluate a migrated B1+Z1 policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--mode", choices=["mixed", "position", "force"], default="mixed")
    parser.add_argument("--output", type=Path, default=None)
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
        raise FileNotFoundError(f"Missing JIT checkpoint files under {checkpoint_dir.resolve()}")
    adaptation = torch.jit.load(str(adaptation_path), map_location=device).eval()
    body = torch.jit.load(str(body_path), map_location=device).eval()

    def policy(history: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            latent = adaptation(history)
            return body(torch.cat([history, latent], dim=-1))

    return policy


def main():
    cfg = B1Z1ComplianceEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.add_observation_noise = False
    env = gym.make(TASK_ID, cfg=cfg)
    policy = load_policy(args.checkpoint_dir, args.device)
    observations, _ = env.reset()

    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    completed = 0
    failures = 0
    steps = 0
    try:
        while completed < args.episodes:
            if args.mode != "mixed":
                env.unwrapped.commands[:, 22] = float(args.mode == "force")
            actions = policy(observations["policy"])
            observations, _, terminated, truncated, _ = env.step(actions)
            metrics = env.unwrapped.evaluation_metrics
            mode_force = env.unwrapped.commands[:, 22] > 0.5
            for name, values in metrics.items():
                if name.startswith("force_"):
                    mask = mode_force
                elif name.startswith("gripper_pos"):
                    mask = ~mode_force
                else:
                    mask = torch.ones_like(mode_force)
                if torch.any(mask):
                    sums[name] = sums.get(name, 0.0) + values[mask].sum().item()
                    counts[name] = counts.get(name, 0) + int(mask.sum().item())
            done = terminated | truncated
            completed += int(done.sum().item())
            failures += int(terminated.sum().item())
            steps += 1

        result = {name: sums[name] / max(1, counts[name]) for name in sorted(sums)}
        result.update(
            {
                "episodes": completed,
                "failure_rate": failures / max(1, completed),
                "success_rate": 1.0 - failures / max(1, completed),
                "mode": args.mode,
                "simulation_steps": steps,
            }
        )
        output = json.dumps(result, indent=2, sort_keys=True)
        print(output)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
