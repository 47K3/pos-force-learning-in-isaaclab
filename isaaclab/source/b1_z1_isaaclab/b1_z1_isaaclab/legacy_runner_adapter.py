"""Adapter from Gymnasium's Isaac Lab API to the repository's PPO+CSE runner."""

from __future__ import annotations

import torch


class LegacyRunnerAdapter:
    """Expose the tensor interface expected by ``b1_gym_learn.ppo_cse.Runner``."""

    def __init__(self, env):
        self.gym_env = env
        self.env = env.unwrapped
        self.device = self.env.device
        self.num_envs = self.env.num_envs
        self.num_train_envs = self.num_envs
        self.num_obs = 87
        self.num_privileged_obs = 16
        self.num_obs_history = 870
        self.num_actions = 19
        self.max_episode_length = self.env.max_episode_length
        self.episode_length_buf = self.env.episode_length_buf
        self._latest = None

    def _adapt_observations(self, observations):
        return {
            "obs": self.env.current_observation,
            "privileged_obs": observations["critic"][:, -self.num_privileged_obs :],
            "obs_history": observations["policy"],
        }

    def reset(self, env_ids=None):
        if env_ids is not None:
            self.env._reset_idx(env_ids)
            observations = self.env._get_observations()
        else:
            observations, _ = self.gym_env.reset()
        self._latest = self._adapt_observations(observations)
        return self._latest

    def get_observations(self):
        if self._latest is None:
            return self.reset()
        return self._latest

    def get_privileged_observations(self):
        return self.get_observations()["privileged_obs"]

    def step(self, actions: torch.Tensor):
        observations, rewards, terminated, truncated, extras = self.gym_env.step(actions)
        dones = torch.logical_or(terminated, truncated)
        self._latest = self._adapt_observations(observations)

        infos = dict(extras)
        infos["env_bins"] = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        infos["time_outs"] = truncated.float()
        infos["curriculum"] = True
        if "log" in infos:
            infos["train/episode"] = infos["log"]
        return self._latest, rewards, dones, infos

    def close(self):
        self.gym_env.close()
