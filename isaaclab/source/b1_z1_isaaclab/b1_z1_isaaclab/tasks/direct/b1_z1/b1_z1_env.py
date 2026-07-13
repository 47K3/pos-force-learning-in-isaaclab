"""Isaac Lab DirectRLEnv port of the B1+Z1 compliant whole-body task."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_from_euler_xyz, quat_mul

from .b1_z1_env_cfg import B1Z1ComplianceEnvCfg


TRANSFORM_BASE_ARM_X = 0.2
TRANSFORM_BASE_ARM_Z = 0.1585
DEFAULT_BASE_HEIGHT = 0.6

INDEX_EE_FORCE_X = 12
INDEX_EE_FORCE_Y = 13
INDEX_EE_FORCE_Z = 14
INDEX_EE_POS_RADIUS = 15
INDEX_EE_POS_PITCH = 16
INDEX_EE_POS_YAW = 17
INDEX_EE_POS_TIMING = 18
INDEX_EE_ROLL = 19
INDEX_EE_PITCH = 20
INDEX_EE_YAW = 21
INDEX_CONTROL_MODE = 22


def _uniform(low: float, high: float, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, device=device)


def _yaw_quat(quat_w: torch.Tensor) -> torch.Tensor:
    """Return the normalized yaw-only part of a scalar-first quaternion."""
    yaw = torch.atan2(
        2.0 * (quat_w[:, 0] * quat_w[:, 3] + quat_w[:, 1] * quat_w[:, 2]),
        1.0 - 2.0 * (quat_w[:, 2].square() + quat_w[:, 3].square()),
    )
    zeros = torch.zeros_like(yaw)
    return quat_from_euler_xyz(zeros, zeros, yaw)


class B1Z1ComplianceEnv(DirectRLEnv):
    """Hybrid position/force control with simultaneous B1 locomotion."""

    cfg: B1Z1ComplianceEnvCfg

    def __init__(self, cfg: B1Z1ComplianceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._all_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._joint_ids, joint_names = self._robot.find_joints(".*")
        if len(self._joint_ids) != 19:
            raise RuntimeError(f"B1+Z1 URDF must expose 19 joints, found {len(self._joint_ids)}: {joint_names}")

        self._leg_ids, _ = self._robot.find_joints([".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])
        self._arm_ids, _ = self._robot.find_joints(["joint[1-6]", "jointGripper"])
        if len(self._leg_ids) != 12 or len(self._arm_ids) != 7:
            raise RuntimeError("Could not resolve the expected 12 leg and 7 Z1 joints from the URDF")

        self._feet_ids = self._find_robot_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"])
        self._gripper_id = self._find_robot_bodies(["gripperStator"])[0]
        self._gripper_mover_contact_id = self._find_sensor_bodies(["gripperMover"])[0]
        self._feet_contact_ids = self._find_sensor_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"])
        self._penalized_contact_ids = self._find_sensor_bodies(
            ["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh", "FL_calf", "FR_calf", "RL_calf", "RR_calf",
             "link02", "link03", "link06", "FL_hip", "FR_hip", "RL_hip", "RR_hip"]
        )

        self.actions = torch.zeros(self.num_envs, 19, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.joint_targets = self._robot.data.default_joint_pos.clone()
        self.last_joint_targets = self.joint_targets.clone()
        self.last_last_joint_targets = self.joint_targets.clone()
        self.last_joint_vel = torch.zeros_like(self.actions)

        max_delay = self.cfg.randomization.action_delay_steps[1]
        self._action_queue = torch.zeros(self.num_envs, max_delay + 1, 19, device=self.device)
        self._action_delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._motor_strength = torch.ones(self.num_envs, 1, device=self.device)
        self._kp_factor = torch.ones(self.num_envs, 1, device=self.device)
        self._kd_factor = torch.ones(self.num_envs, 1, device=self.device)
        self._friction = torch.ones(self.num_envs, 1, device=self.device)

        self.commands = torch.zeros(self.num_envs, 23, device=self.device)
        self._command_time = torch.zeros(self.num_envs, device=self.device)
        self._gait_phase = torch.zeros(self.num_envs, device=self.device)
        self.clock_inputs = torch.zeros(self.num_envs, 4, device=self.device)
        self.foot_phase = torch.zeros(self.num_envs, 4, device=self.device)

        self._ee_start_command = torch.zeros(self.num_envs, 3, device=self.device)
        self._ee_target_command = torch.zeros_like(self._ee_start_command)
        self._ee_interp_time = torch.ones(self.num_envs, device=self.device)
        self._ee_interp_elapsed = torch.zeros(self.num_envs, device=self.device)

        self._force_start = torch.zeros(self.num_envs, 3, device=self.device)
        self._force_target = torch.zeros_like(self._force_start)
        self._force_timer = torch.zeros(self.num_envs, device=self.device)
        self._force_interval = torch.ones(self.num_envs, device=self.device)
        self._force_ramp = torch.ones(self.num_envs, device=self.device)
        self._forced = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._gripper_kp = torch.ones(self.num_envs, 1, device=self.device)
        self._gripper_kd = torch.ones(self.num_envs, 1, device=self.device)
        self._external_force_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._measured_force_yaw = torch.zeros_like(self._external_force_w)

        self.current_observation = torch.zeros(self.num_envs, 87, device=self.device)
        self._observation_history = torch.zeros(self.num_envs, self.cfg.history_length, 87, device=self.device)
        self._just_reset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self._episode_sums: dict[str, torch.Tensor] = {}
        self._last_metrics: dict[str, torch.Tensor] = {}
        self._last_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _setup_scene(self):
        self.cfg.terrain.num_envs = self.cfg.scene.num_envs
        self.cfg.terrain.env_spacing = self.cfg.scene.env_spacing
        self._terrain = TerrainImporter(self.cfg.terrain)
        self._robot = Articulation(self.cfg.robot)
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        self.scene.articulations["robot"] = self._robot
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _find_robot_bodies(self, names: Sequence[str]) -> list[int]:
        ids: list[int] = []
        for name in names:
            found, _ = self._robot.find_bodies(name)
            if len(found) != 1:
                raise RuntimeError(f"Expected one robot body named {name!r}, found {len(found)}")
            ids.append(found[0])
        return ids

    def _find_sensor_bodies(self, names: Sequence[str]) -> list[int]:
        ids: list[int] = []
        for name in names:
            found, _ = self._contact_sensor.find_bodies(name)
            if len(found) != 1:
                raise RuntimeError(f"Expected one contact-sensor body named {name!r}, found {len(found)}")
            ids.append(found[0])
        return ids

    def _pre_physics_step(self, actions: torch.Tensor):
        self.extras.pop("log", None)
        self.actions = torch.clamp(actions, -self.cfg.clip_actions, self.cfg.clip_actions).clone()
        self.actions[:, 18] = -0.1
        self._update_commands()
        self._update_gait_clock()
        self._update_virtual_contact()
        self._maybe_push_robot()
        dynamics_interval = max(1, int(self.cfg.randomization.dynamics_interval_s / self.step_dt))
        dynamics_ids = (self.episode_length_buf % dynamics_interval == 0).nonzero(as_tuple=False).flatten()
        self._randomize_dynamics(dynamics_ids)

        self._action_queue = torch.roll(self._action_queue, shifts=-1, dims=1)
        self._action_queue[:, -1] = self.actions
        queue_index = self._action_queue.shape[1] - 1 - self._action_delay
        delayed_actions = self._action_queue[self._all_env_ids, queue_index]
        scaled = delayed_actions * self.cfg.action_scale
        scaled[:, 12:] /= self.cfg.arm_scale_reduction
        self.joint_targets = self._robot.data.default_joint_pos + scaled

    def _apply_action(self):
        self._robot.set_joint_position_target(self.joint_targets, joint_ids=self._joint_ids)
        zero_torque = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._robot.set_external_force_and_torque(
            self._external_force_w.unsqueeze(1),
            zero_torque,
            body_ids=[self._gripper_id],
            is_global=True,
        )

    def _update_commands(self):
        dt = self.step_dt
        self._command_time += dt
        resample = self._command_time >= self.cfg.commands.resampling_time_s
        if torch.any(resample):
            self._resample_commands(resample.nonzero(as_tuple=False).flatten(), keep_mode=True)

        self._ee_interp_elapsed += dt
        alpha = torch.clamp(self._ee_interp_elapsed / self._ee_interp_time, 0.0, 1.0).unsqueeze(1)
        self.commands[:, 15:18] = torch.lerp(self._ee_start_command, self._ee_target_command, alpha)

        self._force_timer += dt
        force_resample = self._force_timer >= self._force_interval
        if torch.any(force_resample):
            ids = force_resample.nonzero(as_tuple=False).flatten()
            self._force_start[ids] = self.commands[ids, 12:15]
            self._force_target[ids] = _uniform(
                self.cfg.commands.ee_force[0], self.cfg.commands.ee_force[1], (len(ids), 3), self.device
            )
            freed = torch.rand(len(ids), device=self.device) > self.cfg.commands.forced_probability
            self._forced[ids] = ~freed
            self._force_target[ids[freed]] = 0.0
            self._force_timer[ids] = 0.0
            self._force_interval[ids] = _uniform(
                *self.cfg.commands.force_interval_s, (len(ids),), self.device
            )
            self._force_ramp[ids] = _uniform(*self.cfg.commands.force_ramp_s, (len(ids),), self.device)

        force_alpha = torch.clamp(self._force_timer / self._force_ramp, 0.0, 1.0).unsqueeze(1)
        self.commands[:, 12:15] = torch.lerp(self._force_start, self._force_target, force_alpha)
        position_mode = self.commands[:, INDEX_CONTROL_MODE] < 0.5
        self.commands[position_mode, 12:15] = 0.0

    def _resample_commands(self, env_ids: torch.Tensor, keep_mode: bool = False):
        if len(env_ids) == 0:
            return
        cfg = self.cfg.commands
        self.commands[env_ids, 0] = _uniform(*cfg.lin_vel_x, (len(env_ids),), self.device)
        self.commands[env_ids, 1] = _uniform(*cfg.lin_vel_y, (len(env_ids),), self.device)
        self.commands[env_ids, 2] = _uniform(*cfg.ang_vel_yaw, (len(env_ids),), self.device)
        self.commands[env_ids, 3] = 0.0
        self.commands[env_ids, 4] = cfg.gait_frequency
        self.commands[env_ids, 5] = cfg.gait_phase
        self.commands[env_ids, 6] = cfg.gait_offset
        self.commands[env_ids, 7] = cfg.gait_bound
        self.commands[env_ids, 8] = cfg.gait_duration
        self.commands[env_ids, 9] = cfg.footswing_height
        self.commands[env_ids, 10:12] = 0.0
        self.commands[env_ids, 19:22] = 0.0

        self._ee_start_command[env_ids] = self.commands[env_ids, 15:18]
        self._ee_target_command[env_ids, 0] = _uniform(*cfg.ee_radius, (len(env_ids),), self.device)
        self._ee_target_command[env_ids, 1] = _uniform(*cfg.ee_pitch, (len(env_ids),), self.device)
        self._ee_target_command[env_ids, 2] = _uniform(*cfg.ee_yaw, (len(env_ids),), self.device)
        self._ee_interp_time[env_ids] = _uniform(*cfg.ee_timing, (len(env_ids),), self.device)
        self._ee_interp_elapsed[env_ids] = 0.0
        self.commands[env_ids, INDEX_EE_POS_TIMING] = self._ee_interp_time[env_ids]

        if not keep_mode:
            self.commands[env_ids, INDEX_CONTROL_MODE] = (
                torch.rand(len(env_ids), device=self.device) < cfg.force_mode_probability
            ).float()
        self._command_time[env_ids] = 0.0

    def _update_gait_clock(self):
        self._gait_phase = torch.remainder(self._gait_phase + self.step_dt * self.commands[:, 4], 1.0)
        phase = self.commands[:, 5]
        offset = self.commands[:, 6]
        bound = self.commands[:, 7]
        raw = torch.stack(
            [
                self._gait_phase + phase + offset + bound,
                self._gait_phase + offset,
                self._gait_phase + bound,
                self._gait_phase + phase,
            ],
            dim=1,
        )
        self.foot_phase = torch.remainder(raw, 1.0)
        duration = self.commands[:, 8:9]
        warped = self.foot_phase.clone()
        stance = warped < duration
        warped = torch.where(stance, warped * (0.5 / duration), 0.5 + (warped - duration) * (0.5 / (1.0 - duration)))
        self.clock_inputs = torch.sin(2.0 * math.pi * warped)

        static = (
            (self.commands[:, 0].abs() < 0.2)
            & (self.commands[:, 1].abs() < 0.2)
            & (self.commands[:, 2].abs() < 0.2)
        )
        self.clock_inputs[static] = 1.0

    def _ee_target_position_w(self) -> torch.Tensor:
        radius = self.commands[:, INDEX_EE_POS_RADIUS]
        pitch = self.commands[:, INDEX_EE_POS_PITCH]
        yaw = self.commands[:, INDEX_EE_POS_YAW]
        target_yaw_frame = torch.stack(
            [
                TRANSFORM_BASE_ARM_X + radius * torch.cos(pitch) * torch.cos(yaw),
                radius * torch.cos(pitch) * torch.sin(yaw),
                TRANSFORM_BASE_ARM_Z - radius * torch.sin(pitch),
            ],
            dim=1,
        )
        base_quat_yaw = _yaw_quat(self._robot.data.root_quat_w)
        base_reference = self._robot.data.root_pos_w.clone()
        base_reference[:, 2] = DEFAULT_BASE_HEIGHT
        return base_reference + quat_apply(base_quat_yaw, target_yaw_frame)

    def _update_virtual_contact(self):
        ee_position = self._robot.data.body_pos_w[:, self._gripper_id]
        ee_velocity = self._robot.data.body_lin_vel_w[:, self._gripper_id]
        spring_force = self._gripper_kp * (self._ee_target_position_w() - ee_position) - self._gripper_kd * ee_velocity
        spring_force = torch.clamp(spring_force, self.cfg.commands.ee_force[0], self.cfg.commands.ee_force[1])
        force_mode = self.commands[:, INDEX_CONTROL_MODE] > 0.5
        active = force_mode & self._forced
        self._external_force_w.zero_()
        self._external_force_w[active] = spring_force[active]
        self._measured_force_yaw = quat_apply_inverse(_yaw_quat(self._robot.data.root_quat_w), self._external_force_w)

    def _maybe_push_robot(self):
        interval_steps = max(1, int(self.cfg.randomization.push_interval_s / self.step_dt))
        push = (self.episode_length_buf > 0) & (self.episode_length_buf % interval_steps == 0)
        if not torch.any(push):
            return
        env_ids = push.nonzero(as_tuple=False).flatten()
        root_velocity = self._robot.data.root_vel_w[env_ids].clone()
        root_velocity[:, :2] += _uniform(
            -self.cfg.randomization.push_velocity_xy,
            self.cfg.randomization.push_velocity_xy,
            (len(env_ids), 2),
            self.device,
        )
        self._robot.write_root_velocity_to_sim(root_velocity, env_ids=env_ids)

    def _randomize_dynamics(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        self._motor_strength[env_ids] = _uniform(
            *self.cfg.randomization.motor_strength, (len(env_ids), 1), self.device
        )
        self._kd_factor[env_ids] = _uniform(
            *self.cfg.randomization.kd_factor, (len(env_ids), 1), self.device
        )
        self._gripper_kp[env_ids] = _uniform(
            *self.cfg.randomization.gripper_force_kp, (len(env_ids), 1), self.device
        )
        if self.cfg.randomization.gripper_force_kd_ratio > 0.0:
            self._gripper_kd[env_ids] = (
                self._gripper_kp[env_ids] * self.cfg.randomization.gripper_force_kd_ratio
            )
        else:
            self._gripper_kd[env_ids] = _uniform(
                *self.cfg.randomization.gripper_force_kd, (len(env_ids), 1), self.device
            )
        damping = self._robot.data.default_joint_damping[env_ids] * self._kd_factor[env_ids]
        stiffness = self._robot.data.default_joint_stiffness[env_ids] * self._motor_strength[env_ids]
        self._robot.write_joint_damping_to_sim(damping, env_ids=env_ids)
        self._robot.write_joint_stiffness_to_sim(stiffness, env_ids=env_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        projected_gravity = self._robot.data.projected_gravity_b.clone()
        joint_pos = self._robot.data.joint_pos - self._robot.data.default_joint_pos
        joint_vel = self._robot.data.joint_vel * 0.05

        if self.cfg.add_observation_noise:
            projected_gravity += _uniform(-0.05, 0.05, projected_gravity.shape, self.device)
            joint_pos += _uniform(-0.01, 0.01, joint_pos.shape, self.device)
            joint_vel += _uniform(-0.075, 0.075, joint_vel.shape, self.device)

        command_scale = torch.tensor(
            [2.0, 2.0, 0.25, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.15, 0.3, 0.3,
             0.01, 0.01, 0.01, 0.5, 1.0, 1.3, 2.0, 0.5, 0.5, 0.5, 1.0],
            device=self.device,
        )
        observed_commands = self.commands * command_scale
        force_mode = self.commands[:, INDEX_CONTROL_MODE] > 0.5
        observed_commands[force_mode, 15:18] = 0.0

        obs = torch.cat(
            [projected_gravity, observed_commands, joint_pos, joint_vel, self.actions, self.clock_inputs], dim=1
        )
        if obs.shape[1] != 87:
            raise RuntimeError(f"Observation contract changed: expected 87 values, got {obs.shape[1]}")
        self.current_observation = torch.clamp(obs, -self.cfg.clip_observations, self.cfg.clip_observations)

        self._observation_history = torch.roll(self._observation_history, shifts=-1, dims=1)
        self._observation_history[:, -1] = self.current_observation
        if torch.any(self._just_reset):
            self._observation_history[self._just_reset] = 0.0
            self._just_reset[:] = False

        privileged = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._kp_factor,
                self._kd_factor,
                self._motor_strength,
                self._measured_force_yaw,
                (self._friction - 0.5) * 2.0,
                self._measured_ee_spherical(),
                self.commands[:, 15:18],
            ],
            dim=1,
        )
        if privileged.shape[1] != 16:
            raise RuntimeError(f"Privileged-observation contract changed: expected 16, got {privileged.shape[1]}")
        policy_obs = self._observation_history.reshape(self.num_envs, -1)
        return {"policy": policy_obs, "critic": torch.cat([policy_obs, privileged], dim=1)}

    def _measured_ee_spherical(self) -> torch.Tensor:
        base_reference = self._robot.data.root_pos_w.clone()
        base_reference[:, 2] = DEFAULT_BASE_HEIGHT
        ee_offset_w = self._robot.data.body_pos_w[:, self._gripper_id] - base_reference
        ee_yaw_frame = quat_apply_inverse(_yaw_quat(self._robot.data.root_quat_w), ee_offset_w)
        ee_arm = ee_yaw_frame.clone()
        ee_arm[:, 0] -= TRANSFORM_BASE_ARM_X
        ee_arm[:, 2] -= TRANSFORM_BASE_ARM_Z
        radius = torch.linalg.vector_norm(ee_arm, dim=1).clamp_min(1.0e-6)
        pitch = -torch.asin(torch.clamp(ee_arm[:, 2] / radius, -1.0, 1.0))
        yaw = torch.atan2(ee_arm[:, 1], ee_arm[:, 0])
        return torch.stack([radius, pitch, yaw], dim=1)

    def _get_rewards(self) -> torch.Tensor:
        root_lin_vel_b = self._robot.data.root_lin_vel_b
        root_ang_vel_b = self._robot.data.root_ang_vel_b
        joint_pos = self._robot.data.joint_pos
        joint_vel = self._robot.data.joint_vel
        torque = self._robot.data.applied_torque
        effort_limits = self._robot.data.joint_effort_limits
        joint_limits = self._robot.data.soft_joint_pos_limits
        contact_forces = self._contact_sensor.data.net_forces_w
        foot_forces = torch.linalg.vector_norm(contact_forces[:, self._feet_contact_ids], dim=-1)

        ee_pos_error = torch.linalg.vector_norm(self._ee_target_position_w() - self._robot.data.body_pos_w[:, self._gripper_id], dim=1)
        force_error = torch.abs(self._measured_force_yaw - self.commands[:, 12:15])
        lin_vel_error_sq = torch.sum((self.commands[:, :2] - root_lin_vel_b[:, :2]).square(), dim=1)
        yaw_error = torch.abs(self.commands[:, 2] - root_ang_vel_b[:, 2])

        ee_quat_yaw_frame = quat_mul(_yaw_quat(self._robot.data.root_quat_w), quat_conjugate(self._robot.data.body_quat_w[:, self._gripper_id]))
        ee_ori_error = torch.linalg.vector_norm(ee_quat_yaw_frame[:, 1:], dim=1)

        position_mode = self.commands[:, INDEX_CONTROL_MODE] < 0.5
        force_mode = ~position_mode
        desired_swing = (self.clock_inputs < self.cfg.swing_ratio).float()
        desired_contact = (self.clock_inputs > (1.0 - self.cfg.stance_ratio)).float()
        swing_progress = torch.clamp(-self.clock_inputs, 0.0, 1.0)
        foot_pos = self._robot.data.body_pos_w[:, self._feet_ids]

        leg_limits = joint_limits[:, self._leg_ids]
        arm_limits = joint_limits[:, self._arm_ids]
        leg_out = (leg_limits[..., 0] - joint_pos[:, self._leg_ids]).clamp_min(0.0)
        leg_out += (joint_pos[:, self._leg_ids] - leg_limits[..., 1]).clamp_min(0.0)
        arm_target = self.joint_targets[:, self._arm_ids]
        arm_out = (arm_limits[..., 0] - arm_target).clamp_min(0.0)
        arm_out += (arm_target - arm_limits[..., 1]).clamp_min(0.0)

        terms = {
            "manip_pos_tracking": torch.exp(-15.0 * ee_pos_error.square()) * position_mode,
            "manip_ori_tracking": torch.exp(-5.0 * ee_ori_error),
            "ee_force_x": torch.exp(-self.cfg.force_sigma * force_error[:, 0]) * force_mode,
            "ee_force_y": torch.exp(-self.cfg.force_sigma * force_error[:, 1]) * force_mode,
            "ee_force_z": torch.exp(-self.cfg.force_sigma * force_error[:, 2]) * force_mode,
            "tracking_lin_vel": torch.exp(-lin_vel_error_sq / self.cfg.tracking_sigma_v),
            "tracking_ang_vel_yaw": torch.exp(-yaw_error / self.cfg.tracking_sigma_yaw),
            "tracking_contacts_shaped_force": torch.mean(desired_swing * (foot_forces < 1.0), dim=1),
            "tracking_contacts_shaped_vel": torch.mean(desired_contact * (foot_forces > 1.0), dim=1),
            "survival": torch.ones(self.num_envs, device=self.device),
            "raibert_heuristic": self._raibert_error(foot_pos),
            "feet_clearance_cmd": torch.sum(
                (foot_pos[:, :, 2] - (self.cfg.footswing_height * desired_swing + 0.02)).square() * swing_progress,
                dim=1,
            ),
            "feet_contact_forces": torch.sum((foot_forces - self.cfg.max_foot_contact_force).clamp_min(0.0), dim=1),
            "collision": torch.sum(
                (torch.linalg.vector_norm(contact_forces[:, self._penalized_contact_ids], dim=-1) > 0.1).float(), dim=1
            ),
            "torques": torch.sum(torque[:, self._leg_ids].square(), dim=1),
            "torques_arm": torch.sum(torque[:, self._arm_ids].square(), dim=1),
            "torque_limits_arm": torch.sum(
                (torch.abs(torque[:, self._arm_ids]) - effort_limits[:, self._arm_ids]).clamp_min(0.0).square(), dim=1
            ),
            "torque_limits_leg": torch.sum(
                (torch.abs(torque[:, self._leg_ids]) - effort_limits[:, self._leg_ids]).clamp_min(0.0).square(), dim=1
            ),
            "dof_vel_arm": torch.sum(joint_vel[:, self._arm_ids[:-1]].square(), dim=1),
            "dof_acc_arm": torch.sum(((self.last_joint_vel[:, self._arm_ids[:-1]] - joint_vel[:, self._arm_ids[:-1]]) / self.step_dt).square(), dim=1),
            "action_smoothness_1_arm": torch.sum((self.joint_targets[:, self._arm_ids[:-1]] - self.last_joint_targets[:, self._arm_ids[:-1]]).square(), dim=1),
            "action_smoothness_2_arm": torch.sum((self.joint_targets[:, self._arm_ids[:-1]] - 2.0 * self.last_joint_targets[:, self._arm_ids[:-1]] + self.last_last_joint_targets[:, self._arm_ids[:-1]]).square(), dim=1),
            "dof_pos_limits_arm": torch.sum(arm_out, dim=1),
            "dof_vel_leg": torch.sum(joint_vel[:, self._leg_ids].square(), dim=1),
            "dof_acc_leg": torch.sum(((self.last_joint_vel[:, self._leg_ids] - joint_vel[:, self._leg_ids]) / self.step_dt).square(), dim=1),
            "lin_vel_z": root_lin_vel_b[:, 2].square(),
            "ang_vel_xy": torch.sum(root_ang_vel_b[:, :2].square(), dim=1),
            "action_smoothness_1_leg": torch.sum((self.joint_targets[:, self._leg_ids] - self.last_joint_targets[:, self._leg_ids]).square(), dim=1),
            "dof_pos_limits_leg": torch.sum(leg_out, dim=1),
            "dof_pos": torch.sum((joint_pos[:, self._leg_ids] - self._robot.data.default_joint_pos[:, self._leg_ids]).square(), dim=1),
        }

        reward = torch.zeros(self.num_envs, device=self.device)
        for name, value in terms.items():
            scale = getattr(self.cfg.rewards, name)
            weighted = value * scale * self.step_dt
            reward += weighted
            self._episode_sums.setdefault(name, torch.zeros(self.num_envs, device=self.device))
            self._episode_sums[name] += weighted
        if self.cfg.only_positive_rewards:
            reward.clamp_(min=0.0)
        reward *= self.cfg.total_reward_scale
        self._episode_sums.setdefault("total", torch.zeros(self.num_envs, device=self.device))
        self._episode_sums["total"] += reward

        self._last_metrics = {
            "gripper_pos_error": ee_pos_error,
            "gripper_ori_error": ee_ori_error,
            "force_x_error": force_error[:, 0],
            "force_y_error": force_error[:, 1],
            "force_z_error": force_error[:, 2],
            "lin_vel_rmse": torch.sqrt(lin_vel_error_sq),
            "ang_vel_error": yaw_error,
            "max_torque": torch.max(torch.abs(torque), dim=1).values,
        }

        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_last_joint_targets.copy_(self.last_joint_targets)
        self.last_joint_targets.copy_(self.joint_targets)
        self.last_joint_vel.copy_(joint_vel)
        return reward

    def _raibert_error(self, foot_pos_w: torch.Tensor) -> torch.Tensor:
        root_pos = self._robot.data.root_pos_w.unsqueeze(1)
        yaw = _yaw_quat(self._robot.data.root_quat_w)
        yaw_expanded = yaw.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4)
        foot_body = quat_apply_inverse(yaw_expanded, (foot_pos_w - root_pos).reshape(-1, 3)).reshape(-1, 4, 3)
        desired_x = torch.tensor(
            [self.cfg.stance_length / 2, self.cfg.stance_length / 2, -self.cfg.stance_length / 2, -self.cfg.stance_length / 2],
            device=self.device,
        )
        desired_y = torch.tensor(
            [self.cfg.stance_width / 2, -self.cfg.stance_width / 2, self.cfg.stance_width / 2, -self.cfg.stance_width / 2],
            device=self.device,
        )
        phase = torch.abs(1.0 - 2.0 * self.foot_phase) - 0.5
        frequency = self.commands[:, 4:5].clamp_min(0.1)
        desired_x = desired_x.unsqueeze(0) + phase * self.commands[:, 0:1] * (0.5 / frequency)
        desired_y = desired_y.unsqueeze(0) + phase * self.commands[:, 2:3] * (self.cfg.stance_length / 2) * (0.5 / frequency)
        desired_y[:, 2:4] *= -1.0
        desired = torch.stack([desired_x, desired_y], dim=2)
        return torch.sum((foot_body[:, :, :2] - desired).square(), dim=(1, 2))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        contact_forces = self._contact_sensor.data.net_forces_w
        gripper_contact = torch.linalg.vector_norm(contact_forces[:, self._gripper_mover_contact_id], dim=-1) > 1.0
        body_height = self._robot.data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2] < self.cfg.terminal_body_height
        bad_orientation = torch.sum(self._robot.data.projected_gravity_b[:, :2].square(), dim=1) > self.cfg.terminal_body_orientation
        terminated = gripper_contact | body_height | bad_orientation
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        self._last_terminated = terminated
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None):
        if env_ids is None:
            env_ids = self._all_env_ids
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return

        if self._episode_sums:
            log = {}
            duration = torch.clamp(self.episode_length_buf[env_ids].float() * self.step_dt, min=self.step_dt)
            for name, values in self._episode_sums.items():
                log[f"rew_{name}"] = torch.mean(values[env_ids] / duration)
                values[env_ids] = 0.0
            for name, values in self._last_metrics.items():
                log[name] = torch.mean(values[env_ids])
            log["Average episode length"] = torch.mean(duration)
            log["Number terminated"] = torch.sum(self._last_terminated[env_ids]).float()
            self.extras["log"] = log

        super()._reset_idx(env_ids)
        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        root_state[:, :2] += _uniform(
            *self.cfg.randomization.initial_xy, (len(env_ids), 2), self.device
        )
        yaw = _uniform(-math.pi, math.pi, (len(env_ids),), self.device)
        zeros = torch.zeros_like(yaw)
        root_state[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)
        root_state[:, 7:] = 0.0
        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self._action_queue[env_ids] = 0.0
        self._action_delay[env_ids] = torch.randint(
            self.cfg.randomization.action_delay_steps[0],
            self.cfg.randomization.action_delay_steps[1] + 1,
            (len(env_ids),), device=self.device,
        )
        self._friction[env_ids] = _uniform(*self.cfg.randomization.friction, (len(env_ids), 1), self.device)
        self._randomize_dynamics(env_ids)

        env_ids_cpu = env_ids.cpu()
        materials = self._robot.root_physx_view.get_material_properties()
        friction_cpu = self._friction[env_ids].detach().cpu()
        materials[env_ids_cpu, :, 0] = friction_cpu
        materials[env_ids_cpu, :, 1] = friction_cpu
        materials[env_ids_cpu, :, 2] = 0.0
        self._robot.root_physx_view.set_material_properties(materials, env_ids_cpu)

        self.commands[env_ids] = 0.0
        self._ee_start_command[env_ids, 0] = 0.5
        self._resample_commands(env_ids, keep_mode=False)
        self.commands[env_ids, 15:18] = self._ee_target_command[env_ids]
        self._ee_start_command[env_ids] = self._ee_target_command[env_ids]
        self._force_start[env_ids] = 0.0
        self._force_target[env_ids] = 0.0
        self._force_timer[env_ids] = self._force_interval[env_ids]
        self._forced[env_ids] = False
        self._gait_phase[env_ids] = torch.rand(len(env_ids), device=self.device)
        self._external_force_w[env_ids] = 0.0

        self.joint_targets[env_ids] = joint_pos
        self.last_joint_targets[env_ids] = joint_pos
        self.last_last_joint_targets[env_ids] = joint_pos
        self.last_joint_vel[env_ids] = 0.0
        self._observation_history[env_ids] = 0.0
        self._just_reset[env_ids] = True

    @property
    def evaluation_metrics(self) -> dict[str, torch.Tensor]:
        return self._last_metrics
