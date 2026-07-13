"""Configuration for the migrated B1+Z1 compliance environment."""

from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfRandomUniformTerrainCfg
from isaaclab.utils import configclass


def _repository_root() -> Path:
    override = os.environ.get("B1_Z1_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[7]


REPOSITORY_ROOT = _repository_root()


def _prepare_urdf(source: Path) -> Path:
    """Create an Isaac Sim-friendly cached URDF with absolute mesh paths."""
    if not source.is_file():
        raise FileNotFoundError(f"B1+Z1 URDF not found: {source}")
    cache_dir = Path(tempfile.gettempdir()) / "b1_z1_isaaclab"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"b1_plus_z1_{source.stat().st_mtime_ns}.urdf"
    if target.is_file():
        return target

    source_text = source.read_text(encoding="utf-8")
    source_text = re.sub(r"^\s*<xacro:[^>]+/>\s*$", "", source_text, flags=re.MULTILINE)
    root = ET.fromstring(source_text)
    tree = ET.ElementTree(root)
    for parent in list(root.iter()):
        for child in list(parent):
            local_name = child.tag.rsplit("}", 1)[-1]
            if child.tag.startswith("{") or local_name in {"gazebo", "transmission"}:
                parent.remove(child)
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if filename and not filename.startswith(("package://", "http://", "https://")):
            mesh.set("filename", (source.parent / filename).resolve().as_posix())
    ET.indent(tree, space="  ")
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    tree.write(temporary, encoding="utf-8", xml_declaration=True)
    os.replace(temporary, target)
    return target


B1_Z1_URDF = _prepare_urdf(
    REPOSITORY_ROOT / "resources" / "robots" / "b1" / "urdf" / "b1_plus_z1.urdf"
)


B1_Z1_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(B1_Z1_URDF),
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=True,
        replace_cylinders_with_capsules=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.65),
        joint_pos={
            "FL_hip_joint": 0.10,
            "FL_thigh_joint": 0.60,
            "FL_calf_joint": -1.30,
            "FR_hip_joint": -0.10,
            "FR_thigh_joint": 0.60,
            "FR_calf_joint": -1.30,
            "RL_hip_joint": 0.10,
            "RL_thigh_joint": 1.00,
            "RL_calf_joint": -1.30,
            "RR_hip_joint": -0.10,
            "RR_thigh_joint": 1.00,
            "RR_calf_joint": -1.30,
            "joint1": 0.0,
            "joint2": 1.0,
            "joint3": -1.8,
            "joint4": -0.1,
            "joint5": 0.0,
            "joint6": 0.0,
            "jointGripper": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint"], effort_limit_sim=140.0, velocity_limit_sim=35.0,
            stiffness=180.0, damping=8.0,
        ),
        "thighs": ImplicitActuatorCfg(
            joint_names_expr=[".*_thigh_joint"], effort_limit_sim=140.0, velocity_limit_sim=35.0,
            stiffness=180.0, damping=8.0,
        ),
        "calves": ImplicitActuatorCfg(
            joint_names_expr=[".*_calf_joint"], effort_limit_sim=210.0, velocity_limit_sim=23.0,
            stiffness=300.0, damping=15.0,
        ),
        "z1_joint2": ImplicitActuatorCfg(
            joint_names_expr=["joint2"], effort_limit_sim=60.0, velocity_limit_sim=10.0,
            stiffness=128.0, damping=3.0,
        ),
        "z1_other": ImplicitActuatorCfg(
            joint_names_expr=["joint1", "joint[3-6]", "jointGripper"],
            effort_limit_sim=30.0, velocity_limit_sim=10.0, stiffness=64.0, damping=1.5,
        ),
    },
)


@configclass
class CommandsCfg:
    resampling_time_s: float = 10.0
    lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y: tuple[float, float] = (0.0, 0.0)
    ang_vel_yaw: tuple[float, float] = (-1.5, 1.5)
    gait_frequency: float = 2.2
    gait_phase: float = 0.5
    gait_offset: float = 0.0
    gait_bound: float = 0.0
    gait_duration: float = 0.5
    footswing_height: float = 0.2
    ee_radius: tuple[float, float] = (0.3, 0.9)
    ee_pitch: tuple[float, float] = (-1.2566370614, 1.2566370614)
    ee_yaw: tuple[float, float] = (-1.8849555922, 1.8849555922)
    ee_timing: tuple[float, float] = (1.0, 4.0)
    ee_force: tuple[float, float] = (-70.0, 70.0)
    force_interval_s: tuple[float, float] = (3.5, 9.0)
    force_ramp_s: tuple[float, float] = (1.0, 3.0)
    force_mode_probability: float = 0.5
    forced_probability: float = 0.8


@configclass
class RandomizationCfg:
    dynamics_interval_s: float = 4.0
    initial_xy: tuple[float, float] = (-1.0, 1.0)
    action_delay_steps: tuple[int, int] = (0, 6)
    friction: tuple[float, float] = (0.6, 5.0)
    kd_factor: tuple[float, float] = (0.5, 1.5)
    motor_strength: tuple[float, float] = (0.9, 1.1)
    gripper_force_kp: tuple[float, float] = (25.0, 400.0)
    gripper_force_kd: tuple[float, float] = (3.0, 10.0)
    gripper_force_kd_ratio: float = 0.1
    push_interval_s: float = 15.0
    push_velocity_xy: float = 0.8


@configclass
class RewardScalesCfg:
    manip_pos_tracking: float = 3.0
    manip_ori_tracking: float = 2.5
    ee_force_x: float = 3.0
    ee_force_y: float = 3.0
    ee_force_z: float = 3.0
    tracking_lin_vel: float = 1.0
    tracking_ang_vel_yaw: float = 2.0
    tracking_contacts_shaped_force: float = 3.0
    tracking_contacts_shaped_vel: float = 3.0
    survival: float = 5.0
    raibert_heuristic: float = -30.0
    feet_clearance_cmd: float = -10.0
    feet_contact_forces: float = -0.1
    collision: float = -5.0
    torques: float = -8.0e-5
    torques_arm: float = -1.0e-5
    torque_limits_arm: float = -0.005
    torque_limits_leg: float = -0.005
    dof_vel_arm: float = -0.003
    dof_acc_arm: float = -3.0e-8
    action_smoothness_1_arm: float = -0.01
    action_smoothness_2_arm: float = -0.01
    dof_pos_limits_arm: float = -10.0
    dof_vel_leg: float = -8.0e-4
    dof_acc_leg: float = -1.5e-6
    lin_vel_z: float = -4.0
    ang_vel_xy: float = -0.05
    action_smoothness_1_leg: float = -0.03
    dof_pos_limits_leg: float = -1.0
    dof_pos: float = -0.5


@configclass
class EventCfg:
    robot_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 5.0),
            "dynamic_friction_range": (0.6, 5.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    gravity = EventTerm(
        func=mdp.randomize_physics_scene_gravity,
        mode="interval",
        is_global_time=True,
        interval_range_s=(8.0, 8.0),
        params={
            "gravity_distribution_params": ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
            "operation": "add",
            "distribution": "uniform",
        },
    )


@configclass
class B1Z1ComplianceEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.0
    decimation = 4
    action_space = 19
    observation_space = 870
    state_space = 886

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        gravity=(0.0, 0.0, -9.81),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
        physx=PhysxCfg(
            solver_type=1,
            max_position_iteration_count=4,
            max_velocity_iteration_count=0,
            enable_external_forces_every_iteration=True,
            bounce_threshold_velocity=0.5,
            friction_offset_threshold=0.01,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4000, env_spacing=5.0, replicate_physics=True)
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=0,
            size=(5.0, 5.0),
            border_width=0.0,
            num_rows=20,
            num_cols=20,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "random_rough": HfRandomUniformTerrainCfg(
                    proportion=1.0, noise_range=(0.0, 0.25), noise_step=0.01, border_width=0.25,
                )
            },
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = B1_Z1_CFG
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0, history_length=3, track_air_time=True,
    )
    events: EventCfg = EventCfg()
    commands: CommandsCfg = CommandsCfg()
    randomization: RandomizationCfg = RandomizationCfg()
    rewards: RewardScalesCfg = RewardScalesCfg()

    action_scale: float = 0.25
    arm_scale_reduction: float = 2.0
    history_length: int = 10
    clip_actions: float = 10.0
    clip_observations: float = 100.0
    add_observation_noise: bool = True
    only_positive_rewards: bool = True
    total_reward_scale: float = 0.2
    tracking_sigma_v: float = 0.25
    tracking_sigma_yaw: float = 0.25
    force_sigma: float = 1.0 / 50.0
    max_foot_contact_force: float = 550.0
    terminal_body_height: float = 0.3
    terminal_body_orientation: float = 0.9
    swing_ratio: float = 0.3
    stance_ratio: float = 0.3
    stance_width: float = 0.45
    stance_length: float = 0.65
    footswing_height: float = 0.10
