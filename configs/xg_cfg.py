from dataclasses import dataclass
from pathlib import Path

from .base_cfg import MUJOCO_SIM_ROOT, PROJECT_ROOT, WheelLeggedConfig


@dataclass(frozen=True, kw_only=True)
class XgFlatConfig(WheelLeggedConfig):
    """XG feed-forward policy deployment on flat terrain."""

    policy_path: Path = PROJECT_ROOT / "logs/rsl_rl/xg_flat/1_exported/policy.onnx"
    xml_path: Path = PROJECT_ROOT / "wl_locox/wl_loco/assets/robots/xg/mjcf/mjcf/xg.xml"

    simulation_dt: float = 0.0005
    control_decimation: int = 40

    # MuJoCo groups joints by leg; training groups actions by joint type.
    leg_joint_idx: tuple[int, ...] = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14)
    leg_joint_idxx: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
    wheel_joint_idx: tuple[int, ...] = (3, 7, 11, 15)
    leg_actions_to_mujoco: tuple[int, ...] = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14)
    wheel_actions_to_mujoco: tuple[int, ...] = (3, 7, 11, 15)

    kpsPos: tuple[float, ...] = (40.0,) * 12
    kdsPos: tuple[float, ...] = (3.0,) * 12
    kpsVel: tuple[float, ...] = (0.0,) * 4
    kdsVel: tuple[float, ...] = (0.2,) * 4
    default_angles_leg: tuple[float, ...] = (
        0.0, 0.0, 0.0, 0.0,
        0.4, 0.4, -0.4, -0.4,
        -0.8, -0.8, 0.8, 0.8,
    )

    max_command_rate: tuple[float, ...] = (5.0, 5.0, 5.0)
    action_scale_pos: float = 0.5
    action_scale_vel: float = 20.0

    num_actions: int = 16
    num_actions_pos: int = 12
    num_obs: int = 55
    num_obs_hist: int = 10

    cmd_init: tuple[float, ...] = (0.0, 0.0, 0.0)
    cmd_range: tuple[float, ...] = (2.0, 0.5, 1.5)
    cmd_deadzone: tuple[float, ...] = (0.0001, 0.01, 0.01)
    wheel_action_vel_deadzone: float = 0.0
    wheel_stop_pid_enabled: bool = True
    wheel_stop_pid_kp: float = 1.0
    wheel_stop_pid_ki: float = 2.0
    wheel_stop_pid_kd: float = 0.00005
    wheel_stop_pid_output_limit: float = 20.0
    is_rnn: bool = False

    gait_period: float = 0.4
    gait_command_threshold: float = 0.01
    gait_turning_speed_threshold: float = 2.0
    gait_acceleration_threshold: float = 5.0
    gait_angular_velocity_threshold: float = 2.5


@dataclass(frozen=True, kw_only=True)
class XgTsConfig(XgFlatConfig):
    """XG recurrent student deployment on rough terrain."""

    policy_path: Path = PROJECT_ROOT / "logs/rsl_rl/xg_student/1_exported/policy.onnx"
    terrain_xml_path: Path | None = MUJOCO_SIM_ROOT / "assets/terrains/rough_stairs.xml"
    num_obs: int = 53
    default_angles_leg: tuple[float, ...] = (
        -0.05, 0.05, -0.05, 0.05,
        0.4, 0.4, -0.4, -0.4,
        -0.8, -0.8, 0.8, 0.8,
    )
    is_rnn: bool = True


@dataclass(frozen=True, kw_only=True)
class XgTsGaitConfig(XgTsConfig):
    """XG student with two gait phases appended to its 53-D policy observations."""

    num_obs: int = 55
    gait_period: float = 0.32
    gait_command_threshold: float = 0.01
    gait_acceleration_threshold: float = 5.0
    gait_angular_velocity_threshold: float = 0.5


@dataclass(frozen=True, kw_only=True)
class XgFallRecConfig(XgTsConfig):
    """50-D recurrent fall-recovery student with passive, randomized resets."""

    policy_path: Path = PROJECT_ROOT / "logs/rsl_rl/xg_fall_rec_s/1_exported/policy.onnx"
    terrain_xml_path: Path | None = None
    num_obs: int = 50
    num_obs_hist: int = 1
    wheel_action_vel_deadzone: float = 0.01
    wheel_stop_pid_enabled: bool = False
