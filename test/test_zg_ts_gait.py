from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from mujoco_sim import run_script
from mujoco_sim.configs import (
    MUJOCO_SIM_ROOT,
    PROJECT_ROOT,
    WheelLeggedConfig,
    XgFlatConfig,
    XgTsGaitConfig,
    ZgTsGaitConfig,
)
from mujoco_sim.scripts.xg_ts import XgTsDeploy
from mujoco_sim.scripts.zg_ts_gait import ZgTsGaitDeploy
from mujoco_sim.utils.gait_phase_generator import XgGaitPhaseGenerator, ZgGaitPhaseGenerator


@pytest.fixture(params=[XgFlatConfig, ZgTsGaitConfig], ids=["xg_flat", "zg"])
def gait_config(request):
    return request.param()


def test_config_and_real_model_joint_mapping():
    config = ZgTsGaitConfig()
    assert ZgTsGaitConfig.__bases__ == (WheelLeggedConfig,)
    assert config.policy_path == PROJECT_ROOT / "logs/rsl_rl/zg_student/1_exported/policy.onnx"
    assert config.xml_path == PROJECT_ROOT / "wl_loco/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml"
    assert config.terrain_xml_path == MUJOCO_SIM_ROOT / "assets/terrains/rough_stairs.xml"
    assert config.simulation_dt == 0.0005
    assert config.control_decimation == 40
    assert config.kpsPos == (160.0,) * 12
    assert config.kdsPos == (3.0,) * 12
    assert config.kpsVel == (0.0,) * 4
    assert config.kdsVel == (0.5,) * 4
    assert config.default_angles_leg == (-0.05, 0.05, -0.05, 0.05, 0.4, 0.4, -0.4, -0.4, -0.8, -0.8, 0.8, 0.8)
    assert (config.action_scale_pos, config.action_scale_vel) == (0.5, 20.0)
    assert config.num_obs == 55 and config.num_actions == 16 and config.is_rnn
    assert config.num_actions_pos == 12 and config.num_obs_hist == 10
    assert config.cmd_init == (0.0, 0.0, 0.0)
    assert config.cmd_range == (4.0, 1.5, 1.5)
    assert config.cmd_deadzone == (0.0001, 0.01, 0.01)
    assert config.max_command_rate == (5.0, 5.0, 5.0)
    assert config.wheel_action_vel_deadzone == 0.0
    assert not config.wheel_stop_pid_enabled
    assert (config.wheel_stop_pid_kp, config.wheel_stop_pid_ki, config.wheel_stop_pid_kd) == (1.0, 2.0, 0.00005)
    assert config.wheel_stop_pid_output_limit == 20.0
    assert config.gait_period == 0.5
    assert config.gait_command_threshold == 0.01
    assert config.gait_lateral_velocity_threshold == 0.75
    assert config.gait_turning_speed_threshold == 2.0
    assert config.gait_acceleration_threshold == 5.0
    assert config.gait_angular_velocity_threshold == 2.5
    with pytest.raises(FrozenInstanceError):
        config.gait_period = 1.0

    robot = mujoco.MjModel.from_xml_path(str(config.xml_path))
    ordered_names = [
        f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf", "wheel") for leg in ("FL", "FR", "RL", "RR")
    ]
    state_indices = (*config.leg_joint_idx, *config.wheel_joint_idx)
    action_indices = (*config.leg_actions_to_mujoco, *config.wheel_actions_to_mujoco)
    assert robot.nu == 16
    assert [robot.joint(i + 1).name for i in state_indices] == ordered_names
    assert [robot.actuator(i).name for i in action_indices] == [f"{name}_motor" for name in ordered_names]
    assert [int(robot.actuator_trnid[i, 0]) for i in action_indices] == [i + 1 for i in state_indices]


@pytest.mark.parametrize("extra_motion_triggers", [False, True])
def test_phases_match_independent_torch_reference_over_long_sequences(extra_motion_triggers, gait_config):
    config = gait_config
    gait = ZgGaitPhaseGenerator(config)
    clock = torch.zeros(1, dtype=torch.float32)
    dt = config.simulation_dt * config.control_decimation
    cases = [
        ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 10),
        ((2.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 10),
        ((0.0, 0.01, 0.0), 5.0, (0.5, 0.0, -0.5), 10),
        ((0.0, 0.008, 0.008), 0.0, (0.0, 0.0, 0.0), 57),
        ((0.0, -0.2, 0.0), 0.0, (0.0, 0.0, 0.0), 1500),
        ((0.0, 0.0, -0.3), 0.0, (0.0, 0.0, 0.0), 21),
        ((0.0, 0.0, 0.0), 5.00001, (0.0, 0.0, 0.0), 25),
        ((0.0, 0.0, 0.0), -5.00001, (0.0, 0.0, 0.0), 25),
        ((0.0, 0.0, 0.0), 0.0, (-2.6, 0.0, 0.0), 25),
        ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 2.6), 25),
        ((0.0, 0.0, 0.0), 0.0, (0.0, 2.0, 0.0), 100),
        ((0.0, 0.0, 0.02), 0.0, (0.0, 0.0, 0.0), 5),
        ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0), 100),
    ]
    # Insert mode 2 and COM velocity triggers, including mode 1 taking priority.
    cases = [(command, 0.0, ay, omega, steps) for command, ay, omega, steps in cases]
    cases[6:6] = [
        ((2.0, 0.0, 0.3), 0.0, 0.0, (0.0, 0.0, 0.0), 100),
        ((-2.1, 0.0, -0.3), 0.0, 0.0, (0.0, 0.0, 0.0), 100),
        ((-2.1, 0.0, -0.3), -0.75001, 0.0, (0.0, 0.0, 0.0), 100),
        ((2.1, 0.0, 0.3), 0.0, 5.1, (0.0, 0.0, 0.0), 100),
    ]
    for command, velocity, acceleration, angular_velocity, steps in cases:
        if not extra_motion_triggers:
            acceleration, angular_velocity = 0.0, (0.0, 0.0, 0.0)
        cmd = torch.tensor([command], dtype=torch.float32)
        omega = torch.tensor([angular_velocity], dtype=torch.float32)
        ay = torch.tensor([acceleration], dtype=torch.float32)
        vy = torch.tensor([velocity], dtype=torch.float32)
        turning = cmd[:, 2].abs() > config.gait_command_threshold
        mode = (
            (cmd[:, 1].abs() > config.gait_command_threshold)
            | (turning & (cmd[:, 0].abs() < config.gait_turning_speed_threshold))
            | (vy.abs() > config.gait_lateral_velocity_threshold)
            | (ay.abs() > config.gait_acceleration_threshold)
            | (omega[:, 0].abs() > config.gait_angular_velocity_threshold)
            | (omega[:, 2].abs() > config.gait_angular_velocity_threshold)
        ).long()
        mode += 2 * ((mode == 0) & turning).long()
        for _ in range(steps):
            reset = (mode != 1) & (clock <= dt)
            clock.add_(dt).remainder_(config.gait_period).masked_fill_(reset, 0.0)
            angle = clock * (2 * torch.pi / config.gait_period)
            expected = torch.stack((angle.sin(), angle.cos().masked_fill(reset, 0.0)), dim=-1)[0]
            actual = gait.update(cmd[0].numpy(), velocity, acceleration, omega[0].numpy())
            np.testing.assert_allclose(actual, expected.numpy(), rtol=0.0, atol=1.0e-6)
            assert gait.clock == clock.item()
            assert gait.walk_mode == mode.item()
            assert type(gait.walk_mode) is int
            assert isinstance(gait.clock, np.float32)
            assert isinstance(gait.phase_a, np.float32) and isinstance(gait.phase_b, np.float32)
            assert actual.dtype == np.float32
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("speed, expected", [(1.99999, 1), (2.0, 2), (2.00001, 2)])
def test_turning_forward_speed_boundary(sign, speed, expected, gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    gait.update(np.array([sign * speed, 0.0, -0.2]), 0.0, 0.0, np.zeros(3))
    assert gait.walk_mode == expected
    if expected == 2:
        assert gait.clock == 0.0
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("yaw", [-0.010001, -0.01, -0.009999, 0.009999, 0.01, 0.010001])
def test_high_speed_turning_command_boundary(yaw, gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    gait.update(np.array([2.0, 0.0, yaw]), 0.0, 0.0, np.zeros(3))
    assert gait.walk_mode == (2 if abs(yaw) > 0.01 else 0)
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("signal", ["cmd_y", "com_vy", "ay", "wx", "wz"])
def test_mode_one_triggers_take_priority_over_high_speed_turning(signal, gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    command = np.array([3.0, -0.2 if signal == "cmd_y" else 0.0, 0.2])
    vy = -0.8 if signal == "com_vy" else 0.0
    ay = -5.1 if signal == "ay" else 0.0
    omega = np.zeros(3)
    if signal in ("wx", "wz"):
        omega[0 if signal == "wx" else 2] = -1.01 * gait_config.gait_angular_velocity_threshold
    gait.update(command, vy, ay, omega)
    assert gait.walk_mode == 1
    assert gait.clock == gait.dt


def test_subthreshold_lateral_and_yaw_commands_do_not_combine_by_norm(gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    gait.update(np.array([0.0, 0.008, 0.008]), 0.0, 0.0, np.zeros(3))
    assert gait.walk_mode == 0
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("source, target", [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)])
@pytest.mark.parametrize("old_clock", [0.0, 0.02, 0.1])
def test_mode_transitions_reset_only_at_clock_boundary(source, target, old_clock, gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    commands = {0: np.zeros(3), 1: np.array([0.0, 0.2, 0.0]), 2: np.array([2.0, 0.0, 0.2])}
    gait.update(commands[source], 0.0, 0.0, np.zeros(3))
    assert gait.walk_mode == source
    gait.clock = np.float32(old_clock)
    gait.update(commands[target], 0.0, 0.0, np.zeros(3))
    assert gait.walk_mode == target
    if target != 1 and old_clock <= 0.02:
        assert gait.clock == 0.0
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    else:
        expected = np.float32(old_clock) + gait.dt
        assert gait.clock == expected
        angle = float(expected) * (2 * np.pi / gait_config.gait_period)
        np.testing.assert_allclose(gait.observation, [np.sin(angle), np.cos(angle)], atol=1e-6)
    for _ in range(100):
        gait.update(commands[target], 0.0, 0.0, np.zeros(3))
    if target != 1:
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    gait.reset()
    assert gait.walk_mode == 0
    assert gait.clock == 0.0
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("signal", ["vy", "wz_cmd", "com_vy", "ay", "wx", "wz"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("relative_value, active", [(0.99, False), (1.0, False), (1.01, True)])
def test_trigger_thresholds_are_strict_and_symmetric(signal, sign, relative_value, active, gait_config):
    config = gait_config
    gait = ZgGaitPhaseGenerator(config)
    cmd = np.zeros(3, dtype=np.float32)
    omega = np.zeros(3, dtype=np.float32)
    ay = 0.0
    vy = 0.0
    if signal in ("vy", "wz_cmd"):
        cmd[1 if signal == "vy" else 2] = sign * relative_value * config.gait_command_threshold
    elif signal == "ay":
        ay = sign * relative_value * config.gait_acceleration_threshold
    elif signal == "com_vy":
        vy = sign * relative_value * config.gait_lateral_velocity_threshold
    else:
        omega[0 if signal == "wx" else 2] = sign * relative_value * config.gait_angular_velocity_threshold
    gait.update(cmd, vy, ay, omega)
    assert gait.walk_mode == int(active)
    assert type(gait.walk_mode) is int
    if not active:
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


def test_reset_reading_pitch_and_inclusive_stop_boundary(gait_config):
    gait = ZgGaitPhaseGenerator(gait_config)
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    for pitch_rate in (-10.0, 10.0):
        gait.update(np.zeros(3), 0.0, 0.0, np.array([0.0, pitch_rate, 0.0]))
        assert gait.walk_mode == 0
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])

    gait.update(np.array([0.0, 0.2, 0.0]), 0.0, 0.0, np.zeros(3))
    assert gait.clock == gait.dt
    before = gait.observation
    changed_copy = gait.observation
    changed_copy[:] = 99.0
    for _ in range(3):
        np.testing.assert_array_equal(gait.observation, before)
        assert gait.clock == gait.dt
    gait.update(np.zeros(3), 0.0, 0.0, np.zeros(3))
    assert gait.clock == 0.0
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])

    gait.update(np.array([0.0, 0.2, 0.0]), 0.0, 0.0, np.zeros(3))
    gait.reset()
    assert gait.clock == gait.phase_a == gait.phase_b == 0.0
    assert gait.walk_mode == 0
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


def test_active_wrap_keeps_cosine_and_stopping_finishes_current_cycle(gait_config):
    gait = ZgGaitPhaseGenerator(replace(gait_config, gait_period=0.04))
    cmd = np.array([0.0, 0.2, 0.0])
    for _ in range(2):
        gait.update(cmd, 0.0, 0.0, np.zeros(3))
    assert gait.clock == 0.0
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])

    gait = ZgGaitPhaseGenerator(gait_config)
    for _ in range(3):
        gait.update(cmd, 0.0, 0.0, np.zeros(3))
    clock = gait.clock
    gait.update(np.zeros(3), 0.0, 0.0, np.zeros(3))
    assert gait.clock == clock + gait.dt
    assert gait.walk_mode == 0
    for _ in range(100):
        gait.update(np.zeros(3), 0.0, 0.0, np.zeros(3))
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


def test_xg_generator_keeps_original_reset_behavior():
    gait = XgGaitPhaseGenerator(XgTsGaitConfig())
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])
    gait.update(np.zeros(3), 0.0, np.zeros(3))
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])


@pytest.mark.parametrize("yaw", [0.0, 0.7, np.pi / 2])
@pytest.mark.parametrize("omega", [(0.0, 0.0, 0.0), (0.2, -0.3, 0.7)])
def test_com_velocity_and_acceleration_include_base_rotation_and_offset(yaw, omega):
    deploy = object.__new__(ZgTsGaitDeploy)
    deploy.robot = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base_link"><freejoint/>'
        '<inertial pos="0.1 0.2 0.3" mass="1" diaginertia="1 1 1"/>'
        "</body></worldbody></mujoco>"
    )
    deploy.data = mujoco.MjData(deploy.robot)
    deploy._base_body_id = 1
    deploy._base_dof_adr = 0
    deploy._base_com_jacobian = np.zeros((3, deploy.robot.nv))
    deploy._base_com_jacobian_dot = np.zeros_like(deploy._base_com_jacobian)
    deploy.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    world_velocity = np.array([1.0, -2.0, 0.4])
    world_acceleration = np.array([2.0, -1.0, 0.3])
    angular_acceleration = np.array([-0.5, 0.8, 1.2])
    deploy.data.qvel[:3] = world_velocity
    deploy.data.qvel[3:6] = omega
    mujoco.mj_forward(deploy.robot, deploy.data)
    deploy.data.qacc[:3] = world_acceleration
    deploy.data.qacc[3:6] = angular_acceleration
    rotation = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    offset = np.array([0.1, 0.2, 0.3])
    expected_velocity = rotation.T @ world_velocity + np.cross(omega, offset)
    expected_acceleration = (
        rotation.T @ world_acceleration
        + np.cross(angular_acceleration, offset)
        + np.cross(omega, np.cross(omega, offset))
    )
    vy, ay, angular_velocity = deploy._zg_base_gait_state()
    assert vy == pytest.approx(expected_velocity[1], abs=1e-12)
    assert ay == pytest.approx(expected_acceleration[1], abs=1e-12)
    np.testing.assert_array_equal(angular_velocity, omega)


def test_policy_timing_and_observation_order_use_completed_interval_command(monkeypatch):
    deploy = object.__new__(ZgTsGaitDeploy)
    deploy.robot = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="base_link"><freejoint/>'
        '<geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
    )
    deploy.data = mujoco.MjData(deploy.robot)
    deploy.counter = 0
    deploy.control_decimation = 40
    deploy.cmd = np.zeros(3, dtype=np.float32)
    deploy.obs = np.zeros(55, dtype=np.float32)
    deploy.gait = ZgGaitPhaseGenerator(ZgTsGaitConfig())
    deploy._zg_base_gait_state = lambda: (0.0, 0.0, np.zeros(3))
    deploy.send_plotjuggler_data = lambda *args: None
    observed = []
    updates = []
    update = deploy.gait.update

    def tracked_update(cmd, *state):
        updates.append((cmd.copy(), state))
        return update(cmd, *state)

    deploy.gait.update = tracked_update

    def parent_observations(self):
        self.obs[:53] = np.arange(53)

    def parent_step(self):
        if self.counter % self.control_decimation == 0:
            self.cmd[:] = [0.0, 0.2 if self.counter < 80 else 0.0, 0.0]
            self.update_obs()
            observed.append(self.obs.copy())
        self.counter += 1

    monkeypatch.setattr(XgTsDeploy, "update_obs", parent_observations)
    monkeypatch.setattr(XgTsDeploy, "step", parent_step)
    for _ in range(81):
        deploy.step()
    assert len(observed) == 3
    np.testing.assert_array_equal(observed[0][53:], [0.0, 0.0])
    for obs, clock in zip(observed[1:], [0.02, 0.04], strict=True):
        angle = 2 * np.pi * clock / deploy.gait.period
        np.testing.assert_allclose(obs[53:], [np.sin(angle), np.cos(angle)], atol=1.0e-6)
    for obs in observed:
        np.testing.assert_array_equal(obs[:53], np.arange(53))
    assert deploy.gait.walk_mode == 1  # The newest zero command has not completed an interval yet.
    assert len(updates) == 2
    for cmd, _ in updates:
        np.testing.assert_array_equal(cmd, np.array([0.0, 0.2, 0.0], dtype=np.float32))
    clock = deploy.gait.clock
    for _ in range(3):
        deploy.update_obs()
    assert deploy.gait.clock == clock
    for _ in range(40):
        deploy.step()
    assert deploy.gait.clock == np.float32(0.06)
    assert deploy.gait.walk_mode == 0
    assert len(updates) == 3
    np.testing.assert_array_equal(updates[-1][0], [0.0, 0.0, 0.0])


class ScriptedGamepad:
    command = (0.0, 0.0, 0.0)

    def poll(self):
        return True

    def get_cmd(self):
        return self.command

    def is_axis_pressed(self, *args, **kwargs):
        return False

    def is_button_pressed(self, *args, **kwargs):
        return False


def test_real_zg_policy_runs_500_control_intervals_headless(monkeypatch):
    def no_hardware_gamepad(self):
        self.gamepad = ScriptedGamepad()
        self.remote_enabled = False

    monkeypatch.setattr(ZgTsGaitDeploy, "_init_gamepad", no_hardware_gamepad)
    deploy = ZgTsGaitDeploy(ZgTsGaitConfig(plotjuggler_enabled=False))
    assert isinstance(deploy.gait, ZgGaitPhaseGenerator)
    assert not Path(deploy._scene_directory.name).exists()
    assert [(item.name, item.shape) for item in deploy.policy.get_inputs()] == [
        ("policy_obs", [1, 55]),
        ("h_in", [3, 1, 256]),
        ("c_in", [3, 1, 256]),
    ]
    assert [(item.name, item.shape) for item in deploy.policy.get_outputs()] == [
        ("actions", [1, 16]),
        ("h_out", [3, 1, 256]),
        ("c_out", [3, 1, 256]),
    ]
    deploy.reset()
    assert deploy.data.qpos[2] == 0.62
    mujoco.mj_forward(deploy.robot, deploy.data)
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
    commands = [
        (0.0, 0.0, 0.0),
        (0.2, 0.0, 0.0),
        (0.0, 0.2, 0.0),
        (0.0, 0.0, 0.2),
        (0.0, 0.0, 0.0),
    ]
    for command in commands:
        deploy.gamepad.command = command
        for _ in range(100):
            for _ in range(deploy.control_decimation):
                deploy.step()
            if deploy.counter == deploy.control_decimation:
                np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
            assert deploy.model_in.shape == (55,)
            for values in (
                deploy.obs,
                deploy.action,
                deploy.tau,
                deploy.h_in,
                deploy.c_in,
                deploy.data.qpos,
                deploy.data.qvel,
            ):
                assert np.isfinite(values).all()
    assert deploy.counter == 500 * deploy.control_decimation
    assert deploy.data.time == pytest.approx(10.0)
    for warning in (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
    ):
        assert deploy.data.warning[warning].number == 0
    print(f"ZG_TS_GAIT_HEADLESS_OK intervals=500 time={deploy.data.time:.2f}s")
    deploy.reset()
    assert deploy.counter == 0
    assert deploy.data.qpos[2] == 0.62
    assert deploy.gait.clock == 0.0
    assert deploy.gait.walk_mode == 0
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
    assert not deploy.h_in.any() and not deploy.c_in.any()


def test_run_script_discovers_zg_ts_gait(monkeypatch):
    executed = []
    monkeypatch.setattr(run_script, "configure_headless_mujoco_gl", lambda: False)
    monkeypatch.setattr(run_script.runpy, "run_path", lambda path, run_name: executed.append((Path(path), run_name)))
    run_script.main(["--filename=zg_ts_gait"])
    assert executed == [(Path(run_script.WORK_DIR) / "scripts/zg_ts_gait.py", "__main__")]
