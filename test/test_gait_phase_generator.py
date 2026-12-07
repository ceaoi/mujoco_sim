"""Gait math tests independent of the deployment, gamepad and viewer imports."""

import numpy as np
import pytest
import torch

from mujoco_sim.configs import XgFlatConfig, XgTsGaitConfig, ZgTsGaitConfig
from mujoco_sim.utils.gait_phase_generator import (
    XgGaitPhaseGenerator,
    ZgGaitPhaseGenerator,
    ZgTrainingGaitPhaseGenerator,
)


@pytest.mark.parametrize("fixed_period", [None, 0.5, 0.36])
def test_zg_matches_float32_torch_reference_over_long_sequences(fixed_period):
    config = ZgTsGaitConfig(gait_period=fixed_period)
    gait = ZgTrainingGaitPhaseGenerator(config)
    clock = torch.zeros(1, dtype=torch.float32)
    dt = config.simulation_dt * config.control_decimation
    cases = [
        ((0.0, 0.0, 0.0), 10),
        ((2.0, 0.0, 0.0), 10),
        ((0.0, 0.01, 0.0), 10),
        ((0.0, 0.008, 0.008), 57),
        ((0.0, -0.2, 0.0), 1500),
        ((0.0, 0.0, -0.3), 21),
        ((2.0, 0.0, 0.3), 100),
        ((-2.1, 0.0, -0.3), 100),
        ((3.0, 0.2, 0.3), 100),
        ((0.0, 0.3, 0.4), 100),
        ((0.0, -0.6, -0.8), 100),
        ((0.0, 0.15, 0.0), 100),
        ((0.0, 0.25, 0.0), 100),
        ((0.0, 0.95, 0.0), 100),
        ((0.0, 0.0, 0.0), 100),
    ]
    rng = np.random.default_rng(42)
    cases.extend((cmd, 1) for cmd in rng.uniform(-3.0, 3.0, size=(1000, 3)))
    cases.append(((0.0, 0.0, 0.0), 100))
    for command, steps in cases:
        cmd = torch.tensor(np.asarray(command)[None], dtype=torch.float32)
        cmd_abs = cmd.abs()
        turning = cmd_abs[:, 2] > config.gait_command_threshold
        mode = (
            (cmd_abs[:, 1] > config.gait_command_threshold)
            | (turning & (cmd_abs[:, 0] < config.gait_turning_speed_threshold))
        ).long()
        mode += 2 * ((mode == 0) & turning).long()
        if fixed_period is None:
            norm = cmd_abs[:, 1:3].norm(dim=1).clamp(0.1, 1.0)
            period = torch.round((0.5 - (norm - 0.1) * 0.2) / 0.02) * 0.02
        else:
            period = torch.full((1,), fixed_period, dtype=torch.float32)
        for _ in range(steps):
            reset = (mode != 1) & (clock <= dt)
            clock.add_(dt).remainder_(period).masked_fill_(reset, 0.0)
            angle = clock * (2 * torch.pi / period)
            expected = torch.stack((angle.sin(), angle.cos().masked_fill(reset, 0.0)), dim=-1)[0]
            actual = gait.update(cmd[0].numpy())
            np.testing.assert_allclose(actual, expected.numpy(), rtol=0.0, atol=1e-6)
            assert gait.clock == clock.item()
            assert gait.period == period.item()
            assert gait.walk_mode == mode.item()
            assert type(gait.walk_mode) is int
            for value in (gait.clock, gait.period, gait.phase_a, gait.phase_b):
                assert isinstance(value, np.float32)
            assert actual.dtype == np.float32
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("signal", ["lateral", "turning"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("relative, active", [(0.99, False), (1.0, False), (1.01, True)])
def test_zg_command_thresholds_are_strict_and_symmetric(signal, sign, relative, active):
    config = ZgTsGaitConfig()
    gait = ZgTrainingGaitPhaseGenerator(config)
    cmd = np.zeros(3, dtype=np.float32)
    cmd[1 if signal == "lateral" else 2] = sign * relative * config.gait_command_threshold
    gait.update(cmd)
    assert gait.walk_mode == int(active)
    if not active:
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("speed, expected", [(1.99999, 1), (2.0, 2), (2.00001, 2)])
def test_zg_turning_forward_speed_boundary(sign, speed, expected):
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig())
    gait.update(np.array([sign * speed, 0.0, -0.2]))
    assert gait.walk_mode == expected
    if expected == 2:
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize("yaw", [-0.010001, -0.01, -0.009999, 0.009999, 0.01, 0.010001])
def test_zg_high_speed_turning_command_boundary(yaw):
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig())
    gait.update(np.array([2.0, 0.0, yaw]))
    assert gait.walk_mode == (2 if abs(yaw) > 0.01 else 0)
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


def test_zg_lateral_command_takes_priority_and_subthreshold_commands_do_not_combine():
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig())
    gait.update(np.array([0.0, 0.008, 0.008]))
    assert gait.walk_mode == 0
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    gait.update(np.array([3.0, -0.2, 0.2]))
    assert gait.walk_mode == 1
    assert gait.clock == gait.dt


@pytest.mark.parametrize("source, target", [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)])
@pytest.mark.parametrize("old_clock", [0.0, 0.02, 0.1])
def test_zg_mode_transitions_reset_only_at_clock_boundary(source, target, old_clock):
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig(gait_period=0.5))
    commands = {0: np.zeros(3), 1: np.array([0.0, 0.2, 0.0]), 2: np.array([2.0, 0.0, 0.2])}
    gait.update(commands[source])
    assert gait.walk_mode == source
    gait.clock = np.float32(old_clock)
    gait.update(commands[target])
    assert gait.walk_mode == target
    if target != 1 and old_clock <= 0.02:
        assert gait.clock == 0.0
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    else:
        assert gait.clock == np.float32(old_clock) + gait.dt
    for _ in range(100):
        gait.update(commands[target])
    if target != 1:
        np.testing.assert_array_equal(gait.observation, [0.0, 0.0])


@pytest.mark.parametrize(
    "norm, period",
    [
        (0.0, 0.50),
        (0.1, 0.50),
        (0.2, 0.48),
        (0.5, 0.42),
        (1.0, 0.32),
        (2.0, 0.32),
        (0.149, 0.50),
        (0.150, 0.50),
        (0.151, 0.48),
        (0.249, 0.48),
        (0.250, 0.48),
        (0.251, 0.46),
        (0.949, 0.34),
        (0.950, 0.32),
        (0.951, 0.32),
    ],
)
def test_zg_dynamic_period_mapping(norm, period):
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig())
    gait.update(np.array([0.0, norm, 0.0]))
    assert gait.period == pytest.approx(period)


def test_zg_dynamic_period_uses_lateral_yaw_norm_and_preserves_seconds_clock():
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig())
    gait.clock = np.float32(0.45)
    gait.update(np.array([7.0, 0.3, 0.4, 99.0]))
    assert gait.period == pytest.approx(0.42)
    assert gait.clock == pytest.approx(0.05)
    previous_clock = gait.clock
    gait.update(np.array([-70.0, -0.6, -0.8, -99.0]))
    assert gait.period == pytest.approx(0.32)
    assert gait.clock == previous_clock + gait.dt
    period = gait.period
    gait.reset()
    assert gait.period == period
    assert gait.clock == gait.phase_a == gait.phase_b == 0.0
    assert gait.walk_mode == 0
    gait.update(np.zeros(3))
    assert gait.period == pytest.approx(0.5)


def test_zg_reset_reading_and_active_wrap():
    gait = ZgTrainingGaitPhaseGenerator(ZgTsGaitConfig(gait_period=0.04))
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    cmd = np.array([0.0, 0.2, 0.0])
    gait.update(cmd)
    before = gait.observation
    copy = gait.observation
    copy[:] = 99.0
    for _ in range(3):
        np.testing.assert_array_equal(gait.observation, before)
        assert gait.clock == gait.dt
    gait.update(cmd)
    assert gait.clock == 0.0
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])
    gait.update(np.zeros(3))
    np.testing.assert_array_equal(gait.observation, [0.0, 0.0])
    gait.reset()
    assert gait.clock == gait.phase_a == gait.phase_b == 0.0
    assert gait.walk_mode == 0


@pytest.mark.parametrize("signal", ["com_vy", "ay", "wx", "wz"])
def test_legacy_xg_flat_motion_triggers_are_unchanged(signal):
    config = XgFlatConfig()
    gait = ZgGaitPhaseGenerator(config)
    vy = 100.0 if signal == "com_vy" else 0.0
    ay = -1.01 * config.gait_acceleration_threshold if signal == "ay" else 0.0
    omega = np.zeros(3)
    if signal in ("wx", "wz"):
        omega[0 if signal == "wx" else 2] = -1.01 * config.gait_angular_velocity_threshold
    gait.update(np.array([3.0, 0.0, 0.2]), vy, ay, omega)
    assert gait.walk_mode == (2 if signal == "com_vy" else 1)
    assert gait.period == np.float32(config.gait_period)


def test_legacy_xg_flat_matches_original_torch_reference():
    config = XgFlatConfig()
    gait = ZgGaitPhaseGenerator(config)
    clock = torch.zeros(1, dtype=torch.float32)
    dt = config.simulation_dt * config.control_decimation
    rng = np.random.default_rng(24)
    for command, ay, omega in zip(
        rng.uniform(-3.0, 3.0, (1000, 3)),
        rng.uniform(-10.0, 10.0, 1000),
        rng.uniform(-5.0, 5.0, (1000, 3)),
        strict=True,
    ):
        cmd = torch.tensor(command, dtype=torch.float32)
        acceleration = torch.tensor(ay, dtype=torch.float32)
        angular_velocity = torch.tensor(omega, dtype=torch.float32)
        turning = cmd[2].abs() > config.gait_command_threshold
        active = (
            (cmd[1].abs() > config.gait_command_threshold)
            | (turning & (cmd[0].abs() < config.gait_turning_speed_threshold))
            | (acceleration.abs() > config.gait_acceleration_threshold)
            | (angular_velocity[0].abs() > config.gait_angular_velocity_threshold)
            | (angular_velocity[2].abs() > config.gait_angular_velocity_threshold)
        )
        mode = 1 if active else (2 if turning else 0)
        reset = (mode != 1) & (clock <= dt)
        clock.add_(dt).remainder_(config.gait_period).masked_fill_(reset, 0.0)
        angle = clock * (2 * torch.pi / config.gait_period)
        expected = torch.stack((angle.sin(), angle.cos().masked_fill(reset, 0.0)), dim=-1)[0]
        actual = gait.update(cmd.numpy(), 0.0, ay, omega)
        np.testing.assert_allclose(actual, expected.numpy(), rtol=0.0, atol=1e-6)
        assert gait.clock == clock.item()
        assert gait.walk_mode == mode


def test_xg_ts_generator_keeps_original_reset_behavior():
    gait = XgGaitPhaseGenerator(XgTsGaitConfig())
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])
    gait.update(np.zeros(3), 0.0, np.zeros(3))
    np.testing.assert_array_equal(gait.observation, [0.0, 1.0])
