from types import SimpleNamespace

import numpy as np

from mujoco_sim.configs import (
    XgFallRecConfig,
    XgFlatConfig,
    XgTsGaitConfig,
    ZgFallRecConfig,
    ZgGyrateConfig,
    ZgTsGaitConfig,
)
from mujoco_sim.scripts.base.base_wl import MujocoDeployWl, MujocoDeployWlVel, wheel_stop_pid


class _FakePolicy:
    def __init__(self, action):
        self._action = np.asarray(action, dtype=np.float32)[None, :]

    def run(self, output_names, inputs):
        self.last_obs = inputs["obs"].copy()
        return [self._action.copy()]

    def get_inputs(self):
        return [SimpleNamespace(name="obs")]

    def get_outputs(self):
        return [SimpleNamespace(name="action")]


def _make_deploy(action, cmd, wheel_velocity, kp=1.0, ki=0.0, kd=0.0):
    deploy = object.__new__(MujocoDeployWlVel)
    deploy.config = XgFlatConfig(
        wheel_stop_pid_kp=kp,
        wheel_stop_pid_ki=ki,
        wheel_stop_pid_kd=kd,
        wheel_stop_pid_output_limit=5.0,
        action_scale_vel=1.0,
    )
    deploy._make_onnx_session = lambda _: _FakePolicy(action)
    deploy._init_control()
    deploy.plotjuggler_enabled = False
    deploy.obs = np.zeros(53, dtype=np.float32)
    deploy.update_model_in()
    deploy.tau = np.zeros(16, dtype=np.float32)
    deploy.cmd = np.asarray(cmd, dtype=np.float32)
    deploy.counter = 0
    deploy.sim_dt = deploy.config.simulation_dt
    deploy.control_decimation = deploy.config.control_decimation
    deploy.ctrl_dt = deploy.sim_dt * deploy.control_decimation
    deploy.data = SimpleNamespace(qvel=np.zeros(22), qpos=np.zeros(23))
    deploy.data.qpos[3] = 1.0
    deploy.data.qvel[6 + deploy.wheel_joint_idx] = wheel_velocity
    return deploy


def test_wheel_stop_pid_computes_pid_terms_for_each_wheel():
    output, integral, previous_error = wheel_stop_pid(
        error=np.array([1.0, -2.0, 0.5, -0.5], dtype=np.float32),
        integral=np.zeros(4, dtype=np.float32),
        previous_error=np.zeros(4, dtype=np.float32),
        kp=1.0,
        ki=2.0,
        kd=0.5,
        dt=0.1,
        output_limit=100.0,
    )

    np.testing.assert_allclose(output, [6.2, -12.4, 3.1, -3.1], atol=1e-6)
    np.testing.assert_allclose(integral, [0.1, -0.2, 0.05, -0.05], atol=1e-6)
    np.testing.assert_allclose(previous_error, [1.0, -2.0, 0.5, -0.5])


def test_wheel_stop_pid_limits_output_and_prevents_integral_windup():
    output, integral, _ = wheel_stop_pid(
        error=np.array([10.0, -10.0, 10.0, -10.0], dtype=np.float32),
        integral=np.zeros(4, dtype=np.float32),
        previous_error=np.array([10.0, -10.0, 10.0, -10.0], dtype=np.float32),
        kp=1.0,
        ki=1.0,
        kd=0.0,
        dt=1.0,
        output_limit=5.0,
    )

    np.testing.assert_allclose(output, [5.0, -5.0, 5.0, -5.0])
    np.testing.assert_allclose(integral, np.zeros(4))

    _, unwinding_integral, _ = wheel_stop_pid(
        error=np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32),
        integral=np.array([10.0, -10.0, 10.0, -10.0], dtype=np.float32),
        previous_error=np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32),
        kp=0.0,
        ki=1.0,
        kd=0.0,
        dt=1.0,
        output_limit=5.0,
    )
    np.testing.assert_allclose(unwinding_integral, [9.0, -9.0, 9.0, -9.0])


def test_update_tau_adds_pid_only_for_zero_command_without_derivative_kick():
    action = np.concatenate(
        [np.zeros(12, dtype=np.float32), np.array([1.0, -1.0, 0.2, -0.2])]
    )
    deploy = _make_deploy(
        action=action,
        cmd=[0.0, 0.0, 0.0],
        wheel_velocity=[2.0, -2.0, 1.0, -1.0],
        kp=1.0,
        kd=100.0,
    )

    deploy.update_action()
    deploy.update_tau()

    policy_target = np.array([1.0, -1.0, 0.2, -0.2], dtype=np.float32)
    np.testing.assert_allclose(
        deploy.targ_dof_vel,
        policy_target + np.array([-2.0, 2.0, -1.0, 1.0], dtype=np.float32),
    )
    assert deploy.wheel_stop_pid_active


def test_every_sim_step_corrects_raw_action_and_next_policy_receives_last_correction():
    raw = np.arange(16, dtype=np.float32) / 16
    deploy = _make_deploy(raw, [0, 0, 0], [1] * 4, kp=0.1, ki=1.0, kd=0.0001)
    deploy.action_scale_vel = np.float32(20.0)
    deploy.update_action()
    np.testing.assert_array_equal(deploy.action, raw)
    assert not deploy.wheel_stop_pid_active

    for step in range(deploy.control_decimation):
        deploy.counter = step
        velocity = 1.0 if step == 0 else 0.5
        deploy.data.qvel[6 + deploy.wheel_joint_idx] = velocity
        deploy.update_tau()
        integral = -(1 + step * 0.5) * deploy.sim_dt
        derivative = 0.5 / deploy.sim_dt if step == 1 else 0.0
        expected = raw[12:] - 0.1 * velocity + integral + 0.0001 * derivative
        np.testing.assert_array_equal(deploy.action, raw)
        np.testing.assert_allclose(deploy.targ_dof_vel, expected * 20, atol=1e-5)
        np.testing.assert_allclose(
            deploy.tau[deploy.wheel_actions_to_mujoco], (expected * 20 - velocity) * deploy.kdsVel, atol=1e-6
        )

    deploy.update_obs()
    deploy.update_model_in()
    deploy.update_action()
    np.testing.assert_array_equal(deploy.policy.last_obs[0, 34:46], raw[:12])
    np.testing.assert_allclose(deploy.policy.last_obs[0, 46:50], expected, atol=1e-6)
    np.testing.assert_array_equal(deploy.action, raw)


def test_speed_gate_restores_policy_action_between_inferences():
    raw = np.ones(16, dtype=np.float32)
    deploy = _make_deploy(raw, [0, 0, 0], [1] * 4)
    deploy.update_action()
    deploy.update_tau()
    np.testing.assert_array_equal(deploy.action, raw)
    np.testing.assert_array_equal(deploy.targ_dof_vel, 0.0)

    deploy.data.qvel[6 + deploy.wheel_joint_idx] = 2.0
    deploy.update_tau()
    np.testing.assert_array_equal(deploy.action, raw)
    np.testing.assert_array_equal(deploy.targ_dof_vel, raw[12:])
    np.testing.assert_array_equal(deploy.wheel_stop_pid_integral, 0.0)
    assert not deploy.wheel_stop_pid_active


def test_nonzero_command_preserves_policy_target_and_clears_pid_state():
    action = np.concatenate(
        [np.zeros(12, dtype=np.float32), np.array([1.0, -1.0, 0.2, -0.2])]
    )
    deploy = _make_deploy(
        action=action,
        cmd=[0.1, 0.0, 0.0],
        wheel_velocity=[2.0, -2.0, 1.0, -1.0],
    )
    deploy.wheel_stop_pid_integral[:] = 3.0
    deploy.wheel_stop_pid_previous_error[:] = 2.0
    deploy.wheel_stop_pid_active = True

    deploy.update_action()
    deploy.update_tau()

    np.testing.assert_allclose(deploy.targ_dof_vel, [1.0, -1.0, 0.2, -0.2])
    np.testing.assert_allclose(deploy.wheel_stop_pid_integral, np.zeros(4))
    np.testing.assert_allclose(deploy.wheel_stop_pid_previous_error, np.zeros(4))
    assert not deploy.wheel_stop_pid_active


def test_disabled_pid_preserves_policy_target_and_clears_pid_state():
    action = np.concatenate(
        [np.zeros(12, dtype=np.float32), np.array([1.0, -1.0, 0.2, -0.2])]
    )
    deploy = _make_deploy(
        action=action,
        cmd=[0.0, 0.0, 0.0],
        wheel_velocity=[2.0, -2.0, 1.0, -1.0],
    )
    deploy.wheel_stop_pid_enabled = False
    deploy.wheel_stop_pid_integral[:] = 3.0
    deploy.wheel_stop_pid_previous_error[:] = 2.0
    deploy.wheel_stop_pid_active = True

    deploy.update_action()
    deploy.update_tau()

    np.testing.assert_allclose(deploy.targ_dof_vel, [1.0, -1.0, 0.2, -0.2])
    np.testing.assert_allclose(deploy.wheel_stop_pid_integral, np.zeros(4))
    np.testing.assert_allclose(deploy.wheel_stop_pid_previous_error, np.zeros(4))
    assert not deploy.wheel_stop_pid_active


def test_reset_control_clears_wheel_stop_pid_state():
    deploy = _make_deploy(
        action=np.zeros(16, dtype=np.float32),
        cmd=[0.0, 0.0, 0.0],
        wheel_velocity=np.zeros(4, dtype=np.float32),
    )
    deploy.is_rnn = False
    deploy.wheel_stop_pid_integral[:] = 3.0
    deploy.wheel_stop_pid_previous_error[:] = 2.0
    deploy.wheel_stop_pid_active = True

    deploy._reset_control()

    np.testing.assert_allclose(deploy.wheel_stop_pid_integral, np.zeros(4))
    np.testing.assert_allclose(deploy.wheel_stop_pid_previous_error, np.zeros(4))
    assert not deploy.wheel_stop_pid_active


def test_init_control_converts_immutable_config_indices_for_numpy_indexing():
    deploy = object.__new__(MujocoDeployWl)
    deploy.config = XgFlatConfig()
    deploy.ctrl_dt = 0.02
    deploy._make_onnx_session = lambda _: _FakePolicy(np.zeros(16, dtype=np.float32))

    deploy._init_control()

    assert deploy.leg_joint_idx.dtype == np.intp
    assert deploy.wheel_joint_idx.dtype == np.intp
    assert deploy.leg_actions_to_mujoco.dtype == np.intp
    state = np.arange(16)
    np.testing.assert_array_equal(
        state[deploy.leg_joint_idx],
        state[list(deploy.config.leg_joint_idx)],
    )


def test_wheel_stop_pid_config_is_present_in_all_deployments():
    configs = (
        (XgFlatConfig(), True),
        (XgTsGaitConfig(), True),
        (ZgTsGaitConfig(), True),
        (XgFallRecConfig(), False),
        (ZgFallRecConfig(), False),
        (ZgGyrateConfig(), False),
    )

    for config, enabled in configs:
        assert config.wheel_stop_pid_enabled is enabled
        assert isinstance(config.wheel_stop_pid_kp, float)
        assert isinstance(config.wheel_stop_pid_ki, float)
        assert isinstance(config.wheel_stop_pid_kd, float)
        assert isinstance(config.wheel_stop_pid_output_limit, float)
