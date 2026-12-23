"""Stateless ZG gyration keeps the training observation and action conventions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mujoco_sim import run_script
from mujoco_sim.configs import ZgGyrateConfig
from mujoco_sim.scripts.zb02w_gyrate import Zb02wGyrateDeploy
from mujoco_sim.scripts.zg_gyrate import ZgGyrateDeploy
from mujoco_sim.utils.gamepad_pygame import Gamepad


class PendingGamepad(Gamepad):
    def __init__(self):
        super().__init__()
        self.pending = self.get_state()

    def poll(self):
        self.prev_state = self.get_state()
        self.state = dict(self.pending)
        return True


class Policy:
    def __init__(self):
        self.action = np.zeros((1, 16), dtype=np.float32)
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name="obs", shape=[1, 53], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="actions", shape=[1, 16], type="tensor(float)")]

    def run(self, outputs, inputs):
        self.calls.append((outputs, inputs))
        return [self.action.copy()]


@pytest.fixture
def deploy(monkeypatch):
    def init_gamepad(self):
        self.remote_enabled = False
        self.gamepad = PendingGamepad()

    monkeypatch.setattr(ZgGyrateDeploy, "_init_gamepad", init_gamepad)
    monkeypatch.setattr(ZgGyrateDeploy, "_make_onnx_session", lambda self, path: Policy())
    cfg = ZgGyrateConfig(plotjuggler_enabled=False)
    before = cfg.xml_path.read_bytes()
    files_before = set(cfg.xml_path.parent.iterdir())
    instance = ZgGyrateDeploy(cfg)
    assert not Path(instance._scene_directory.name).exists()
    instance.reset()
    yield instance
    assert cfg.xml_path.read_bytes() == before
    assert set(cfg.xml_path.parent.iterdir()) == files_before


def test_config_joint_mapping_and_default_pose(deploy):
    cfg = deploy.config
    assert cfg.num_obs == 50 and cfg.num_actions == 16 and not cfg.is_rnn
    assert cfg.simulation_dt * cfg.control_decimation == 0.02
    assert cfg.wheel_action_vel_deadzone == 0.01 and cfg.terrain_xml_path is None
    names = [
        f"{limb}_{joint}_joint" for joint in ("hip", "thigh", "calf", "wheel") for limb in ("FL", "FR", "RL", "RR")
    ]
    ids = [*cfg.leg_joint_idx, *cfg.wheel_joint_idx]
    assert [deploy.robot.joint(i + 1).name for i in ids] == names
    assert [deploy.robot.actuator(i).name for i in (*cfg.leg_actions_to_mujoco, *cfg.wheel_actions_to_mujoco)] == [
        f"{name}_motor" for name in names
    ]
    np.testing.assert_allclose(deploy.data.qpos[7 + deploy.leg_joint_idx], cfg.default_angles_leg)
    np.testing.assert_allclose(deploy.data.qpos[2], 0.62)
    np.testing.assert_array_equal(deploy.data.qvel, 0)
    assert not hasattr(deploy, "h_in") and not hasattr(deploy, "c_in")
    assert ZgGyrateDeploy.update_tau is Zb02wGyrateDeploy.update_tau
    assert ZgGyrateDeploy.torque_tracking_time == 0.005


def test_observation_order_scaling_and_clipping(deploy):
    deploy.data.qvel[3:6] = [2, -4, 200]
    position_delta = np.arange(12, dtype=np.float32) / 10
    position_delta[-1] = -200
    deploy.data.qpos[7 + deploy.leg_joint_idx] = deploy.default_angles + position_delta
    deploy.data.qvel[6 + deploy.leg_joint_idx] = np.arange(12) * 10
    deploy.data.qvel[6 + deploy.wheel_joint_idx] = [-200, -10, 10, 200]
    deploy.action = np.linspace(-200, 200, 16, dtype=np.float32)
    deploy.update_obs()
    expected = np.concatenate(
        (
            [1, -2, 50],
            [0, 0, -1],
            np.clip(position_delta * 0.5, -50, 50),
            np.clip(np.arange(12) * 0.3, -3, 3),
            [-3, -0.3, 0.3, 3],
            np.clip(deploy.action, -100, 100),
        )
    )
    np.testing.assert_allclose(deploy.obs, expected, atol=1e-6)


def test_stateless_inference_targets_and_previous_action(deploy):
    deploy.policy.action[0, :12] = np.linspace(-200, 200, 12)
    deploy.policy.action[0, 12:] = [-0.00025, 0.00025, -8, 8]
    deploy.update_obs()
    deploy.update_model_in()
    deploy.update_action()
    outputs, inputs = deploy.policy.calls[-1]
    assert outputs == ["actions"] and list(inputs) == ["obs"]
    assert inputs["obs"].shape == (1, 53) and inputs["obs"].dtype == np.float32
    expected_action = np.clip(deploy.policy.action[0], -100, 100)
    np.testing.assert_array_equal(deploy.action, expected_action)
    np.testing.assert_allclose(deploy.targ_dof_pos, expected_action[:12] * 0.5 + deploy.default_angles)
    np.testing.assert_allclose(deploy.targ_dof_vel, [0, 0, -99.99, 99.99], atol=1e-5)
    deploy.update_obs()
    np.testing.assert_array_equal(deploy.obs[34:50], expected_action)


def test_mode_buttons_hold_and_reset_without_hidden_states(deploy):
    for button, mode in (("B", 2), ("Y", 1), ("X", 0)):
        deploy.gamepad.pending = {**deploy.gamepad._make_default_state(), button: True}
        deploy.gamepad.poll()
        deploy.handle_gamepad_events()
        deploy.update_model_in()
        np.testing.assert_array_equal(deploy.model_in[50:], np.eye(3)[mode])
        deploy.gamepad.poll()
        deploy.handle_gamepad_events()
        assert deploy.mode == mode
    deploy.mode = 2
    deploy.action[:] = 3
    deploy.tau[:] = 4
    deploy._target_tau[:] = 5
    deploy._tau_response_delta[:] = 6
    deploy.reset()
    assert deploy.mode == 0
    for buffer in (deploy.action, deploy.tau, deploy._target_tau, deploy._tau_response_delta, deploy.model_in):
        np.testing.assert_array_equal(buffer, 0)


def test_inherited_torque_response_reaches_95_percent_after_five_milliseconds(deploy):
    deploy.targ_dof_pos = deploy.default_angles + 0.01
    deploy.targ_dof_vel[:] = 1.0
    for _ in range(round(deploy.torque_tracking_time / deploy.sim_dt)):
        deploy.update_tau()
    np.testing.assert_allclose(deploy.tau, deploy._target_tau * 0.95, atol=1e-5)


def test_run_script_discovers_zg_gyrate(monkeypatch):
    executed = []
    monkeypatch.setattr(run_script, "configure_headless_mujoco_gl", lambda: False)
    monkeypatch.setattr(run_script.runpy, "run_path", lambda path, run_name: executed.append((Path(path), run_name)))
    run_script.main(["--filename=zg_gyrate"])
    assert executed == [(Path(run_script.WORK_DIR) / "scripts/zg_gyrate.py", "__main__")]


def test_real_mix_onnx_headless_steps(monkeypatch):
    cfg = ZgGyrateConfig(plotjuggler_enabled=False)
    if not cfg.policy_path.exists():
        pytest.skip("real gyrate_mix ONNX export is not present")
    monkeypatch.setattr(
        ZgGyrateDeploy,
        "_init_gamepad",
        lambda self: (setattr(self, "remote_enabled", False), setattr(self, "gamepad", PendingGamepad())),
    )
    before = set(cfg.xml_path.parent.iterdir())
    deploy = ZgGyrateDeploy(cfg)
    deploy.reset()
    for mode in range(3):
        deploy.mode = mode
        deploy.update_obs()
        deploy.update_model_in()
        deploy.update_action()
        assert np.isfinite(deploy.action).all()
    deploy.mode = 0
    for _ in range(100 * cfg.control_decimation):
        deploy.step()
        assert np.isfinite(deploy.data.qpos).all() and np.isfinite(deploy.data.qvel).all()
        assert np.isfinite(deploy.action).all()
    assert deploy.counter == 4000
    deploy.reset()
    assert deploy.mode == 0 and deploy.counter == 0
    assert set(cfg.xml_path.parent.iterdir()) == before
