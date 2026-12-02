import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort
import pytest

from mujoco_sim import run_script
from mujoco_sim.configs import (
    PROJECT_ROOT,
    WheelLeggedConfig,
    XgFlatConfig,
    XgTsConfig,
    XgTsGaitConfig,
)
from mujoco_sim.scripts.xg_flat import XgFlatDeploy
from mujoco_sim.scripts.zb02w_flat import Zb02wFlatDeploy
from mujoco_sim.utils.gait_phase_generator import ZgGaitPhaseGenerator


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


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    def no_hardware_gamepad(self):
        self.gamepad = ScriptedGamepad()
        self.remote_enabled = False

    def build_test_scene(self, robot_xml_path, ball_xml_path, terrain_xml_path=None):
        # Load the real robot and projectile without writing into the asset tree.
        merged = ET.Element("mujoco")
        for path in (robot_xml_path, ball_xml_path):
            path = Path(path).resolve()
            root = ET.parse(path).getroot()
            for asset in root.findall("./asset/*[@file]"):
                asset.set("file", str((path.parent / asset.get("file")).resolve()))
            merged.extend(root)
        merged_path = tmp_path / "scene.xml"
        ET.ElementTree(merged).write(merged_path, encoding="utf-8")
        return str(merged_path)

    monkeypatch.setattr(XgFlatDeploy, "_init_gamepad", no_hardware_gamepad)
    monkeypatch.setattr(XgFlatDeploy, "_build_merged_xml", build_test_scene)
    instance = XgFlatDeploy(XgFlatConfig(plotjuggler_enabled=False))
    instance.reset()
    mujoco.mj_forward(instance.robot, instance.data)
    return instance


def test_xg_flat_config_matches_feed_forward_training_interface():
    config = XgFlatConfig()

    assert isinstance(config, WheelLeggedConfig)
    assert config.policy_path == (
        PROJECT_ROOT / "logs/rsl_rl/xg_flat/1_exported/policy.onnx"
    )
    assert config.xml_path == (
        PROJECT_ROOT / "wl_loco/wl_loco/assets/robots/xg/mjcf/mjcf/xg.xml"
    )
    assert config.terrain_xml_path is None
    assert config.num_obs == 55
    assert config.num_actions == 16
    assert config.num_actions_pos == 12
    assert not config.is_rnn
    assert config.gait_period == 0.32
    assert config.gait_command_threshold == 0.01
    assert config.gait_lateral_velocity_threshold == 0.75
    assert config.gait_turning_speed_threshold == 2.0
    assert config.gait_acceleration_threshold == 5.0
    assert config.gait_angular_velocity_threshold == 2.5


def test_xg_flat_preserves_xg_joint_and_control_configuration():
    flat = XgFlatConfig()
    student = XgTsConfig()

    assert flat.leg_joint_idx == (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14)
    assert flat.wheel_joint_idx == (3, 7, 11, 15)
    assert flat.leg_actions_to_mujoco == flat.leg_joint_idx
    assert flat.wheel_actions_to_mujoco == flat.wheel_joint_idx
    assert flat.default_angles_leg == (
        0.0,
        0.0,
        0.0,
        0.0,
        0.4,
        0.4,
        -0.4,
        -0.4,
        -0.8,
        -0.8,
        0.8,
        0.8,
    )
    assert flat.kpsPos == student.kpsPos
    assert flat.kdsPos == student.kdsPos
    assert flat.kpsVel == student.kpsVel
    assert flat.kdsVel == student.kdsVel
    assert flat.action_scale_pos == student.action_scale_pos
    assert flat.action_scale_vel == student.action_scale_vel
    assert student.num_obs == 53 and student.is_rnn
    assert student.default_angles_leg[:4] == (-0.05, 0.05, -0.05, 0.05)
    assert student.default_angles_leg[4:] == flat.default_angles_leg[4:]
    gait_student = XgTsGaitConfig()
    assert gait_student.num_obs == 55 and gait_student.is_rnn
    assert gait_student.default_angles_leg == student.default_angles_leg
    assert gait_student.gait_angular_velocity_threshold == 0.5


def test_xg_flat_onnx_is_single_input_feed_forward_policy():
    config = XgFlatConfig()
    policy = ort.InferenceSession(
        str(config.policy_path),
        providers=["CPUExecutionProvider"],
    )

    assert [(value.name, value.shape) for value in policy.get_inputs()] == [
        ("obs", [1, 55])
    ]
    assert [(value.name, value.shape) for value in policy.get_outputs()] == [
        ("actions", [1, 16])
    ]

    actions = policy.run(
        ["actions"],
        {"obs": np.zeros((1, 55), dtype=np.float32)},
    )[0]
    assert actions.shape == (1, 16)
    assert actions.dtype == np.float32
    assert np.isfinite(actions).all()


def test_xg_flat_deploy_does_not_create_or_pass_recurrent_state():
    deploy = object.__new__(XgFlatDeploy)
    deploy.config = XgFlatConfig()
    deploy.robot = SimpleNamespace(nv=22)

    deploy._init_control()

    assert not hasattr(deploy, "h_in")
    assert not hasattr(deploy, "c_in")
    inputs = deploy._build_policy_inputs(np.zeros((1, 55), dtype=np.float32))
    assert list(inputs) == ["obs"]


def test_xg_flat_runs_one_control_step(deploy):
    deploy.update_obs()
    deploy.update_model_in()
    deploy.update_action()
    deploy.update_tau()

    assert deploy.model_in.shape == (55,)
    assert deploy.action.shape == (16,)
    assert deploy.tau.shape == (16,)
    assert np.isfinite(deploy.action).all()
    assert np.isfinite(deploy.tau).all()


def test_observation_order_scaling_and_repeated_reads(deploy):
    deploy.data.qpos[3:7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
    relative_angles = np.arange(12) * 0.01
    deploy.data.qpos[7:][deploy.leg_joint_idx] = deploy.default_angles + relative_angles
    deploy.data.qvel[3:6] = [0.4, -0.6, 0.8]
    deploy.data.qvel[6:][deploy.leg_joint_idx] = np.arange(12) * 0.2
    deploy.data.qvel[6:][deploy.wheel_joint_idx] = [10.0, 20.0, -30.0, -40.0]
    deploy.action[:] = np.arange(16) * 0.1
    deploy.cmd[:] = [0.3, -0.2, 0.4]
    deploy.gait.update(deploy.cmd, 0.0, 0.0, np.zeros(3))
    clock = deploy.gait.clock
    expected = np.concatenate((
        np.array([0.4, -0.6, 0.8]) * 0.5,
        [0.0, -1.0, 0.0],
        relative_angles * 0.5,
        np.arange(12) * 0.2 * 0.03,
        np.array([10.0, 20.0, -30.0, -40.0]) * 0.03,
        deploy.action,
        deploy.cmd,
        deploy.gait.observation,
    ))
    for _ in range(3):
        deploy.update_obs()
        deploy.update_model_in()
        np.testing.assert_allclose(deploy.obs, expected, atol=1e-7)
        assert deploy.obs.dtype == np.float32
        assert deploy.model_in is deploy.obs
        assert deploy.gait.clock == clock


def test_gait_updates_once_per_completed_interval_with_previous_command(deploy, monkeypatch):
    deploy._base_gait_state = lambda: (0.0, 0.0, np.zeros(3))
    observed = []
    commands_used = []
    update = deploy.gait.update

    def tracked_update(cmd, *state):
        commands_used.append(cmd.copy())
        return update(cmd, *state)

    def parent_step(self):
        if self.counter % self.control_decimation == 0:
            self.cmd[:] = [0.0, 0.2 if self.counter < 80 else 0.0, 0.0]
            self.update_obs()
            observed.append(self.obs[53:].copy())
        self.counter += 1

    monkeypatch.setattr(deploy.gait, "update", tracked_update)
    monkeypatch.setattr(Zb02wFlatDeploy, "step", parent_step)
    for _ in range(81):
        deploy.step()
    assert len(observed) == 3
    np.testing.assert_array_equal(observed[0], [0.0, 0.0])
    for phase, clock in zip(observed[1:], [0.02, 0.04], strict=True):
        angle = 2 * np.pi * clock / deploy.config.gait_period
        np.testing.assert_allclose(phase, [np.sin(angle), np.cos(angle)], atol=1e-6)
    np.testing.assert_array_equal(commands_used, [[0.0, np.float32(0.2), 0.0]] * 2)
    assert deploy.gait.walk_mode == 1
    for _ in range(40):
        deploy.step()
    assert len(commands_used) == 3
    np.testing.assert_array_equal(commands_used[-1], np.zeros(3))
    assert deploy.gait.walk_mode == 0
    assert deploy.gait.clock == np.float32(0.06)


@pytest.mark.parametrize("yaw", [0.0, 0.7, np.pi / 2])
@pytest.mark.parametrize("omega", [(0.0, 0.0, 0.0), (0.2, -0.3, 0.7)])
def test_com_measurement_includes_rotation_and_com_offset(yaw, omega):
    deploy = object.__new__(XgFlatDeploy)
    deploy.robot = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/>'
        '<inertial pos="0.1 0.2 0.3" mass="1" diaginertia="1 1 1"/>'
        '</body></worldbody></mujoco>'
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
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    offset = np.array([0.1, 0.2, 0.3])
    expected_velocity = rotation.T @ world_velocity + np.cross(omega, offset)
    expected_acceleration = (
        rotation.T @ world_acceleration
        + np.cross(angular_acceleration, offset)
        + np.cross(omega, np.cross(omega, offset))
    )
    vy, ay, measured_omega = deploy._base_gait_state()
    assert vy == pytest.approx(expected_velocity[1], abs=1e-12)
    assert ay == pytest.approx(expected_acceleration[1], abs=1e-12)
    np.testing.assert_array_equal(measured_omega, omega)


def test_real_flat_policy_runs_500_control_intervals_headless(deploy):
    assert isinstance(deploy.gait, ZgGaitPhaseGenerator)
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
            assert not hasattr(deploy, "h_in") and not hasattr(deploy, "c_in")
            for values in (deploy.obs, deploy.action, deploy.tau, deploy.data.qpos, deploy.data.qvel):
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
    deploy.reset()
    assert deploy.counter == 0
    assert deploy.data.qpos[2] == 0.5082
    assert deploy.gait.clock == 0.0 and deploy.gait.walk_mode == 0
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
    deploy.step()
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])


def test_xg_flat_reset_uses_training_base_height(monkeypatch):
    monkeypatch.setattr(Zb02wFlatDeploy, "reset", lambda self: None)
    deploy = object.__new__(XgFlatDeploy)
    deploy.data = type("Data", (), {"qpos": np.zeros(23)})()

    deploy.reset()

    assert deploy.data.qpos[2] == 0.5082


def test_run_script_discovers_xg_flat_entrypoint(monkeypatch):
    executed = []
    monkeypatch.setattr(run_script, "configure_headless_mujoco_gl", lambda: False)
    monkeypatch.setattr(
        run_script.runpy,
        "run_path",
        lambda path, run_name: executed.append((Path(path), run_name)),
    )

    run_script.main(["--filename=xg_flat"])

    assert executed == [
        (Path(run_script.WORK_DIR) / "scripts/xg_flat.py", "__main__"),
    ]
