from dataclasses import FrozenInstanceError
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_sim import run_script
from mujoco_sim.configs import (
    MUJOCO_SIM_ROOT,
    PROJECT_ROOT,
    WheelLeggedConfig,
    ZgTsGaitConfig,
)
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlGait, MujocoDeployWlVel
from mujoco_sim.scripts.zg_ts_gait import ZgTsGaitDeploy
from mujoco_sim.utils.gait_phase_generator import CommandGaitPhaseGenerator


def test_config_and_real_model_joint_mapping():
    config = ZgTsGaitConfig()
    assert ZgTsGaitDeploy.__bases__ == (MujocoDeployWlGait,)
    assert ZgTsGaitConfig.__bases__ == (WheelLeggedConfig,)
    assert config.policy_path == PROJECT_ROOT / "logs/rsl_rl/zg_student/1_exported/policy.onnx"
    assert config.xml_path == PROJECT_ROOT / "wl_locox/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml"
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
    assert config.cmd_range == (7.5, 1.0, 1.5)
    assert config.cmd_deadzone == (0.0001, 0.01, 0.01)
    assert config.max_command_rate == (10.0, 4.0, 4.0)
    assert config.wheel_action_vel_deadzone == 0.0
    assert config.wheel_stop_pid_enabled
    assert (config.wheel_stop_pid_kp, config.wheel_stop_pid_ki, config.wheel_stop_pid_kd) == (0.05, 0.1, 0.00005)
    assert config.wheel_stop_pid_output_limit == 1.0
    assert config.gait_freq_range == (1.2, 2.0)
    assert config.gait_command_threshold == 0.01
    assert config.gait_turning_speed_threshold == 2.0
    with pytest.raises(FrozenInstanceError):
        config.gait_freq_range = (2.0, 2.0)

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
    deploy.gait = CommandGaitPhaseGenerator(ZgTsGaitConfig(gait_freq_range=(1.5, 2.5)))
    deploy.send_plotjuggler_data = lambda *args: None
    observed = []
    updates = []
    update = deploy.gait.update

    def tracked_update(cmd):
        updates.append(cmd.copy())
        return update(cmd)

    deploy.gait.update = tracked_update

    def parent_observations(self):
        self.obs[:53] = np.arange(53)

    def parent_step(self):
        if self.counter % self.control_decimation == 0:
            self.cmd[:] = [0.0, 0.2 if self.counter < 80 else 0.0, 0.0]
            self.update_obs()
            observed.append(self.obs.copy())
        self.counter += 1

    monkeypatch.setattr(MujocoDeployWlVel, "update_obs", parent_observations)
    monkeypatch.setattr(MujocoDeployWlVel, "step", parent_step)
    for _ in range(81):
        deploy.step()
    assert len(observed) == 3
    np.testing.assert_array_equal(observed[0][53:], [0.0, 0.0])
    for obs, clock in zip(observed[1:], [0.03, 0.06], strict=True):
        angle = 2 * np.pi * clock
        np.testing.assert_allclose(obs[53:], [np.sin(angle), np.cos(angle)], atol=1.0e-6)
    for obs in observed:
        np.testing.assert_array_equal(obs[:53], np.arange(53))
    assert deploy.gait.walk_mode == 1  # The newest zero command has not completed an interval yet.
    assert deploy.gait.freq == pytest.approx(1.5)
    assert len(updates) == 2
    for cmd in updates:
        np.testing.assert_array_equal(cmd, np.array([0.0, 0.2, 0.0], dtype=np.float32))
    clock = deploy.gait.clock
    for _ in range(3):
        deploy.update_obs()
    assert deploy.gait.clock == clock
    for _ in range(40):
        deploy.step()
    assert deploy.gait.clock == pytest.approx(0.09)
    assert deploy.gait.walk_mode == 0
    assert deploy.gait.freq == pytest.approx(1.5)
    assert len(updates) == 3
    np.testing.assert_array_equal(updates[-1], [0.0, 0.0, 0.0])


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
    assert isinstance(deploy.gait, CommandGaitPhaseGenerator)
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
