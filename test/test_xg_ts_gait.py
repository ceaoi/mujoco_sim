from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from mujoco_sim import run_script
from mujoco_sim.configs import WheelLeggedConfig, XgTsGaitConfig
from mujoco_sim.scripts.xg_ts_gait import XgTsGaitDeploy
from mujoco_sim.scripts.zb02w_flat import Zb02wFlatDeploy
from mujoco_sim.utils.gait_phase_generator import CommandGaitPhaseGenerator

MINIMAL_MJCF = """
<mujoco>
  <worldbody>
    <body name="base_link">
      <freejoint/>
      <inertial pos="0.1 0.2 0.3" mass="1" diaginertia="1 1 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_gait_config_is_the_xg_base():
    assert XgTsGaitConfig.__bases__ == (WheelLeggedConfig,)
    config = XgTsGaitConfig()
    assert config.num_obs == 55 and config.is_rnn
    assert config.gait_freq_range == (3.125, 3.125)
    assert XgTsGaitDeploy.__bases__ == (Zb02wFlatDeploy,)


def test_xg_gait_reset_uses_training_base_height(monkeypatch):
    monkeypatch.setattr(Zb02wFlatDeploy, "reset", lambda self: None)
    deploy = object.__new__(XgTsGaitDeploy)
    deploy.data = SimpleNamespace(qpos=np.zeros(23))
    deploy.reset()
    assert deploy.data.qpos[2] == 0.5082


def test_xg_xml_actuator_order_matches_config_indices():
    config = XgTsGaitConfig()
    model = mujoco.MjModel.from_xml_path(str(config.xml_path))
    assert model.nu == 16
    for indices, joints in [(config.leg_actions_to_mujoco, ("hip", "thigh", "calf")),
                            (config.wheel_actions_to_mujoco, ("wheel",))]:
        assert [model.actuator(i).name for i in indices] == [
            f"{leg}_{joint}_joint_motor"
            for joint in joints for leg in ("FL", "FR", "RL", "RR")
        ]


def test_phase_advances_once_per_completed_interval_using_previous_command(monkeypatch):
    deploy = object.__new__(XgTsGaitDeploy)
    deploy.robot = mujoco.MjModel.from_xml_string(MINIMAL_MJCF)
    deploy.data = mujoco.MjData(deploy.robot)
    deploy.counter = 0
    deploy.control_decimation = 40
    deploy.cmd = np.zeros(3, dtype=np.float32)
    deploy.gait = CommandGaitPhaseGenerator(XgTsGaitConfig())
    policy_phases = []

    def parent_step(self):
        if self.counter % self.control_decimation == 0:
            policy_phases.append(self.gait.observation)
            self.cmd[:] = [0.0, 0.2 if self.counter < 80 else 0.0, 0.0]
        self.counter += 1

    monkeypatch.setattr(Zb02wFlatDeploy, "step", parent_step)
    for _ in range(81):
        deploy.step()
    np.testing.assert_array_equal(policy_phases[0], [0.0, 0.0])
    assert len(policy_phases) == 3
    assert deploy.gait.clock == np.float32(0.125)
    assert deploy.gait.walk_mode
    assert deploy.cmd[1] == 0.0
    for phase, clock in zip(policy_phases[1:], [0.0625, 0.125], strict=True):
        angle = 2 * np.pi * clock
        np.testing.assert_allclose(phase, [np.sin(angle), np.cos(angle)], atol=1.0e-6)
    for _ in range(40):
        deploy.step()
    assert deploy.gait.clock == np.float32(0.1875)
    assert not deploy.gait.walk_mode


def test_observation_appends_phases_and_does_not_advance_generator(monkeypatch):
    deploy = object.__new__(XgTsGaitDeploy)
    deploy.obs = np.zeros(55, dtype=np.float32)
    deploy.gait = CommandGaitPhaseGenerator(XgTsGaitConfig())
    deploy.gait.update(np.array([0.0, 0.2, 0.0]))
    deploy.send_plotjuggler_data = lambda *args: None
    def parent_observations(self):
        self.obs[:53] = np.arange(53)

    monkeypatch.setattr(Zb02wFlatDeploy, "update_obs", parent_observations)
    clock = deploy.gait.clock
    for _ in range(3):
        deploy.update_obs()
    np.testing.assert_array_equal(deploy.obs[:53], np.arange(53))
    np.testing.assert_array_equal(deploy.obs[53:], deploy.gait.observation)
    assert deploy.gait.clock == clock


def _policy_values(shapes):
    return [
        SimpleNamespace(name=name, shape=list(shape), type="tensor(float)")
        for name, shape in shapes.items()
    ]


@pytest.mark.parametrize("fault", ["53_dim", "state", "type", "names", "output", "config"])
def test_signature_rejects_incompatible_models(fault):
    deploy = object.__new__(XgTsGaitDeploy)
    deploy.config = XgTsGaitConfig(num_obs=53 if fault == "config" else 55)
    inputs = _policy_values({
        "policy_obs": (1, 55), "h_in": (3, 1, 256), "c_in": (3, 1, 256),
    })
    outputs = _policy_values({
        "actions": (1, 16), "h_out": (3, 1, 256), "c_out": (3, 1, 256),
    })
    if fault == "53_dim":
        inputs[0].shape = [1, 53]
    elif fault == "state":
        inputs[1].shape = [1, 1, 256]
    elif fault == "type":
        inputs[0].type = "tensor(double)"
    elif fault == "names":
        inputs[0].name = "obs"
    elif fault == "output":
        outputs[0].shape = [1, 12]
    deploy.policy = SimpleNamespace(get_inputs=lambda: inputs, get_outputs=lambda: outputs)
    with pytest.raises(ValueError):
        deploy._validate_student_policy_signature()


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


def test_real_model_runs_500_control_intervals_headless(monkeypatch):
    def no_hardware_gamepad(self):
        self.gamepad = ScriptedGamepad()
        self.remote_enabled = False

    monkeypatch.setattr(XgTsGaitDeploy, "_init_gamepad", no_hardware_gamepad)
    deploy = XgTsGaitDeploy(XgTsGaitConfig(plotjuggler_enabled=False))
    assert isinstance(deploy.gait, CommandGaitPhaseGenerator)
    assert not Path(deploy._scene_directory.name).exists()
    deploy.reset()
    mujoco.mj_forward(deploy.robot, deploy.data)
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
    initial_phases = None
    commands = [
        (0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.2, 0.0),
        (0.0, 0.0, 0.2), (0.0, 0.0, 0.0),
    ]
    for command in commands:
        deploy.gamepad.command = command
        for _ in range(100):
            for _ in range(deploy.control_decimation):
                deploy.step()
            if initial_phases is None:
                initial_phases = deploy.obs[53:].copy()
            assert deploy.model_in.shape == (55,)
            for values in (deploy.obs, deploy.action, deploy.tau, deploy.h_in, deploy.c_in,
                           deploy.data.qpos, deploy.data.qvel):
                assert np.isfinite(values).all()
    np.testing.assert_array_equal(initial_phases, [0.0, 0.0])
    assert deploy.counter == 500 * deploy.control_decimation
    print(f"XG_TS_GAIT_HEADLESS_OK intervals=500 time={deploy.data.time:.2f}s")
    deploy.reset()
    assert deploy.counter == 0
    assert deploy.gait.clock == 0
    np.testing.assert_array_equal(deploy.obs[53:], [0.0, 0.0])
    assert not deploy.h_in.any() and not deploy.c_in.any()


def test_run_script_discovers_xg_ts_gait(monkeypatch):
    executed = []
    monkeypatch.setattr(run_script, "configure_headless_mujoco_gl", lambda: False)
    monkeypatch.setattr(
        run_script.runpy, "run_path",
        lambda path, run_name: executed.append((Path(path), run_name)),
    )
    run_script.main(["--filename=xg_ts_gait"])
    assert executed == [(Path(run_script.WORK_DIR) / "scripts/xg_ts_gait.py", "__main__")]
