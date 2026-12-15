from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from mujoco_sim import run_script
from mujoco_sim.configs import PROJECT_ROOT, XgFallRecConfig, ZgFallRecConfig, ZgTsGaitConfig
from mujoco_sim.scripts.base.base import MujocoDeploy
from mujoco_sim.scripts.xg_fall_rec import XgFallRecDeploy
from mujoco_sim.scripts.zg_fall_rec import ZgFallRecDeploy
from mujoco_sim.utils.gamepad_pygame import Gamepad


class PendingGamepad(Gamepad):
    def __init__(self):
        super().__init__()
        self.pending = self.get_state()

    def poll(self):
        self.prev_state = self.get_state()
        self.state = dict(self.pending)
        return True

    def event(self, deploy, **buttons):
        self.pending = {**self._make_default_state(), **buttons}
        self.poll()
        deploy.handle_gamepad_events()


@pytest.fixture
def deploy(monkeypatch):
    config = replace(ZgFallRecConfig(), plotjuggler_enabled=False)
    if not config.policy_path.exists():
        pytest.skip("real ZG fall-recovery ONNX export is not present")
    original_xml = config.xml_path.read_bytes()

    def init_gamepad(self):
        self.remote_enabled = False
        self.gamepad = PendingGamepad()

    monkeypatch.setattr(ZgFallRecDeploy, "_init_gamepad", init_gamepad)
    instance = ZgFallRecDeploy(config)
    instance.rng = np.random.default_rng(19)
    instance.reset()
    yield instance
    assert config.xml_path.read_bytes() == original_xml


def test_zg_fall_recovery_config_and_real_joint_mapping():
    cfg = ZgFallRecConfig()
    assert ZgFallRecConfig.__bases__ == (ZgTsGaitConfig,)
    assert cfg.policy_path == PROJECT_ROOT / "logs/rsl_rl/zg_fall_rec_s/1_exported/policy.onnx"
    assert cfg.xml_path == PROJECT_ROOT / "wl_locox/wl_loco/assets/robots/zg/mjcf/mjcf/zb02w.xml"
    assert cfg.terrain_xml_path is None
    assert (cfg.num_obs, cfg.num_obs_hist, cfg.num_actions, cfg.num_actions_pos) == (50, 1, 16, 12)
    assert cfg.simulation_dt * cfg.control_decimation == 0.02
    assert (cfg.simulation_dt, cfg.control_decimation) == (0.0005, 40)
    assert cfg.is_rnn and not cfg.wheel_stop_pid_enabled
    assert cfg.wheel_action_vel_deadzone == 0.01
    assert cfg.kpsPos == (160.0,) * 12 and cfg.kdsPos == (3.0,) * 12
    assert cfg.kpsVel == (0.0,) * 4 and cfg.kdsVel == (0.5,) * 4
    assert cfg.default_angles_leg == (
        -0.05, 0.05, -0.05, 0.05, 0.4, 0.4, -0.4, -0.4, -0.8, -0.8, 0.8, 0.8
    )
    assert (cfg.action_scale_pos, cfg.action_scale_vel) == (0.5, 20.0)
    assert (ZgFallRecDeploy.leg_effort_limit, ZgFallRecDeploy.wheel_effort_limit) == (185.0, 25.0)
    assert (XgFallRecDeploy.leg_effort_limit, XgFallRecDeploy.wheel_effort_limit) == (65.0, 25.0)
    assert XgFallRecConfig().kpsPos == (40.0,) * 12
    with pytest.raises(FrozenInstanceError):
        cfg.num_obs = 55

    robot = mujoco.MjModel.from_xml_path(str(cfg.xml_path))
    names = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf", "wheel") for leg in ("FL", "FR", "RL", "RR")]
    states = (*cfg.leg_joint_idx, *cfg.wheel_joint_idx)
    actions = (*cfg.leg_actions_to_mujoco, *cfg.wheel_actions_to_mujoco)
    assert robot.nu == 16
    assert [robot.joint(i + 1).name for i in states] == names
    assert [robot.actuator(i).name for i in actions] == [f"{name}_motor" for name in names]
    assert [int(robot.actuator_trnid[i, 0]) for i in actions] == [i + 1 for i in states]


def test_real_onnx_signature_and_temporary_scene(deploy, capsys):
    assert deploy.selected_terrain_name == deploy.current_terrain_name == "flat"
    assert deploy.deploy_name == "zg_fall_rec"
    assert not deploy.policy_active
    assert not hasattr(deploy, "gait")
    assert deploy.ctrl_dt == 0.02
    assert not deploy.wheel_stop_pid_enabled
    assert [(item.name, item.shape) for item in deploy.policy.get_inputs()] == [
        ("policy_obs", [1, 50]), ("h_in", [3, 1, 256]), ("c_in", [3, 1, 256]),
    ]
    assert [(item.name, item.shape) for item in deploy.policy.get_outputs()] == [
        ("actions", [1, 16]), ("h_out", [3, 1, 256]), ("c_out", [3, 1, 256]),
    ]
    assert deploy.robot.nu == 16 and deploy.robot.nhfield == 1
    assert deploy.robot.names.split(b"\0")[0] == b"zg_fall_rec"
    assert Path(deploy._scene_directory.name).name.startswith("zg_fall_rec_")
    assert not Path(deploy._scene_directory.name).exists()
    assert mujoco.mj_name2id(deploy.robot, mujoco.mjtObj.mjOBJ_GEOM, "floor") == -1
    np.testing.assert_array_equal(deploy.robot.actuator_gear[:, 0], 1)
    deploy._print_status("test")
    assert "[zg_fall_rec] test:" in capsys.readouterr().out


def test_random_spawns_clear_terrain_limits_and_all_control(deploy):
    orientations = []
    for terrain in range(4):
        deploy.selected_terrain_index = terrain
        for _ in range(24):
            deploy.policy_active = True
            cleared = (
                deploy.obs, deploy.obs_hist, deploy.model_in, deploy.action, deploy.tau,
                deploy.h_in, deploy.c_in, deploy.targ_dof_pos, deploy.targ_dof_vel,
                deploy.data.qvel, deploy.data.ctrl, deploy.data.xfrc_applied, deploy.data.qfrc_applied,
            )
            for value in cleared:
                value[:] = 3
            deploy.reset()
            assert not deploy.policy_active
            assert deploy.counter == 0
            assert deploy.selected_terrain_index == deploy.current_terrain_index == terrain
            q = deploy._base_qpos_adr
            assert np.all(np.abs(deploy.data.qpos[q:q + 2] - deploy.terrain.centers[terrain]) <= 3)
            orientations.append(deploy.data.qpos[q + 3:q + 7].copy())
            assert np.linalg.norm(orientations[-1]) == pytest.approx(1)
            lower, upper = deploy.collision_bounds()
            assert lower[2] - deploy.terrain.max_height(lower[:2], upper[:2]) >= 0.1 - 1e-12
            ids = deploy._joint_ids[deploy.leg_joint_idx]
            angles = deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]]
            assert np.all(angles >= deploy.robot.jnt_range[ids, 0])
            assert np.all(angles <= deploy.robot.jnt_range[ids, 1])
            np.testing.assert_array_equal(deploy.data.qpos[deploy._joint_qpos[deploy.wheel_joint_idx]], 0)
            for value in (
                deploy.obs, deploy.obs_hist, deploy.model_in, deploy.action, deploy.tau,
                deploy.h_in, deploy.c_in, deploy.targ_dof_pos, deploy.targ_dof_vel,
                deploy.data.qvel, deploy.data.ctrl, deploy.data.xfrc_applied, deploy.data.qfrc_applied,
            ):
                np.testing.assert_array_equal(value, 0)
            for contact in deploy.data.contact:
                if 0 in deploy.robot.geom_bodyid[[contact.geom1, contact.geom2]]:
                    assert contact.dist >= 0
    assert np.std(orientations, axis=0).min() > 0.1


def test_observation_order_scaling_clipping_and_no_command_or_gait(deploy):
    q, v = deploy._base_qpos_adr, deploy._base_dof_adr
    # A 90 degree rotation about x makes the projected gravity nontrivial.
    deploy.data.qpos[q + 3:q + 7] = (np.sqrt(0.5), np.sqrt(0.5), 0, 0)
    deploy.data.qvel[v + 3:v + 6] = (2, -4, 300)
    positions = np.linspace(-150, 150, 12)
    deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]] = deploy.default_angles + positions
    velocities = np.linspace(-150, 150, 16)
    order = np.r_[deploy.leg_joint_idx, deploy.wheel_joint_idx]
    deploy.data.qvel[deploy._joint_dof[order]] = velocities
    deploy.action[:] = np.linspace(-150, 150, 16)
    deploy.gamepad.pending.update(leftJS_x=1.0, leftJS_y=1.0, rightJS_x=1.0)
    deploy.gamepad.poll()
    deploy.update_cmd()
    deploy.update_obs()
    deploy.update_model_in()
    expected = np.r_[
        (1, -2, 50), (0, -1, 0), np.clip(positions, -100, 100) * 0.5,
        np.clip(velocities, -100, 100) * 0.03, np.clip(deploy.action, -100, 100),
    ]
    np.testing.assert_allclose(deploy.obs, expected, atol=1e-6)
    np.testing.assert_array_equal(deploy.cmd, 0)
    assert deploy.obs.shape == (50,)
    assert deploy.model_in.shape == (1, 50)
    np.testing.assert_array_equal(deploy.model_in[0], deploy.obs)


def test_action_targets_continuous_deadzone_and_torque_saturation(deploy, monkeypatch):
    raw = np.r_[np.linspace(-100, 100, 12), (-100, -0.00025, 0.00025, 100)].astype(np.float32)
    monkeypatch.setattr(deploy.policy, "run", lambda *args: (raw[None], deploy.h_in + 1, deploy.c_in + 1))
    deploy.policy_active = True
    deploy.update_action()
    np.testing.assert_array_equal(deploy.action, raw)
    np.testing.assert_allclose(deploy.targ_dof_pos, np.clip(raw[:12] * 0.5 + deploy.default_angles, -10, 10))
    np.testing.assert_allclose(deploy.targ_dof_vel, (-199.99, 0, 0, 199.99), rtol=1e-6)
    deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]] = deploy.default_angles
    deploy.data.qvel[:] = 0
    deploy.update_tau()
    legs, wheels = deploy.leg_actions_to_mujoco, deploy.wheel_actions_to_mujoco
    assert np.min(deploy.tau[legs]) == -185 and np.max(deploy.tau[legs]) == 185
    np.testing.assert_allclose(deploy.tau[wheels], (-25, 0, 0, 25))
    raw[-4:] = (-0.00075, -0.0005, 0.0005, 0.00075)
    deploy.update_action()
    np.testing.assert_allclose(deploy.targ_dof_vel, (-0.005, 0, 0, 0.005), atol=1e-8)


def test_pd_values_and_actuator_mapping(deploy):
    deploy.policy_active = True
    position_error = np.linspace(-0.2, 0.2, 12)
    leg_velocity = np.linspace(-2, 2, 12)
    wheel_velocity = np.array((-4, -2, 2, 4))
    deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]] = deploy.default_angles
    deploy.data.qvel[deploy._joint_dof[deploy.leg_joint_idx]] = leg_velocity
    deploy.data.qvel[deploy._joint_dof[deploy.wheel_joint_idx]] = wheel_velocity
    deploy.targ_dof_pos = deploy.default_angles + position_error
    deploy.targ_dof_vel[:] = (2, 4, -4, -2)
    deploy.update_tau()
    np.testing.assert_allclose(deploy.tau[deploy.leg_actions_to_mujoco], 160 * position_error - 3 * leg_velocity)
    np.testing.assert_allclose(deploy.tau[deploy.wheel_actions_to_mujoco], 0.5 * (deploy.targ_dof_vel - wheel_velocity))


def test_passive_freefall_skips_onnx_and_has_zero_torque(deploy, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("passive robot called ONNX")

    monkeypatch.setattr(deploy.policy, "run", forbidden)
    initial_z = deploy.data.qpos[deploy._base_qpos_adr + 2]
    for _ in range(200):
        deploy.step()
        for value in (deploy.tau, deploy.data.ctrl, deploy.data.actuator_force, deploy.h_in, deploy.c_in):
            np.testing.assert_array_equal(value, 0)
    assert deploy.data.qpos[deploy._base_qpos_adr + 2] < initial_z - 0.02


def test_button_edges_terrain_cycle_and_single_reset_priority(deploy, monkeypatch):
    resets = []
    reset = deploy.reset

    def tracked_reset():
        resets.append(deploy.selected_terrain_index)
        reset()

    monkeypatch.setattr(deploy, "reset", tracked_reset)
    pad = deploy.gamepad
    pad.event(deploy, Y=True)
    assert deploy.policy_active
    pad.event(deploy)
    pad.event(deploy, Y=True)
    assert deploy.policy_active
    for expected in (1, 2, 3, 0):
        pad.event(deploy)
        pad.event(deploy, DPadRight=True, Y=True)
        assert deploy.selected_terrain_index == expected and not deploy.policy_active
        pose = deploy.data.qpos.copy()
        count = len(resets)
        pad.event(deploy, DPadRight=True, Y=True)
        np.testing.assert_array_equal(deploy.data.qpos, pose)
        assert len(resets) == count and not deploy.policy_active
    pad.event(deploy)
    pad.event(deploy, DPadLeft=True)
    assert deploy.selected_terrain_index == 3
    pad.event(deploy)
    count = len(resets)
    pad.event(deploy, L2=1.0, DPadRight=True, Y=True)
    assert resets[count:] == [0]
    assert deploy.selected_terrain_index == deploy.current_terrain_index == 0
    assert not deploy.policy_active
    pad.event(deploy, L2=1.0, Y=True)
    assert len(resets) == count + 1 and not deploy.policy_active
    pad.event(deploy)
    pad.event(deploy, Y=True)
    assert deploy.policy_active
    pad.event(deploy)
    pad.event(deploy, L2=1.0, Y=True)
    assert not deploy.policy_active
    pad.event(deploy)
    pad.event(deploy, DPadLeft=True, DPadRight=True)
    assert deploy.selected_terrain_index == 0


def test_real_recurrent_inference_and_four_terrain_headless_steps(deploy):
    for terrain in range(4):
        deploy.selected_terrain_index = terrain
        deploy.reset()
        deploy.gamepad.event(deploy)
        deploy.gamepad.event(deploy, Y=True)
        assert deploy.policy_active
        for _ in range(2):
            deploy.update_obs()
            deploy.update_model_in()
            inputs = {"policy_obs": deploy.model_in.copy(), "h_in": deploy.h_in.copy(), "c_in": deploy.c_in.copy()}
            expected = deploy.policy.run(["actions", "h_out", "c_out"], inputs)
            deploy.update_action()
            np.testing.assert_allclose(deploy.action, expected[0][0])
            np.testing.assert_allclose(deploy.h_in, expected[1])
            np.testing.assert_allclose(deploy.c_in, expected[2])
            assert np.any(deploy.h_in != 0) and np.any(deploy.c_in != 0)
        for _ in range(1200):
            deploy.step()
            for value in (
                deploy.obs, deploy.action, deploy.h_in, deploy.c_in,
                deploy.data.qpos, deploy.data.qvel, deploy.tau, deploy.data.ctrl, deploy.data.actuator_force,
            ):
                assert np.isfinite(value).all()
            for value in (deploy.tau, deploy.data.ctrl, deploy.data.actuator_force):
                assert np.max(np.abs(value[deploy.leg_actions_to_mujoco])) <= 185
                assert np.max(np.abs(value[deploy.wheel_actions_to_mujoco])) <= 25
        for warning in (
            mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
        ):
            assert deploy.data.warning[warning].number == 0
        deploy.reset()
        assert not deploy.policy_active
        for value in (deploy.h_in, deploy.c_in, deploy.action, deploy.tau, deploy.data.ctrl):
            np.testing.assert_array_equal(value, 0)


def test_hud_remote_status_and_shared_controls(deploy, monkeypatch):
    hud = []
    deploy.viewer = SimpleNamespace(set_texts=lambda texts: hud.append(texts))
    deploy._update_base_state_hud()
    assert "Selected terrain\nCurrent terrain\nPolicy" in hud[-1][2]
    assert "flat\nflat\nOFF" in hud[-1][3]
    status = SimpleNamespace(content="")
    server = SimpleNamespace(gui=SimpleNamespace(add_markdown=lambda content: status))
    scene = SimpleNamespace(camera_tracking_enabled=True)
    monkeypatch.setattr(MujocoDeploy, "_create_remote_viewer", lambda self: (server, scene))
    assert deploy._create_remote_viewer() == (server, scene)
    deploy.mjviser_scene = scene
    deploy.gamepad.event(deploy, DPadRight=True, R2=1.0)
    assert not scene.camera_tracking_enabled and "stairs" in status.content
    deploy.gamepad.event(deploy)
    deploy.gamepad.event(deploy, Y=True, A=True)
    assert "ACTIVE" in status.content
    ball_dof = deploy.projectile_manager.ball_qvel_adr
    assert np.linalg.norm(deploy.data.qvel[ball_dof:ball_dof + 3]) > 0
    messages = []
    monkeypatch.setattr(deploy, "send_plotjuggler_data", lambda name, value: messages.append((name, value)))
    deploy.counter = deploy.control_decimation - 1
    deploy.step()
    assert dict(messages)["fall_rec"] == {
        "selected_terrain_index": 1, "selected_terrain_name": "stairs",
        "current_terrain_index": 1, "current_terrain_name": "stairs", "policy_active": True,
    }


def test_run_script_discovers_zg_fall_rec(monkeypatch):
    executed = []
    monkeypatch.setattr(run_script, "configure_headless_mujoco_gl", lambda: False)
    monkeypatch.setattr(run_script.runpy, "run_path", lambda path, run_name: executed.append((Path(path), run_name)))
    run_script.main(["--filename=zg_fall_rec"])
    assert executed == [(Path(run_script.WORK_DIR) / "scripts/zg_fall_rec.py", "__main__")]
