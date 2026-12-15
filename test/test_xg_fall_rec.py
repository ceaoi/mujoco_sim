import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from mujoco_sim.configs import XgFallRecConfig, ZgFallRecConfig
from mujoco_sim.scripts.base.base import MujocoDeploy
from mujoco_sim.scripts.xg_fall_rec import XgFallRecDeploy
from mujoco_sim.scripts.zg_fall_rec import ZgFallRecDeploy
from mujoco_sim.utils.fall_rec_terrain import FallRecoveryTerrain
from mujoco_sim.utils.gamepad_pygame import Gamepad
from mujoco_sim.utils.remote_gamepad import (
    PROTOCOL_VERSION,
    decode_gamepad_message,
    encode_gamepad_message,
)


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


@pytest.fixture(params=[(XgFallRecConfig, XgFallRecDeploy), (ZgFallRecConfig, ZgFallRecDeploy)], ids=["xg", "zg"])
def deploy(monkeypatch, request):
    config_type, deploy_type = request.param
    config = replace(config_type(), plotjuggler_enabled=False)
    if not config.policy_path.exists():
        pytest.skip("real fall-recovery ONNX export is not present")

    def init_gamepad(self):
        self.remote_enabled = False
        self.gamepad = PendingGamepad()

    monkeypatch.setattr(deploy_type, "_init_gamepad", init_gamepad)
    instance = deploy_type(config)
    instance.rng = np.random.default_rng(19)
    return instance


def test_fixed_terrain_parameters_and_regions():
    terrain = FallRecoveryTerrain()
    assert terrain.names == ("flat", "stairs", "boxes", "slope")
    assert terrain.size == 8.0
    assert terrain.step_height == 0.15
    assert terrain.step_width == 0.24
    assert terrain.grid_width == 0.45
    assert terrain.grid_height == 0.175
    assert terrain.slope == 0.275
    assert terrain.slope_border == 0.25
    assert terrain.horizontal_scale == 0.1
    assert terrain.vertical_scale == 0.005
    for index, center in enumerate(terrain.centers):
        assert terrain.region_index(center) == index
        assert terrain.region_index(center + (3.99, -3.99)) == index
    assert terrain.region_index((5, 5)) == -1
    assert terrain.region_index((100, 100)) == -1
    assert terrain.max_height((0, 0), (0, 0)) == 0
    assert terrain.max_height((10, 0), (10, 0)) == pytest.approx(1.2)
    assert terrain.max_height((12.9, 0), (12.9, 0)) == pytest.approx(0.15)
    assert terrain.max_height((13.5, 0), (13.5, 0)) == 0
    assert terrain.max_height((10, 10), (10, 10)) == 0
    grid = terrain.boxes[(terrain.boxes[:, 0] >= 6) & (terrain.boxes[:, 1] >= 6)]
    assert grid[:, 4].min() < -0.16
    assert grid[:, 4].max() > 0.16
    assert np.max(np.abs(grid[:, 4])) <= 0.175
    np.testing.assert_array_equal(terrain.boxes, FallRecoveryTerrain().boxes)
    np.testing.assert_allclose(terrain.slope_heights / 0.005, np.rint(terrain.slope_heights / 0.005))
    assert terrain.slope_heights[40, 40] == pytest.approx(0.555)
    np.testing.assert_array_equal(terrain.slope_heights[[0, -1]], 0)
    assert terrain.max_height((100, 100), (101, 101)) == -1


def test_deploy_defaults_and_real_onnx_signature(deploy):
    assert deploy.selected_terrain_name == deploy.current_terrain_name == "flat"
    assert not deploy.policy_active
    assert deploy.ctrl_dt == 0.02
    assert not deploy.wheel_stop_pid_enabled
    assert deploy.config.policy_path.as_posix().endswith(
        f"logs/rsl_rl/{deploy.deploy_name}_s/1_exported/policy.onnx"
    )
    assert [(value.name, value.shape) for value in deploy.policy.get_inputs()] == [
        ("policy_obs", [1, 50]),
        ("h_in", [3, 1, 256]),
        ("c_in", [3, 1, 256]),
    ]
    assert [(value.name, value.shape) for value in deploy.policy.get_outputs()] == [
        ("actions", [1, 16]),
        ("h_out", [3, 1, 256]),
        ("c_out", [3, 1, 256]),
    ]


def test_real_scene_has_negative_box_surfaces_and_native_hfield(deploy):
    assert deploy.robot.nu == 16
    assert deploy.robot.nhfield == 1
    assert not hasattr(deploy, "merged_xml_path")
    assert not Path(deploy._scene_directory.name).exists()
    assert mujoco.mj_name2id(deploy.robot, mujoco.mjtObj.mjOBJ_GEOM, "floor") == -1
    box = next(row for row in deploy.terrain.boxes if row[0] >= 6 and row[1] >= 6 and row[4] < -0.1)
    xy = (box[:2] + box[2:4]) / 2
    geom_id = np.zeros(1, dtype=np.int32)
    distance = mujoco.mj_ray(
        deploy.robot,
        deploy.data,
        np.r_[xy, 5.0],
        np.array((0.0, 0.0, -1.0)),
        None,
        True,
        -1,
        geom_id,
    )
    assert 5.0 - distance == pytest.approx(box[4])
    for xy in ((0, 10), (2, 10), (0, 12), (3.8, 10)):
        distance = mujoco.mj_ray(
            deploy.robot,
            deploy.data,
            np.r_[xy, 5.0],
            np.array((0.0, 0.0, -1.0)),
            None,
            True,
            -1,
            geom_id,
        )
        indices = np.rint((np.array(xy) - (0, 10) + 4) / 0.1).astype(int)
        assert 5.0 - distance == pytest.approx(deploy.terrain.slope_heights[tuple(indices)], abs=1e-6)


def test_random_spawns_clear_terrain_obey_limits_and_clear_all_control(deploy):
    orientations = []
    for terrain in range(4):
        deploy.selected_terrain_index = terrain
        for _ in range(24):
            deploy.policy_active = True
            deploy.action[:] = 3
            deploy.h_in[:] = 4
            deploy.c_in[:] = 5
            deploy.data.xfrc_applied[:] = 9
            deploy.data.qfrc_applied[:] = 8
            deploy.reset()
            assert not deploy.policy_active
            assert deploy.selected_terrain_index == deploy.current_terrain_index == terrain
            assert np.all(np.abs(deploy.data.qpos[:2] - deploy.terrain.centers[terrain]) <= 3)
            orientations.append(deploy.data.qpos[3:7].copy())
            assert np.linalg.norm(orientations[-1]) == pytest.approx(1)
            lower, upper = deploy.collision_bounds()
            assert lower[2] - deploy.terrain.max_height(lower[:2], upper[:2]) >= 0.1 - 1e-12
            ids = deploy._joint_ids[deploy.leg_joint_idx]
            angles = deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]]
            assert np.all(angles >= deploy.robot.jnt_range[ids, 0])
            assert np.all(angles <= deploy.robot.jnt_range[ids, 1])
            np.testing.assert_array_equal(deploy.data.qpos[deploy._joint_qpos[deploy.wheel_joint_idx]], 0)
            for value in (
                deploy.obs,
                deploy.obs_hist,
                deploy.model_in,
                deploy.action,
                deploy.tau,
                deploy.h_in,
                deploy.c_in,
                deploy.targ_dof_pos,
                deploy.targ_dof_vel,
                deploy.data.qvel,
                deploy.data.ctrl,
                deploy.data.xfrc_applied,
                deploy.data.qfrc_applied,
            ):
                np.testing.assert_array_equal(value, 0)
            # Self-contacts are allowed; the random pose must not penetrate static terrain.
            for contact in deploy.data.contact:
                bodies = deploy.robot.geom_bodyid[[contact.geom1, contact.geom2]]
                if 0 in bodies:
                    assert contact.dist >= 0
    assert np.std(orientations, axis=0).min() > 0.1


def test_button_edges_cycling_and_reset_priority(deploy):
    gamepad = deploy.gamepad
    gamepad.event(deploy, Y=True)
    assert deploy.policy_active
    gamepad.event(deploy)
    gamepad.event(deploy, Y=True)
    assert deploy.policy_active  # Y does not toggle off.
    for expected in (1, 2, 3, 0):
        gamepad.event(deploy)
        gamepad.event(deploy, DPadRight=True, Y=True)
        assert deploy.selected_terrain_index == expected
        assert not deploy.policy_active
        pose = deploy.data.qpos.copy()
        gamepad.event(deploy, DPadRight=True, Y=True)
        np.testing.assert_array_equal(deploy.data.qpos, pose)
        assert not deploy.policy_active
    gamepad.event(deploy)
    gamepad.event(deploy, DPadLeft=True)
    assert deploy.selected_terrain_index == 3
    gamepad.event(deploy)
    gamepad.event(deploy, L2=1.0, Y=True, DPadRight=True)
    assert deploy.selected_terrain_index == 0
    assert not deploy.policy_active
    gamepad.event(deploy, L2=1.0, Y=True)
    assert not deploy.policy_active
    gamepad.event(deploy)
    gamepad.event(deploy, Y=True)
    assert deploy.policy_active
    gamepad.event(deploy)
    gamepad.event(deploy, L2=1.0, Y=True)
    assert not deploy.policy_active
    deploy.data.qpos[:2] = (5, 5)
    deploy._update_terrain_state()
    assert deploy.current_terrain_index == -1
    assert deploy.current_terrain_name == "outside"


def test_observation_order_scaling_clipping_and_no_commands(deploy):
    deploy.data.qpos[3:7] = (1, 0, 0, 0)
    deploy.data.qvel[3:6] = (2, -4, 300)
    deploy.data.qpos[deploy._joint_qpos[deploy.leg_joint_idx]] = deploy.default_angles + np.arange(12)
    order = np.r_[deploy.leg_joint_idx, deploy.wheel_joint_idx]
    deploy.data.qvel[deploy._joint_dof[order]] = np.arange(16) * 20.0
    deploy.action[:] = np.arange(16) * -20.0
    deploy.gamepad.pending.update(leftJS_x=1.0, leftJS_y=1.0, rightJS_x=1.0)
    deploy.gamepad.poll()
    deploy.update_cmd()
    deploy.update_obs()
    expected = np.r_[
        (1, -2, 50),
        (0, 0, -1),
        np.arange(12) * 0.5,
        np.minimum(np.arange(16) * 20, 100) * 0.03,
        np.maximum(np.arange(16) * -20, -100),
    ]
    np.testing.assert_allclose(deploy.obs, expected)
    np.testing.assert_array_equal(deploy.cmd, 0)
    assert deploy.obs.shape == (50,)
    assert deploy.h_in.shape == deploy.c_in.shape == (3, 1, 256)


def test_passive_freefall_skips_onnx_and_has_zero_actuator_force(deploy, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("passive robot called ONNX")

    monkeypatch.setattr(deploy.policy, "run", forbidden)
    initial_z = deploy.data.qpos[2]
    for _ in range(200):
        deploy.step()
        np.testing.assert_array_equal(deploy.tau, 0)
        np.testing.assert_array_equal(deploy.data.ctrl, 0)
        np.testing.assert_array_equal(deploy.data.actuator_force, 0)
    assert deploy.data.qpos[2] < initial_z - 0.02
    np.testing.assert_array_equal(deploy.h_in, 0)


def test_real_onnx_activation_recurrent_reset_and_four_terrain_steps(deploy):
    for terrain in range(4):
        deploy.selected_terrain_index = terrain
        deploy.reset()
        deploy.update_obs()
        inputs = {"policy_obs": deploy.obs[None].copy(), "h_in": deploy.h_in.copy(), "c_in": deploy.c_in.copy()}
        expected = deploy.policy.run(["actions", "h_out", "c_out"], inputs)
        deploy.gamepad.pending["Y"] = False
        deploy.step()
        deploy.gamepad.pending["Y"] = True
        deploy.counter = 0
        deploy.step()
        assert deploy.policy_active
        # The preceding passive physics step changes observations slightly; use a direct reset comparison below.
        assert np.any(deploy.h_in != 0)
        assert np.any(deploy.data.ctrl != 0)
        for _ in range(1200):
            deploy.step()
        assert np.isfinite(deploy.data.qpos).all()
        assert np.isfinite(deploy.data.qvel).all()
        assert np.isfinite(deploy.action).all()
        assert np.max(np.abs(deploy.tau[deploy.leg_actions_to_mujoco])) <= deploy.leg_effort_limit
        assert np.max(np.abs(deploy.tau[deploy.wheel_actions_to_mujoco])) <= 25
        deploy.h_in[:] = 0
        deploy.c_in[:] = 0
        deploy.model_in = inputs["policy_obs"]
        deploy.update_action()
        np.testing.assert_allclose(deploy.action, expected[0][0])
        np.testing.assert_allclose(deploy.h_in, expected[1])
        np.testing.assert_allclose(deploy.c_in, expected[2])


def test_training_action_targets_soft_threshold_and_torque_limits(deploy, monkeypatch):
    raw_actions = np.r_[np.linspace(-100, 100, 12), (-100, -0.00025, 0.00025, 100)].astype(np.float32)
    monkeypatch.setattr(
        deploy.policy,
        "run",
        lambda *args: (
            raw_actions[None],
            deploy.h_in + 1,
            deploy.c_in + 1,
        ),
    )
    deploy.policy_active = True
    deploy.update_obs()
    deploy.update_model_in()
    deploy.update_action()
    np.testing.assert_array_equal(deploy.action, raw_actions)
    np.testing.assert_allclose(deploy.targ_dof_pos, np.clip(raw_actions[:12] * 0.5 + deploy.default_angles, -10, 10))
    np.testing.assert_allclose(deploy.targ_dof_vel, (-199.99, 0, 0, 199.99), rtol=1e-6)
    deploy.update_tau()
    assert np.max(np.abs(deploy.tau[deploy.leg_actions_to_mujoco])) == deploy.leg_effort_limit
    assert np.max(np.abs(deploy.tau[deploy.wheel_actions_to_mujoco])) == 25


def test_hud_remote_status_telemetry_camera_and_projectile(deploy, monkeypatch):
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
    assert not scene.camera_tracking_enabled
    assert "stairs" in status.content
    deploy.gamepad.event(deploy)
    deploy.gamepad.event(deploy, Y=True, A=True)
    assert "ACTIVE" in status.content
    ball_dof = deploy.projectile_manager.ball_qvel_adr
    assert np.linalg.norm(deploy.data.qvel[ball_dof : ball_dof + 3]) > 0
    messages = []
    monkeypatch.setattr(deploy, "send_plotjuggler_data", lambda name, value: messages.append((name, value)))
    deploy.counter = deploy.control_decimation - 1
    deploy.step()
    snapshot = dict(messages)["fall_rec"]
    assert snapshot == {
        "selected_terrain_index": 1,
        "selected_terrain_name": "stairs",
        "current_terrain_index": 1,
        "current_terrain_name": "stairs",
        "policy_active": True,
    }


def test_pygame_hat_poll_and_no_hat(monkeypatch):
    import pygame

    gamepad = Gamepad()
    gamepad.joystick = SimpleNamespace(
        get_numaxes=lambda: 0,
        get_numbuttons=lambda: 0,
        get_numhats=lambda: 1,
        get_hat=lambda index: (-1, 0),
        quit=lambda: None,
    )
    monkeypatch.setattr(pygame.event, "pump", lambda: None)
    assert gamepad.poll()
    assert gamepad.is_button_rising_edge("DPadLeft")
    assert gamepad.poll()
    assert not gamepad.is_button_rising_edge("DPadLeft")
    gamepad.joystick.get_hat = lambda index: (1, 0)
    assert gamepad.poll()
    assert gamepad.is_button_rising_edge("DPadRight")
    assert not gamepad.is_button_pressed("DPadLeft")
    gamepad.joystick.get_numhats = lambda: 0
    assert gamepad.poll()
    assert not gamepad.is_button_pressed("DPadRight")


def test_no_hat_device_reports_unsupported_dpad(monkeypatch, capsys):
    import pygame

    joystick = SimpleNamespace(init=lambda: None, get_name=lambda: "no-hat", get_numhats=lambda: 0, quit=lambda: None)
    gamepad = Gamepad()
    monkeypatch.setattr(gamepad, "_ensure_pygame", lambda: None)
    monkeypatch.setattr(pygame.joystick, "get_count", lambda: 1)
    monkeypatch.setattr(pygame.joystick, "Joystick", lambda index: joystick)
    assert gamepad.connect()
    assert "DPadLeft/DPadRight are unsupported" in capsys.readouterr().out


def test_remote_protocol_requires_new_complete_dpad_state():
    state = Gamepad._make_default_state()
    state.update(DPadRight=True, DPadLeft=False)
    assert PROTOCOL_VERSION == 2
    sequence, decoded = decode_gamepad_message(encode_gamepad_message(state, 5))
    assert sequence == 5
    assert decoded == state
    for version, modified in ((1, state), (2, {key: value for key, value in state.items() if key != "DPadLeft"})):
        with pytest.raises(ValueError):
            decode_gamepad_message(json.dumps({"version": version, "sequence": 0, "state": modified}).encode())
