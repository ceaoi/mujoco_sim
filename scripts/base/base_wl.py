import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import onnxruntime as ort

from mujoco_sim.configs import WheelLeggedConfig
from mujoco_sim.utils.deploy_func import pd_ctrl, quat_rotate_inverse
from mujoco_sim.utils.fall_rec_terrain import FallRecoveryTerrain
from mujoco_sim.utils.gait_phase_generator import CommandGaitPhaseGenerator

from .base import MujocoDeploy, _base_state_from_free_joint


def wheel_stop_pid(error, integral, previous_error, kp, ki, kd, dt, output_limit):
    """Compute a vectorized wheel-speed PID correction with anti-windup."""
    error = np.asarray(error, dtype=np.float32)
    integral = np.asarray(integral, dtype=np.float32)
    previous_error = np.asarray(previous_error, dtype=np.float32)

    derivative = (error - previous_error) / np.float32(dt)
    candidate_integral = integral + error * np.float32(dt)
    unsaturated_output = kp * error + ki * candidate_integral + kd * derivative

    drives_further_into_saturation = np.logical_or(
        np.logical_and(unsaturated_output > output_limit, error > 0.0),
        np.logical_and(unsaturated_output < -output_limit, error < 0.0),
    )
    new_integral = np.where(
        drives_further_into_saturation,
        integral,
        candidate_integral,
    )

    output = kp * error + ki * new_integral + kd * derivative
    output = np.clip(output, -output_limit, output_limit).astype(np.float32, copy=False)
    return output, new_integral.astype(np.float32, copy=False), error.copy()


class MujocoDeployWl(MujocoDeploy):

    deploy_name = "wheel_legged"

    def _prepare_scene(self, merged):
        """Customize the combined MJCF before compiling it."""

    def _build_merged_xml(self, robot_xml_path, ball_xml_path, terrain_xml_path=None):
        self._scene_directory = TemporaryDirectory(prefix=f"{self.deploy_name}_")
        merged = ET.Element("mujoco", model=self.deploy_name)
        try:
            for path in (robot_xml_path, ball_xml_path, terrain_xml_path):
                if path is None:
                    continue
                path = Path(path).resolve()
                root = ET.parse(path).getroot()
                for asset in root.findall("./asset/*[@file]"):
                    asset.set("file", str((path.parent / asset.get("file")).resolve()))
                merged.extend(root)
            self._prepare_scene(merged)
            merged_path = Path(self._scene_directory.name) / "scene.xml"
            ET.ElementTree(merged).write(merged_path, encoding="utf-8")
            return str(merged_path)
        except BaseException:
            self._scene_directory.cleanup()
            raise

    def _load_model(self, merged_xml_path):
        try:
            return super()._load_model(merged_xml_path)
        finally:
            self._scene_directory.cleanup()

    def _init_control(self):
        config = self.config

        self.leg_joint_idx = np.asarray(config.leg_joint_idx, dtype=np.intp)
        self.leg_joint_idxx = np.asarray(config.leg_joint_idxx, dtype=np.intp)
        self.wheel_joint_idx = np.asarray(config.wheel_joint_idx, dtype=np.intp)
        self.leg_actions_to_mujoco = np.asarray(
            config.leg_actions_to_mujoco,
            dtype=np.intp,
        )
        self.wheel_actions_to_mujoco = np.asarray(
            config.wheel_actions_to_mujoco,
            dtype=np.intp,
        )

        self.kpsPos = np.array(config.kpsPos, dtype=np.float32)
        self.kdsPos = np.array(config.kdsPos, dtype=np.float32)
        self.kpsVel = np.array(config.kpsVel, dtype=np.float32)
        self.kdsVel = np.array(config.kdsVel, dtype=np.float32)

        self.default_angles = np.array(config.default_angles_leg, dtype=np.float32)
        self.action_scale_pos = np.float32(config.action_scale_pos)
        self.action_scale_vel = np.float32(config.action_scale_vel)
        self.wheel_action_vel_deadzone = np.float32(config.wheel_action_vel_deadzone)
        self.wheel_stop_pid_enabled = bool(config.wheel_stop_pid_enabled)
        self.wheel_stop_pid_kp = np.float32(config.wheel_stop_pid_kp)
        self.wheel_stop_pid_ki = np.float32(config.wheel_stop_pid_ki)
        self.wheel_stop_pid_kd = np.float32(config.wheel_stop_pid_kd)
        self.wheel_stop_pid_output_limit = np.float32(config.wheel_stop_pid_output_limit)

        if self.wheel_stop_pid_output_limit <= 0.0:
            raise ValueError("wheel_stop_pid_output_limit must be greater than zero")

        self.num_actions_pos = int(config.num_actions_pos)
        self.num_wheels = len(self.wheel_joint_idx)

        self.targ_dof_pos = self.default_angles.copy()
        self._zero_wheel_tau_error = np.zeros(self.num_wheels, dtype=np.float32)
        self.targ_dof_vel = np.zeros(self.num_wheels, dtype=np.float32)
        self.wheel_stop_pid_integral = np.zeros(self.num_wheels, dtype=np.float32)
        self.wheel_stop_pid_previous_error = np.zeros(self.num_wheels, dtype=np.float32)
        self.wheel_stop_pid_active = False

        policy_path = config.policy_path
        self.is_rnn = bool(config.is_rnn)
        self.policy = self._make_onnx_session(str(policy_path))
        print(f"[deploy_mujoco] Loaded ONNX policy: {policy_path}")

        self.policy_input_names = [x.name for x in self.policy.get_inputs()]
        self.policy_output_names = [x.name for x in self.policy.get_outputs()]
        print(f"[deploy_mujoco] policy inputs: {self.policy_input_names}")
        print(f"[deploy_mujoco] policy outputs: {self.policy_output_names}")
        self.policy_input_name = self.policy.get_inputs()[0].name
        self.policy_output_name = self.policy.get_outputs()[0].name

        if self.is_rnn:
            policy_inputs = {item.name: item for item in self.policy.get_inputs()}
            missing_state_inputs = [
                name for name in ("h_in", "c_in") if name not in policy_inputs
            ]
            if missing_state_inputs:
                raise ValueError(
                    "RNN policy is missing required recurrent inputs: "
                    f"{missing_state_inputs}; available inputs: {self.policy_input_names}"
                )

            h_shape = self._concrete_recurrent_state_shape(
                policy_inputs["h_in"].shape,
                "h_in",
            )
            c_shape = self._concrete_recurrent_state_shape(
                policy_inputs["c_in"].shape,
                "c_in",
            )
            if c_shape != h_shape:
                raise ValueError(
                    "RNN policy h_in and c_in shapes must match, got "
                    f"{h_shape} and {c_shape}"
                )

            self.rnn_num_layers = h_shape[0]
            self.rnn_hidden_size = h_shape[2]
            self.h_in = np.zeros(h_shape, dtype=np.float32)
            self.c_in = np.zeros(c_shape, dtype=np.float32)

    @staticmethod
    def _concrete_recurrent_state_shape(shape, input_name):
        if len(shape) != 3 or any(
            isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim <= 0
            for dim in shape
        ):
            raise ValueError(
                f"RNN policy input {input_name!r} must have a fixed, positive 3D "
                f"shape, got {shape}"
            )
        return tuple(int(dim) for dim in shape)

    def _reset_control(self):
        self.targ_dof_pos = self.default_angles.copy()
        self.targ_dof_vel[:] = 0.0
        self.wheel_stop_pid_integral[:] = 0.0
        self.wheel_stop_pid_previous_error[:] = 0.0
        self.wheel_stop_pid_active = False

        if self.is_rnn:
            self.h_in[:] = 0.0
            self.c_in[:] = 0.0

    def update_action(self):
        model_in = self.model_in
        inp = np.ascontiguousarray(model_in, dtype=np.float32)
        if inp.ndim == 1:
            inp = inp[None, :]
        if self.is_rnn:
            action, h_out, c_out = self.policy.run(
                [self.policy_output_name, "h_out", "c_out"],
                self._build_policy_inputs(inp),
            )
            self.action = np.asarray(action, dtype=np.float32).squeeze()
            self.h_in = np.asarray(h_out, dtype=np.float32)
            self.c_in = np.asarray(c_out, dtype=np.float32)
        else:
            action = self.policy.run(
                [self.policy_output_name],
                self._build_policy_inputs(inp),
            )[0]
            self.action = np.asarray(action, dtype=np.float32).squeeze()

        self.send_plotjuggler_data("actions", self.action)
        self.targ_dof_pos = (
            self.action[:self.num_actions_pos] * self.action_scale_pos + self.default_angles
        )
        # self.targ_dof_vel = self.action[self.num_actions_pos:] * self.action_scale_vel
        # self.targ_dof_vel = np.sign(self.targ_dof_vel) * np.maximum(
        #     np.abs(self.targ_dof_vel) - self.wheel_action_vel_deadzone,
        #     0.0,
        # )

        dqj_wheel = self.data.qvel[6:][self.wheel_joint_idx]
        self.send_plotjuggler_data("wheel_vel", dqj_wheel)
        if self.wheel_stop_pid_enabled and np.linalg.norm(self.cmd) < 1e-3 and np.abs(np.mean(dqj_wheel)) < 2.0:
            wheel_velocity = self.data.qvel[6:][self.wheel_joint_idx]
            wheel_velocity_error = -np.asarray(wheel_velocity, dtype=np.float32)
            if not self.wheel_stop_pid_active:
                self.wheel_stop_pid_previous_error[:] = wheel_velocity_error

            pid_output, self.wheel_stop_pid_integral, self.wheel_stop_pid_previous_error = (
                wheel_stop_pid(
                    wheel_velocity_error,
                    self.wheel_stop_pid_integral,
                    self.wheel_stop_pid_previous_error,
                    self.wheel_stop_pid_kp,
                    self.wheel_stop_pid_ki,
                    self.wheel_stop_pid_kd,
                    self.ctrl_dt,
                    self.wheel_stop_pid_output_limit,
                )
            )
            # self.targ_dof_vel += pid_output
            self.action[self.num_actions_pos:] += pid_output # 修正后的 action 会回传到 policy
            self.wheel_stop_pid_active = True
            # print(f"pid_output: {pid_output}")
        else:
            self.wheel_stop_pid_integral[:] = 0.0
            self.wheel_stop_pid_previous_error[:] = 0.0
            self.wheel_stop_pid_active = False
        self.targ_dof_vel = self.action[self.num_actions_pos:] * self.action_scale_vel
        self.send_plotjuggler_data("actions_repaired", self.action)

    def _build_policy_inputs(self, policy_obs):
        inputs = {
            self.policy_input_name: np.ascontiguousarray(
                policy_obs,
                dtype=np.float32,
            )
        }
        if self.is_rnn:
            inputs["h_in"] = np.ascontiguousarray(self.h_in, dtype=np.float32)
            inputs["c_in"] = np.ascontiguousarray(self.c_in, dtype=np.float32)
        return inputs

    def update_tau(self):
        self._compute_pd_tau(self.tau)

    def _compute_pd_tau(self, output):
        output[self.leg_actions_to_mujoco] = pd_ctrl(
            self.targ_dof_pos - self.data.qpos[7:][self.leg_joint_idx],
            -self.data.qvel[6:][self.leg_joint_idx],
            self.kpsPos,
            self.kdsPos,
        )
        output[self.wheel_actions_to_mujoco] = pd_ctrl(
            self._zero_wheel_tau_error,
            self.targ_dof_vel - self.data.qvel[6:][self.wheel_joint_idx],
            self.kpsVel,
            self.kdsVel,
        )

    def _make_onnx_session(self, onnx_path: str) -> ort.InferenceSession:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        return ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)

    def _update_proprioception(self):
        omega = self.data.qvel[3:6]
        gravity = quat_rotate_inverse(
            self.data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32)
        )
        self.obs[:3] = omega * 0.5
        self.obs[3:6] = gravity
        self.obs[6:18] = (self.data.qpos[7:][self.leg_joint_idx] - self.default_angles) * 0.5
        self.obs[18:30] = self.data.qvel[6:][self.leg_joint_idx] * 0.03
        self.obs[30:34] = self.data.qvel[6:][self.wheel_joint_idx] * 0.03
        self.obs[34:50] = self.action
        return omega, gravity


class MujocoDeployWlVel(MujocoDeployWl):
    """Append the velocity command to the 50 proprioceptive observations."""

    def update_tau(self):
        super().update_tau()
        self.send_plotjuggler_data("targ_pos", self.targ_dof_pos)
        self.send_plotjuggler_data("targ_vel", self.targ_dof_vel)
        self.send_plotjuggler_data("tau", self.tau)

    def update_model_in(self):
        self.model_in = self.obs

    def update_obs(self):
        self._update_proprioception()
        self.obs[50:53] = self.cmd
        self.send_plotjuggler_data("cmd", self.cmd)
        self.send_plotjuggler_data("obs", self.obs)


class MujocoDeployWlGait(MujocoDeployWlVel):
    reset_height: float

    def reset(self):
        super().reset()
        self.data.qpos[2] = self.reset_height

    def _init_control(self):
        super()._init_control()
        self.gait = CommandGaitPhaseGenerator(self.config)

    def _reset_control(self):
        super()._reset_control()
        self.gait.reset()
        self.obs[53:55] = self.gait.observation

    def step(self):
        # The first policy call reads reset phases. Later calls observe the phase
        # generated by the previous interval, before update_cmd changes its command.
        if self.counter > 0 and self.counter % self.control_decimation == 0:
            mujoco.mj_forward(self.robot, self.data)
            self.gait.update(self.cmd)
        super().step()

    def update_obs(self):
        super().update_obs()
        self.obs[53:55] = self.gait.observation
        self.send_plotjuggler_data("gait_phase", self.obs[53:55])


class MujocoDeployWlFallRec(MujocoDeployWl):
    leg_effort_limit: float
    wheel_effort_limit: float

    def __init__(self, config: WheelLeggedConfig, device="cpu"):
        self.rng = np.random.default_rng()
        self.selected_terrain_index = 0
        self.current_terrain_index = -1
        self.policy_active = False
        self._remote_status = None
        super().__init__(config, device)
        self.reset()

    @property
    def selected_terrain_name(self):
        return self.terrain.names[self.selected_terrain_index]

    @property
    def current_terrain_name(self):
        return self.terrain.names[self.current_terrain_index] if self.current_terrain_index >= 0 else "outside"

    def _prepare_scene(self, merged):
        self.terrain = FallRecoveryTerrain()
        for world in merged.findall("worldbody"):
            for geom in world.findall("geom"):
                if geom.get("type") == "plane":
                    world.remove(geom)
        merged.extend((self.terrain.asset, self.terrain.worldbody))

    def _init_control(self):
        super()._init_control()
        joint_ids = self.robot.actuator_trnid[:, 0]
        self._joint_ids = joint_ids
        self._joint_qpos = self.robot.jnt_qposadr[joint_ids]
        self._joint_dof = self.robot.jnt_dofadr[joint_ids]
        robot_bodies = {self._base_body_id}
        for body in range(self._base_body_id + 1, self.robot.nbody):
            if self.robot.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        self._collision_geoms = np.array(
            [
                geom
                for geom in range(self.robot.ngeom)
                if self.robot.geom_bodyid[geom] in robot_bodies
                and (self.robot.geom_contype[geom] or self.robot.geom_conaffinity[geom])
            ]
        )

    def collision_bounds(self):
        """World AABB of collision bounding spheres, conservative for every base/joint pose."""
        centers = self.data.geom_xpos[self._collision_geoms]
        radii = self.robot.geom_rbound[self._collision_geoms, None]
        return (centers - radii).min(axis=0), (centers + radii).max(axis=0)

    def reset(self):
        super().reset()
        self.policy_active = False
        # Preserve held-button levels through reset, so a reset cannot synthesize another edge.
        self.prev_l2_pressed = self.gamepad.is_axis_pressed("L2", threshold=0.5)
        self.prev_r2_pressed = self.gamepad.is_axis_pressed("R2", threshold=0.5)
        self.prev_a_pressed = self.gamepad.is_button_pressed("A")
        q = self._base_qpos_adr
        self.data.qpos[q : q + 2] = self.terrain.centers[self.selected_terrain_index] + self.rng.uniform(-3, 3, 2)
        self.data.qpos[q + 2] = 0.0
        euler = self.rng.uniform(-np.pi, np.pi, 3)
        mujoco.mju_euler2Quat(self.data.qpos[q + 3 : q + 7], euler, "xyz")
        legs = self._joint_qpos[self.leg_joint_idx]
        limits = self.robot.jnt_range[self._joint_ids[self.leg_joint_idx]]
        self.data.qpos[legs] = np.clip(
            self.default_angles + self.rng.uniform(-2.5, 2.5, 12),
            limits[:, 0],
            limits[:, 1],
        )
        self.data.qpos[self._joint_qpos[self.wheel_joint_idx]] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.targ_dof_pos[:] = 0.0
        self.targ_dof_vel[:] = 0.0
        self.model_in = np.zeros((1, self.num_obs), dtype=np.float32)
        mujoco.mj_forward(self.robot, self.data)
        lower, upper = self.collision_bounds()
        highest = self.terrain.max_height(lower[:2], upper[:2])
        self.data.qpos[q + 2] += highest + 0.1 - lower[2]
        mujoco.mj_forward(self.robot, self.data)
        self._update_terrain_state()
        self._print_status("spawn")

    def run(self, duration=1e3):
        # __init__ already placed the robot in a passive randomized state.
        if self.remote_enabled:
            self._run_remote_viewer(duration)
        else:
            self._run_native_viewer(duration)

    def handle_gamepad_events(self):
        left = self.gamepad.is_button_rising_edge("DPadLeft")
        right = self.gamepad.is_button_rising_edge("DPadRight")
        reset = self.gamepad.is_axis_pressed("L2", threshold=0.5) and not self.prev_l2_pressed
        switch = left != right
        if switch:
            self.selected_terrain_index = (self.selected_terrain_index + (1 if right else -1)) % 4
            self._print_status("select")
        super().handle_gamepad_events()
        if switch and not reset:
            self.reset()
        if not (reset or switch) and self.gamepad.is_button_rising_edge("Y"):
            self.policy_active = True
            self._print_status("activate")

    def update_cmd(self):
        self.cmd[:] = 0.0

    def update_obs(self):
        q = self._base_qpos_adr
        omega = self.data.qvel[self._base_dof_adr + 3 : self._base_dof_adr + 6]
        gravity = quat_rotate_inverse(self.data.qpos[q + 3 : q + 7], np.array((0.0, 0.0, -1.0)))
        positions = self.data.qpos[self._joint_qpos[self.leg_joint_idx]] - self.default_angles
        velocities = self.data.qvel[self._joint_dof[np.r_[self.leg_joint_idx, self.wheel_joint_idx]]]
        self.obs[:] = np.concatenate(
            (
                np.clip(omega, -100, 100) * 0.5,
                np.clip(gravity, -100, 100),
                np.clip(positions, -100, 100) * 0.5,
                np.clip(velocities, -100, 100) * 0.03,
                np.clip(self.action, -100, 100),
            )
        )
        self.send_plotjuggler_data("obs", self.obs)

    def update_model_in(self):
        self.model_in = self.obs[None, :]

    def update_action(self):
        if not self.policy_active:
            return
        super().update_action()
        self.targ_dof_pos = np.clip(self.targ_dof_pos, -10.0, 10.0)
        wheel_targets = np.clip(self.targ_dof_vel, -200.0, 200.0)
        self.targ_dof_vel = np.sign(wheel_targets) * np.maximum(
            np.abs(wheel_targets) - self.wheel_action_vel_deadzone,
            0.0,
        )

    def update_tau(self):
        if not self.policy_active:
            self.tau[:] = 0.0
            self.data.ctrl[:] = 0.0
            return
        super().update_tau()
        self.tau[self.leg_actions_to_mujoco] = np.clip(
            self.tau[self.leg_actions_to_mujoco], -self.leg_effort_limit, self.leg_effort_limit
        )
        self.tau[self.wheel_actions_to_mujoco] = np.clip(
            self.tau[self.wheel_actions_to_mujoco], -self.wheel_effort_limit, self.wheel_effort_limit
        )
        self.send_plotjuggler_data("tau", self.tau)

    def step(self):
        super().step()
        self._update_terrain_state()
        if self.counter % self.control_decimation == 0:
            self.send_plotjuggler_data(
                "fall_rec",
                {
                    "selected_terrain_index": self.selected_terrain_index,
                    "selected_terrain_name": self.selected_terrain_name,
                    "current_terrain_index": self.current_terrain_index,
                    "current_terrain_name": self.current_terrain_name,
                    "policy_active": self.policy_active,
                },
            )

    def _update_terrain_state(self):
        q = self._base_qpos_adr
        self.current_terrain_index = self.terrain.region_index(self.data.qpos[q : q + 2])
        if self._remote_status is not None:
            content = self._status_text()
            if self._remote_status.content != content:
                self._remote_status.content = content

    def _status_text(self):
        return (
            f"Selected: **{self.selected_terrain_name}**  \n"
            f"Current: **{self.current_terrain_name}**  \n"
            f"Policy: **{'ACTIVE' if self.policy_active else 'OFF (zero torque)'}**"
        )

    def _print_status(self, event):
        print(
            f"[{self.deploy_name}] {event}: selected={self.selected_terrain_name}, "
            f"current={self.current_terrain_name}, policy={'ON' if self.policy_active else 'OFF'}, "
            f"base={self.data.qpos[self._base_qpos_adr : self._base_qpos_adr + 3]}"
        )
        self._update_terrain_state()

    def _create_remote_viewer(self):
        server, scene = super()._create_remote_viewer()
        self._remote_status = server.gui.add_markdown(self._status_text())
        return server, scene

    def _update_base_state_hud(self):
        if self.viewer is None:
            return
        z, yaw, omega, velocity = _base_state_from_free_joint(self.data, self._base_qpos_adr, self._base_dof_adr)
        self.viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Selected terrain\nCurrent terrain\nPolicy\nz_world [m]\nyaw_world [rad]\nomega_base\nvelocity_base",
                f"{self.selected_terrain_name}\n{self.current_terrain_name}\n"
                f"{'ACTIVE' if self.policy_active else 'OFF (zero torque)'}\n{z:+.3f}\n{yaw:+.3f}\n"
                f"{np.array2string(omega, precision=3)}\n{np.array2string(velocity, precision=3)}",
            )
        )
