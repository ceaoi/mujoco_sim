"""Deploy the stateless ZG MixActor ONNX policy with manual mode selection."""

import mujoco
import numpy as np

from mujoco_sim.configs import ZgGyrateConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWl


class ZgGyrateDeploy(MujocoDeployWl):
    deploy_name = "zg_gyrate"
    num_modes = 3
    torque_tracking_time = 5.0e-3
    torque_tracking_fraction = 0.95

    def __init__(self, config: ZgGyrateConfig, device="cpu"):
        super().__init__(config, device)
        self._init_tau_response()
        self.mode = 0
        self.model_in = np.zeros(self.num_obs + self.num_modes, dtype=np.float32)

    def _reset_control(self):
        super()._reset_control()
        self.tau[:] = 0.0
        self._target_tau[:] = 0.0
        self._tau_response_delta[:] = 0.0
        self.model_in[:] = 0.0
        self.mode = 0

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.62
        self.data.qpos[7 + self.leg_joint_idx] = self.default_angles
        mujoco.mj_forward(self.robot, self.data)

    def _init_tau_response(self):
        self._target_tau = np.zeros_like(self.tau)
        self._tau_response_delta = np.zeros_like(self.tau)
        remaining_fraction = 1.0 - self.torque_tracking_fraction
        self._tau_response_alpha = np.float32(
            1.0 - remaining_fraction ** (self.sim_dt / self.torque_tracking_time)
        )

    def update_tau(self):
        self._compute_pd_tau(self._target_tau, self.data.qvel[6:][self.wheel_joint_idx])
        np.subtract(self._target_tau, self.tau, out=self._tau_response_delta)
        np.multiply(
            self._tau_response_delta,
            self._tau_response_alpha,
            out=self._tau_response_delta,
        )
        np.add(self.tau, self._tau_response_delta, out=self.tau)

        self.send_plotjuggler_data("targ_pos", self.targ_dof_pos)
        self.send_plotjuggler_data("targ_vel", self.targ_dof_vel)
        self.send_plotjuggler_data("tau", self.tau)

    def handle_gamepad_events(self):
        super().handle_gamepad_events()
        self._update_mode_from_gamepad()

    def _update_mode_from_gamepad(self):
        """根据模式按键上升沿切换 mode，并保持到下一次模式按键触发。"""
        if self.gamepad.is_button_rising_edge("X"):
            mode = 0
        elif self.gamepad.is_button_rising_edge("Y"):
            mode = 1
        elif self.gamepad.is_button_rising_edge("B"):
            mode = 2
        else:
            return

        self.mode = mode
        print(f"[deploy_mujoco] Policy mode -> {self.mode}")

    @staticmethod
    def compute_world_ang_vel_z(base_ang_vel, projected_gravity):
        world_z_base = -projected_gravity
        return float(np.dot(base_ang_vel, world_z_base))

    def update_obs(self):
        omega, gravity = self._update_proprioception()
        self.send_plotjuggler_data("world_ang_vel_z", self.compute_world_ang_vel_z(omega, gravity))
        # Training clips each raw term before scaling; these are the equivalent scaled bounds.
        np.clip(self.obs[:3], -50.0, 50.0, out=self.obs[:3])
        np.clip(self.obs[3:6], -100.0, 100.0, out=self.obs[3:6])
        np.clip(self.obs[6:18], -50.0, 50.0, out=self.obs[6:18])
        np.clip(self.obs[18:34], -3.0, 3.0, out=self.obs[18:34])
        np.clip(self.action, -100.0, 100.0, out=self.obs[34:50])

    def update_model_in(self):
        """在 50 维 policy 观测末尾拼接当前 mode 的 one-hot。"""
        self.model_in[:self.num_obs] = self.obs
        self.model_in[self.num_obs:] = 0.0
        self.model_in[self.num_obs + self.mode] = 1.0

    def update_action(self):
        inp = np.ascontiguousarray(self.model_in[None, :], dtype=np.float32)
        action = self.policy.run([self.policy_output_name], {self.policy_input_name: inp})[0]
        self.action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -100.0, 100.0)
        self.targ_dof_pos = np.clip(
            self.action[: self.num_actions_pos] * self.action_scale_pos + self.default_angles,
            -100.0,
            100.0,
        )
        wheel_target = np.clip(self.action[self.num_actions_pos :] * self.action_scale_vel, -100.0, 100.0)
        self.targ_dof_vel = np.sign(wheel_target) * np.maximum(
            np.abs(wheel_target) - self.wheel_action_vel_deadzone,
            0.0,
        )
        self.send_plotjuggler_data("actions", self.action)
        self.send_plotjuggler_data("wheel_vel", self.data.qvel[6:][self.wheel_joint_idx])


if __name__ == "__main__":
    deploy = ZgGyrateDeploy(ZgGyrateConfig())
    deploy.run()
