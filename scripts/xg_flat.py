import mujoco
import numpy as np

from mujoco_sim.configs import XgFlatConfig
from mujoco_sim.scripts.zb02w_flat import Zb02wFlatDeploy
from mujoco_sim.utils.gait_phase_generator import ZgGaitPhaseGenerator


class XgFlatDeploy(Zb02wFlatDeploy):
    """Deploy the 55-D feed-forward XG policy with reset-masked gait phases."""

    def _init_control(self):
        super()._init_control()
        self.gait = ZgGaitPhaseGenerator(self.config)
        self._base_com_jacobian = np.zeros((3, self.robot.nv), dtype=np.float64)
        self._base_com_jacobian_dot = np.zeros_like(self._base_com_jacobian)

    def _reset_control(self):
        super()._reset_control()
        self.gait.reset()
        self.obs[53:55] = self.gait.observation

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.5082

    def _base_gait_state(self) -> tuple[float, float, np.ndarray]:
        """Return COM vy/ay and raw angular velocity in the base frame."""
        mujoco.mj_jacBodyCom(self.robot, self.data, self._base_com_jacobian, None, self._base_body_id)
        mujoco.mj_jacDot(
            self.robot,
            self.data,
            self._base_com_jacobian_dot,
            None,
            self.data.xipos[self._base_body_id],
            self._base_body_id,
        )
        velocity_world = self._base_com_jacobian @ self.data.qvel
        acceleration_world = (
            self._base_com_jacobian @ self.data.qacc + self._base_com_jacobian_dot @ self.data.qvel
        )
        rotation_base_to_world = self.data.xmat[self._base_body_id].reshape(3, 3)
        velocity_y = float((rotation_base_to_world.T @ velocity_world)[1])
        acceleration_y = float((rotation_base_to_world.T @ acceleration_world)[1])
        angular_velocity = self.data.qvel[self._base_dof_adr + 3 : self._base_dof_adr + 6]
        return velocity_y, acceleration_y, angular_velocity.copy()

    def step(self):
        # Observe the completed interval before update_cmd reads the next command.
        # The first policy call uses the reset phases without advancing the clock.
        if self.counter > 0 and self.counter % self.control_decimation == 0:
            mujoco.mj_forward(self.robot, self.data)
            velocity_y, acceleration_y, angular_velocity = self._base_gait_state()
            self.gait.update(self.cmd, velocity_y, acceleration_y, angular_velocity)
        super().step()

    def update_obs(self):
        super().update_obs()
        self.obs[53:55] = self.gait.observation
        self.send_plotjuggler_data("gait_phase", self.obs[53:55])


if __name__ == "__main__":
    deploy = XgFlatDeploy(XgFlatConfig())
    deploy.run()
