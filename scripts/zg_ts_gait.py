import mujoco
import numpy as np

from mujoco_sim.configs import ZgTsGaitConfig
from mujoco_sim.scripts.xg_ts import XgTsDeploy
from mujoco_sim.scripts.xg_ts_gait import XgTsGaitDeploy
from mujoco_sim.utils.gait_phase_generator import ZgGaitPhaseGenerator


class ZgTsGaitDeploy(XgTsGaitDeploy):
    """Deploy the ZG student with 53 policy observations and two gait phases."""

    def _init_control(self):
        super()._init_control()
        self.gait = ZgGaitPhaseGenerator(self.config)

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.62

    def _zg_base_gait_state(self) -> tuple[float, float, np.ndarray]:
        """Return COM vy/ay and angular velocity, all in the base frame."""
        acceleration_y, angular_velocity = self._base_gait_state()
        velocity_world = self._base_com_jacobian @ self.data.qvel
        rotation_base_to_world = self.data.xmat[self._base_body_id].reshape(3, 3)
        velocity_y = float((rotation_base_to_world.T @ velocity_world)[1])
        return velocity_y, acceleration_y, angular_velocity

    def step(self):
        # Update once with the completed interval's command, before reading the next one.
        if self.counter > 0 and self.counter % self.control_decimation == 0:
            mujoco.mj_forward(self.robot, self.data)
            velocity_y, acceleration_y, angular_velocity = self._zg_base_gait_state()
            self.gait.update(self.cmd, velocity_y, acceleration_y, angular_velocity)
        XgTsDeploy.step(self)


if __name__ == "__main__":
    deploy = ZgTsGaitDeploy(ZgTsGaitConfig())
    deploy.run()
