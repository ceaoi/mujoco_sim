import mujoco

from mujoco_sim.configs import XgFlatConfig
from mujoco_sim.scripts.zb02w_flat import Zb02wFlatDeploy
from mujoco_sim.utils.gait_phase_generator import CommandGaitPhaseGenerator


class XgFlatDeploy(Zb02wFlatDeploy):
    """Deploy the 55-D feed-forward XG policy with reset-masked gait phases."""

    def _init_control(self):
        super()._init_control()
        self.gait = CommandGaitPhaseGenerator(self.config)

    def _reset_control(self):
        super()._reset_control()
        self.gait.reset()
        self.obs[53:55] = self.gait.observation

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.5082

    def step(self):
        # Observe the completed interval before update_cmd reads the next command.
        # The first policy call uses the reset phases without advancing the clock.
        if self.counter > 0 and self.counter % self.control_decimation == 0:
            mujoco.mj_forward(self.robot, self.data)
            self.gait.update(self.cmd)
        super().step()

    def update_obs(self):
        super().update_obs()
        self.obs[53:55] = self.gait.observation
        self.send_plotjuggler_data("gait_phase", self.obs[53:55])


if __name__ == "__main__":
    deploy = XgFlatDeploy(XgFlatConfig())
    deploy.run()
