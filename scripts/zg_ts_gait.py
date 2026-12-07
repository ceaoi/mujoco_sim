import mujoco

from mujoco_sim.configs import ZgTsGaitConfig
from mujoco_sim.scripts.xg_ts import XgTsDeploy
from mujoco_sim.scripts.xg_ts_gait import XgTsGaitDeploy
from mujoco_sim.utils.gait_phase_generator import ZgTrainingGaitPhaseGenerator


class ZgTsGaitDeploy(XgTsGaitDeploy):
    """Deploy the ZG student with 53 policy observations and two gait phases."""

    def _init_control(self):
        XgTsDeploy._init_control(self)
        self._validate_student_policy_signature()
        self.gait = ZgTrainingGaitPhaseGenerator(self.config)

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.62

    def step(self):
        # Update once with the completed interval's command, before reading the next one.
        if self.counter > 0 and self.counter % self.control_decimation == 0:
            mujoco.mj_forward(self.robot, self.data)
            self.gait.update(self.cmd)
        XgTsDeploy.step(self)


if __name__ == "__main__":
    deploy = ZgTsGaitDeploy(ZgTsGaitConfig())
    deploy.run()
