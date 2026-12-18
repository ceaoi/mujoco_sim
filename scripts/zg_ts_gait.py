from mujoco_sim.configs import ZgTsGaitConfig
from mujoco_sim.scripts.xg_ts_gait import XgTsGaitDeploy


class ZgTsGaitDeploy(XgTsGaitDeploy):
    """Deploy the ZG student with 53 policy observations and two gait phases."""

    def reset(self):
        super().reset()
        self.data.qpos[2] = 0.62


if __name__ == "__main__":
    deploy = ZgTsGaitDeploy(ZgTsGaitConfig())
    deploy.run()
