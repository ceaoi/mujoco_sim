from mujoco_sim.configs import ZgTsGaitConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlGait


class ZgTsGaitDeploy(MujocoDeployWlGait):
    deploy_name = "zg_ts_gait"
    reset_height = 0.62


if __name__ == "__main__":
    ZgTsGaitDeploy(ZgTsGaitConfig()).run()
