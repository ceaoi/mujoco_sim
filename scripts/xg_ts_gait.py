from mujoco_sim.configs import XgTsGaitConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlGait


class XgTsGaitDeploy(MujocoDeployWlGait):
    deploy_name = "xg_ts_gait"
    reset_height = 0.5082


if __name__ == "__main__":
    XgTsGaitDeploy(XgTsGaitConfig()).run()
