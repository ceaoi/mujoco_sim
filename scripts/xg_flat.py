from mujoco_sim.configs import XgFlatConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlGait


class XgFlatDeploy(MujocoDeployWlGait):
    deploy_name = "xg_flat"
    reset_height = 0.5082


if __name__ == "__main__":
    XgFlatDeploy(XgFlatConfig()).run()
