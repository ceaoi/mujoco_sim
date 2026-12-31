from mujoco_sim.configs import XgFallRecConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlFallRec


class XgFallRecDeploy(MujocoDeployWlFallRec):
    deploy_name = "xg_fall_rec"
    leg_effort_limit = 65.0
    wheel_effort_limit = 25.0


if __name__ == "__main__":
    XgFallRecDeploy(XgFallRecConfig()).run()
