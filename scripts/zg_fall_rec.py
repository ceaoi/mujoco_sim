from mujoco_sim.configs import ZgFallRecConfig
from mujoco_sim.scripts.base.base_wl import MujocoDeployWlFallRec


class ZgFallRecDeploy(MujocoDeployWlFallRec):
    deploy_name = "zg_fall_rec"
    leg_effort_limit = 185.0
    wheel_effort_limit = 25.0


if __name__ == "__main__":
    ZgFallRecDeploy(ZgFallRecConfig()).run()
