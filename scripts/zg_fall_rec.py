"""Deploy the ZG recurrent fall-recovery student on four fixed terrain patches."""

from mujoco_sim.configs import ZgFallRecConfig
from mujoco_sim.scripts.xg_fall_rec import XgFallRecDeploy


class ZgFallRecDeploy(XgFallRecDeploy):
    """Use ZG's controller and torque limits with the shared recovery workflow."""

    deploy_name = "zg_fall_rec"
    leg_effort_limit = 185.0
    wheel_effort_limit = 25.0


if __name__ == "__main__":
    ZgFallRecDeploy(ZgFallRecConfig()).run()
