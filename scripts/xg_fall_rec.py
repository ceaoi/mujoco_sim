"""Deploy the XG recurrent fall-recovery student on four fixed terrain patches."""

import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from mujoco_sim.configs import WheelLeggedConfig, XgFallRecConfig
from mujoco_sim.scripts.base.base import _base_state_from_free_joint
from mujoco_sim.scripts.base.base_wl import MujocoDeployWl
from mujoco_sim.utils.deploy_func import quat_rotate_inverse
from mujoco_sim.utils.fall_rec_terrain import FallRecoveryTerrain


class XgFallRecDeploy(MujocoDeployWl):
    deploy_name = "xg_fall_rec"
    leg_effort_limit = 65.0
    wheel_effort_limit = 25.0

    def __init__(self, config: WheelLeggedConfig, device="cpu"):
        self.rng = np.random.default_rng()
        self.selected_terrain_index = 0
        self.current_terrain_index = -1
        self.policy_active = False
        self._remote_status = None
        super().__init__(config, device)
        self.reset()

    @property
    def selected_terrain_name(self):
        return self.terrain.names[self.selected_terrain_index]

    @property
    def current_terrain_name(self):
        return self.terrain.names[self.current_terrain_index] if self.current_terrain_index >= 0 else "outside"

    def _build_merged_xml(self, robot_xml_path, ball_xml_path, terrain_xml_path=None):
        self.terrain = FallRecoveryTerrain()
        # All file references become absolute before the copied XML leaves its asset directory.
        # Compile while the temporary directory exists, then discard it in _load_model.
        self._scene_directory = TemporaryDirectory(prefix=f"{self.deploy_name}_")
        merged = ET.Element("mujoco", model=self.deploy_name)
        for path in (robot_xml_path, ball_xml_path):
            path = Path(path).resolve()
            root = ET.parse(path).getroot()
            for asset in root.findall("./asset/*[@file]"):
                asset.set("file", str((path.parent / asset.get("file")).resolve()))
            for world in root.findall("worldbody"):
                for geom in world.findall("geom"):
                    if geom.get("type") == "plane":
                        world.remove(geom)
            merged.extend(root)
        merged.extend((self.terrain.asset, self.terrain.worldbody))
        path = Path(self._scene_directory.name) / "scene.xml"
        ET.ElementTree(merged).write(path, encoding="utf-8")
        return str(path)

    def _load_model(self, merged_xml_path):
        try:
            return super()._load_model(merged_xml_path)
        finally:
            self._scene_directory.cleanup()

    def _init_control(self):
        super()._init_control()
        joint_ids = self.robot.actuator_trnid[:, 0]
        self._joint_ids = joint_ids
        self._joint_qpos = self.robot.jnt_qposadr[joint_ids]
        self._joint_dof = self.robot.jnt_dofadr[joint_ids]
        robot_bodies = {self._base_body_id}
        for body in range(self._base_body_id + 1, self.robot.nbody):
            if self.robot.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        self._collision_geoms = np.array(
            [
                geom
                for geom in range(self.robot.ngeom)
                if self.robot.geom_bodyid[geom] in robot_bodies
                and (self.robot.geom_contype[geom] or self.robot.geom_conaffinity[geom])
            ]
        )

    def collision_bounds(self):
        """World AABB of collision bounding spheres, conservative for every base/joint pose."""
        centers = self.data.geom_xpos[self._collision_geoms]
        radii = self.robot.geom_rbound[self._collision_geoms, None]
        return (centers - radii).min(axis=0), (centers + radii).max(axis=0)

    def reset(self):
        super().reset()
        self.policy_active = False
        # Preserve held-button levels through reset, so a reset cannot synthesize another edge.
        self.prev_l2_pressed = self.gamepad.is_axis_pressed("L2", threshold=0.5)
        self.prev_r2_pressed = self.gamepad.is_axis_pressed("R2", threshold=0.5)
        self.prev_a_pressed = self.gamepad.is_button_pressed("A")
        q = self._base_qpos_adr
        self.data.qpos[q : q + 2] = self.terrain.centers[self.selected_terrain_index] + self.rng.uniform(-3, 3, 2)
        self.data.qpos[q + 2] = 0.0
        euler = self.rng.uniform(-np.pi, np.pi, 3)
        mujoco.mju_euler2Quat(self.data.qpos[q + 3 : q + 7], euler, "xyz")
        legs = self._joint_qpos[self.leg_joint_idx]
        limits = self.robot.jnt_range[self._joint_ids[self.leg_joint_idx]]
        self.data.qpos[legs] = np.clip(
            self.default_angles + self.rng.uniform(-2.5, 2.5, 12),
            limits[:, 0],
            limits[:, 1],
        )
        self.data.qpos[self._joint_qpos[self.wheel_joint_idx]] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.targ_dof_pos[:] = 0.0
        self.targ_dof_vel[:] = 0.0
        self.model_in = np.zeros((1, self.num_obs), dtype=np.float32)
        mujoco.mj_forward(self.robot, self.data)
        lower, upper = self.collision_bounds()
        highest = self.terrain.max_height(lower[:2], upper[:2])
        self.data.qpos[q + 2] += highest + 0.1 - lower[2]
        mujoco.mj_forward(self.robot, self.data)
        self._update_terrain_state()
        self._print_status("spawn")

    def run(self, duration=1e3):
        # __init__ already placed the robot in a passive randomized state.
        if self.remote_enabled:
            self._run_remote_viewer(duration)
        else:
            self._run_native_viewer(duration)

    def handle_gamepad_events(self):
        left = self.gamepad.is_button_rising_edge("DPadLeft")
        right = self.gamepad.is_button_rising_edge("DPadRight")
        reset = self.gamepad.is_axis_pressed("L2", threshold=0.5) and not self.prev_l2_pressed
        switch = left != right
        if switch:
            self.selected_terrain_index = (self.selected_terrain_index + (1 if right else -1)) % 4
            self._print_status("select")
        super().handle_gamepad_events()
        if switch and not reset:
            self.reset()
        if not (reset or switch) and self.gamepad.is_button_rising_edge("Y"):
            self.policy_active = True
            self._print_status("activate")

    def update_cmd(self):
        self.cmd[:] = 0.0

    def update_obs(self):
        q = self._base_qpos_adr
        omega = self.data.qvel[self._base_dof_adr + 3 : self._base_dof_adr + 6]
        gravity = quat_rotate_inverse(self.data.qpos[q + 3 : q + 7], np.array((0.0, 0.0, -1.0)))
        positions = self.data.qpos[self._joint_qpos[self.leg_joint_idx]] - self.default_angles
        velocities = self.data.qvel[self._joint_dof[np.r_[self.leg_joint_idx, self.wheel_joint_idx]]]
        self.obs[:] = np.concatenate(
            (
                np.clip(omega, -100, 100) * 0.5,
                np.clip(gravity, -100, 100),
                np.clip(positions, -100, 100) * 0.5,
                np.clip(velocities, -100, 100) * 0.03,
                np.clip(self.action, -100, 100),
            )
        )
        self.send_plotjuggler_data("obs", self.obs)

    def update_model_in(self):
        self.model_in = self.obs[None, :]

    def update_action(self):
        if not self.policy_active:
            return
        super().update_action()
        self.targ_dof_pos = np.clip(self.targ_dof_pos, -10.0, 10.0)
        wheel_targets = np.clip(self.targ_dof_vel, -200.0, 200.0)
        self.targ_dof_vel = np.sign(wheel_targets) * np.maximum(
            np.abs(wheel_targets) - self.wheel_action_vel_deadzone,
            0.0,
        )

    def update_tau(self):
        if not self.policy_active:
            self.tau[:] = 0.0
            self.data.ctrl[:] = 0.0
            return
        super().update_tau()
        self.tau[self.leg_actions_to_mujoco] = np.clip(
            self.tau[self.leg_actions_to_mujoco], -self.leg_effort_limit, self.leg_effort_limit
        )
        self.tau[self.wheel_actions_to_mujoco] = np.clip(
            self.tau[self.wheel_actions_to_mujoco], -self.wheel_effort_limit, self.wheel_effort_limit
        )
        self.send_plotjuggler_data("tau", self.tau)

    def step(self):
        super().step()
        self._update_terrain_state()
        if self.counter % self.control_decimation == 0:
            self.send_plotjuggler_data(
                "fall_rec",
                {
                    "selected_terrain_index": self.selected_terrain_index,
                    "selected_terrain_name": self.selected_terrain_name,
                    "current_terrain_index": self.current_terrain_index,
                    "current_terrain_name": self.current_terrain_name,
                    "policy_active": self.policy_active,
                },
            )

    def _update_terrain_state(self):
        q = self._base_qpos_adr
        self.current_terrain_index = self.terrain.region_index(self.data.qpos[q : q + 2])
        if self._remote_status is not None:
            content = self._status_text()
            if self._remote_status.content != content:
                self._remote_status.content = content

    def _status_text(self):
        return (
            f"Selected: **{self.selected_terrain_name}**  \n"
            f"Current: **{self.current_terrain_name}**  \n"
            f"Policy: **{'ACTIVE' if self.policy_active else 'OFF (zero torque)'}**"
        )

    def _print_status(self, event):
        print(
            f"[{self.deploy_name}] {event}: selected={self.selected_terrain_name}, "
            f"current={self.current_terrain_name}, policy={'ON' if self.policy_active else 'OFF'}, "
            f"base={self.data.qpos[self._base_qpos_adr : self._base_qpos_adr + 3]}"
        )
        self._update_terrain_state()

    def _create_remote_viewer(self):
        server, scene = super()._create_remote_viewer()
        self._remote_status = server.gui.add_markdown(self._status_text())
        return server, scene

    def _update_base_state_hud(self):
        if self.viewer is None:
            return
        z, yaw, omega, velocity = _base_state_from_free_joint(self.data, self._base_qpos_adr, self._base_dof_adr)
        self.viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Selected terrain\nCurrent terrain\nPolicy\nz_world [m]\nyaw_world [rad]\nomega_base\nvelocity_base",
                f"{self.selected_terrain_name}\n{self.current_terrain_name}\n"
                f"{'ACTIVE' if self.policy_active else 'OFF (zero torque)'}\n{z:+.3f}\n{yaw:+.3f}\n"
                f"{np.array2string(omega, precision=3)}\n{np.array2string(velocity, precision=3)}",
            )
        )


if __name__ == "__main__":
    XgFallRecDeploy(XgFallRecConfig()).run()
