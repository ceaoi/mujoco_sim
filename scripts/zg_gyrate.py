"""Deploy the stateless ZG MixActor ONNX policy with manual mode selection."""

import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from mujoco_sim.configs import ZgGyrateConfig
from mujoco_sim.scripts.zb02w_flat import Zb02wFlatDeploy
from mujoco_sim.scripts.zb02w_gyrate import Zb02wGyrateDeploy


class ZgGyrateDeploy(Zb02wGyrateDeploy):
    """Keep gyrate controls/PD while replacing its GRU path with stateless inference."""

    def __init__(self, config: ZgGyrateConfig, device="cpu"):
        Zb02wFlatDeploy.__init__(self, config, device)
        self._init_tau_response()
        self.mode = 0
        self.model_in = np.zeros(self.num_obs + self.num_modes, dtype=np.float32)

    def _reset_control(self):
        Zb02wFlatDeploy._reset_control(self)
        self.tau[:] = 0.0
        self._target_tau[:] = 0.0
        self._tau_response_delta[:] = 0.0
        self.model_in[:] = 0.0
        self.mode = 0

    def reset(self):
        super().reset()
        self.data.qpos[7 + self.leg_joint_idx] = self.default_angles
        mujoco.mj_forward(self.robot, self.data)

    def update_obs(self):
        super().update_obs()
        # Training clips each raw term before scaling; these are the equivalent scaled bounds.
        np.clip(self.obs[:3], -50.0, 50.0, out=self.obs[:3])
        np.clip(self.obs[3:6], -100.0, 100.0, out=self.obs[3:6])
        np.clip(self.obs[6:18], -50.0, 50.0, out=self.obs[6:18])
        np.clip(self.obs[18:34], -3.0, 3.0, out=self.obs[18:34])
        np.clip(self.obs[34:50], -100.0, 100.0, out=self.obs[34:50])

    def update_action(self):
        inp = np.ascontiguousarray(self.model_in[None, :], dtype=np.float32)
        action = self.policy.run([self.policy_output_name], {self.policy_input_name: inp})[0]
        self.action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -100.0, 100.0)
        self.targ_dof_pos = np.clip(
            self.action[: self.num_actions_pos] * self.action_scale_pos + self.default_angles,
            -100.0,
            100.0,
        )
        wheel_target = np.clip(self.action[self.num_actions_pos :] * self.action_scale_vel, -100.0, 100.0)
        self.targ_dof_vel = np.sign(wheel_target) * np.maximum(
            np.abs(wheel_target) - self.wheel_action_vel_deadzone,
            0.0,
        )
        self.send_plotjuggler_data("actions", self.action)
        self.send_plotjuggler_data("wheel_vel", self.data.qvel[6:][self.wheel_joint_idx])

    def _build_merged_xml(self, robot_xml_path, ball_xml_path, terrain_xml_path=None):
        self._scene_directory = TemporaryDirectory(prefix="zg_gyrate_")
        merged = ET.Element("mujoco", model="zg_gyrate")
        try:
            for path in (robot_xml_path, ball_xml_path, terrain_xml_path):
                if path is None:
                    continue
                path = Path(path).resolve()
                root = ET.parse(path).getroot()
                for asset in root.findall("./asset/*[@file]"):
                    asset.set("file", str((path.parent / asset.get("file")).resolve()))
                merged.extend(root)
            merged_path = Path(self._scene_directory.name) / "scene.xml"
            ET.ElementTree(merged).write(merged_path, encoding="utf-8")
            return str(merged_path)
        except BaseException:
            self._scene_directory.cleanup()
            raise

    def _load_model(self, merged_xml_path):
        try:
            return super()._load_model(merged_xml_path)
        finally:
            self._scene_directory.cleanup()


if __name__ == "__main__":
    deploy = ZgGyrateDeploy(ZgGyrateConfig())
    deploy.run()
