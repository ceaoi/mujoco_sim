from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mujoco_sim.configs import XgTsGaitConfig, ZgTsGaitConfig


class CommandGaitPhaseGenerator:
    """Command-driven normalized gait clock with fixed or command-dependent frequency."""

    def __init__(self, config: XgTsGaitConfig | ZgTsGaitConfig):
        self.freq_min = np.float32(config.gait_freq_range[0])
        self.freq_span = np.float32(config.gait_freq_range[1] - config.gait_freq_range[0])
        self.yaw_weight = np.float32(config.gait_yaw_weight)
        self.freq = self.freq_min
        self.dt = np.float32(config.control_decimation * config.simulation_dt)
        self.command_threshold = np.float32(config.gait_command_threshold)
        self.turning_speed_threshold = np.float32(config.gait_turning_speed_threshold)
        self.reset()

    def reset(self) -> None:
        self.clock = np.float32(0.0)
        self.phase_a = np.float32(0.0)
        self.phase_b = np.float32(0.0)
        self.walk_mode = 0
        self.gait_reset = True

    @property
    def observation(self) -> np.ndarray:
        """Read phases without advancing the clock; reset phases are both zero."""
        return np.array([self.phase_a, self.phase_b], dtype=np.float32)

    def update(self, cmd: np.ndarray) -> np.ndarray:
        """Advance once using the completed control interval's command."""
        command = np.abs(np.asarray(cmd, dtype=np.float32))
        turning = command[2] > self.command_threshold
        diagonal_support = (
            command[1] > self.command_threshold
            or (turning and command[0] < 2.0)
        )
        self.walk_mode = 1 if diagonal_support else (2 if turning else 0)
        # Training checks the half-cycle boundary using the previous frequency.
        self.gait_reset = (self.walk_mode != 1) and (
            np.remainder(self.clock, np.float32(0.5)) + self.dt * self.freq >= np.float32(0.5)
            or self.gait_reset
        )
        speed = np.hypot(command[1], command[2] * self.yaw_weight)
        norm = np.clip(speed, np.float32(0.5), np.float32(1.0)) - np.float32(0.5)
        self.freq = self.freq_min + self.freq_span * norm / np.float32(0.5)
        self.clock = np.remainder(self.clock + self.dt * self.freq, np.float32(1.0))
        if self.gait_reset:
            self.clock = np.float32(0.0)
        angle = np.float32(2 * math.pi) * self.clock
        self.phase_a = np.sin(angle)
        self.phase_b = np.float32(0.0) if self.gait_reset else np.cos(angle)
        return self.observation
