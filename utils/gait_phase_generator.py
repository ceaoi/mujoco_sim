from __future__ import annotations

import math

import numpy as np

from mujoco_sim.configs import M20FlatConfig, XgTsGaitConfig, ZgTsGaitConfig


class GaitPhaseGenerator:
    """Single-env gait generator for MuJoCo deployment.

    Mirrors the logic of IsaacLab `GaitStateCommand` and outputs
    `[phase, clock_fl, clock_fr, clock_hl, clock_hr]`.
    """

    def __init__(self, config: M20FlatConfig):
        self.gait_freq = float(config.gait_freq)
        self.no_constraint_lin_acc_threshold = float(config.no_constraint_lin_acc_threshold)
        self.stop_hold_time_factor = float(config.stop_hold_time_factor)
        self.switch_threshold = float(config.switch_threshold)

        self.gait_offset_leftward = np.asarray(config.gait_offset_leftward, dtype=np.float32)
        self.gait_offset_rightward = np.asarray(config.gait_offset_rightward, dtype=np.float32)
        self._dt = np.asarray(
            config.control_decimation * config.simulation_dt,
            dtype=np.float32,
        )
        self.reset()

    def reset(self) -> None:
        self.gait_phase = np.float32(-1e-9)
        self.gait_clock = np.zeros(4, dtype=np.float32)
        self.gait_offsets = self.gait_offset_leftward.copy()

        self.stop_timer = np.float32(0.0)
        self.last_should_run_clock = False
        
    def _update_gait(self, cmd: np.ndarray, base_lin_acc_y: float) -> np.ndarray:
        # matches: is_active = norm(cmd[1:3]) > 0.0
        is_active = float(np.linalg.norm(cmd[1:3])) > 0.0
        # matches: is_unstable = (~is_active) & (abs(base_lin_acc_y) > threshold)
        is_unstable = (not is_active) and (abs(float(base_lin_acc_y)) > self.no_constraint_lin_acc_threshold)

        # stop-hold logic
        if is_active:
            self.stop_timer = np.float32(self.stop_hold_time_factor / self.gait_freq)
        else:
            self.stop_timer = np.float32(max(0.0, float(self.stop_timer - self._dt)))
        is_unstable = is_unstable or ((not is_active) and (self.stop_timer > 0.0))

        should_run_clock = is_active
        if should_run_clock:
            self.gait_phase = np.float32((float(self.gait_phase) + float(self._dt) * self.gait_freq) % 1.0)
        else:
            self.gait_phase = np.float32(-1e-9)

        if is_unstable:
            self.gait_phase = np.float32(-2e-9)

        # choose offsets from lateral/yaw command sign when starting a run segment
        is_leftward = (cmd[1] > 0.0) or ((cmd[1] == 0.0) and (cmd[2] > 0.0))
        new_offsets = self.gait_offset_leftward if is_leftward else self.gait_offset_rightward
        if (not self.last_should_run_clock) and should_run_clock:
            self.gait_offsets = new_offsets.copy()

        phase_per_leg = (float(self.gait_phase) + self.gait_offsets) * (1.0 if self.gait_phase >= 0.0 else 0.0)
        self.gait_clock = np.sin(2.0 * math.pi * phase_per_leg).astype(np.float32)
        if is_unstable:
            self.gait_clock[:] = self.switch_threshold

        self.last_should_run_clock = should_run_clock

        out = np.zeros(5, dtype=np.float32)
        out[0] = self.gait_phase
        out[1:] = self.gait_clock
        return out


class CommandGaitPhaseGenerator:
    """Command-driven normalized gait clock with fixed or command-dependent frequency."""

    def __init__(self, config: XgTsGaitConfig | ZgTsGaitConfig):
        self.freq_min = np.float32(config.gait_freq_range[0])
        self.freq_span = np.float32(config.gait_freq_range[1] - config.gait_freq_range[0])
        self.yaw_weight = np.float32(0.5 if isinstance(config, ZgTsGaitConfig) else 1.0)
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
