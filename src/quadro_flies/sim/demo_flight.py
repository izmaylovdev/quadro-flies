"""Baseline PID takeoff, hover, and waypoint flight demo in CtrlAviary."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.utils.utils import sync

WAYPOINTS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 1.0),
    (0.6, 0.0, 1.0),
    (0.6, 0.6, 1.0),
    (0.0, 0.6, 1.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class DemoFlightResult:
    """Summary metrics returned by :func:`run_demo_flight`."""

    steps: int
    final_position: tuple[float, float, float]
    max_altitude: float


def run_demo_flight(
    gui: bool = True,
    duration_sec: float = 8.0,
    ctrl_freq: int = 48,
) -> DemoFlightResult:
    """Run a single-drone PID takeoff and square waypoint loop.

    PyBullet GUI windows must be created and stepped on the main thread
    (enforced by macOS Cocoa/OpenGL).
    """
    initial_xyzs = np.array([[0.0, 0.0, 0.1]], dtype=np.float64)
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=initial_xyzs,
        pyb_freq=240,
        ctrl_freq=ctrl_freq,
        gui=gui,
        user_debug_gui=False,
    )
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)

    steps = max(1, int(duration_sec * ctrl_freq))
    steps_per_waypoint = max(1, steps // len(WAYPOINTS))
    waypoints = np.array(WAYPOINTS, dtype=np.float64)

    max_altitude = float(initial_xyzs[0, 2])
    final_pos = initial_xyzs[0].copy()
    executed_steps = 0

    try:
        obs, _ = env.reset(seed=42)
        start_time = time.time()
        for i in range(steps):
            wp_idx = min(i // steps_per_waypoint, len(waypoints) - 1)
            target_pos = waypoints[wp_idx]
            rpm, _, _ = ctrl.computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[0],
                target_pos=target_pos,
            )
            action = np.expand_dims(rpm, axis=0)
            obs, _, terminated, truncated, _ = env.step(action)

            final_pos = obs[0, 0:3].copy()
            max_altitude = max(max_altitude, float(final_pos[2]))
            executed_steps = i + 1

            if gui:
                sync(i, start_time, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()

    return DemoFlightResult(
        steps=executed_steps,
        final_position=(float(final_pos[0]), float(final_pos[1]), float(final_pos[2])),
        max_altitude=max_altitude,
    )
