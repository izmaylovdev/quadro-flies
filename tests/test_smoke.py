"""Fast headless smoke tests for quadro-flies."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadro_flies.envs.room_aviary import RoomAviary
from quadro_flies.sim.demo_flight import run_demo_flight
from quadro_flies.utils.device import select_device


def test_room_aviary_obstacles_spawned() -> None:
    env = RoomAviary(gui=False)
    try:
        assert len(env.obstacle_ids) == len(env.config.obstacles)
        assert env.goal_marker_id is not None
    finally:
        env.close()


def test_room_aviary_reset_and_step() -> None:
    env = RoomAviary(gui=False)
    try:
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert len(env.obstacle_ids) == len(env.config.obstacles)

        # Reset again to confirm obstacles are not duplicated across episodes.
        obs, info = env.reset(seed=1)
        assert len(env.obstacle_ids) == len(env.config.obstacles)
        expected_keys = {"distance_to_goal", "collided", "out_of_bounds", "reached_goal"}
        assert expected_keys.issubset(info.keys())

        action = np.array([[1.0, 0.0, 0.2, 0.5]], dtype=np.float32)
        for _ in range(30):
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.all(np.isfinite(obs))
            assert math.isfinite(float(reward))
            assert expected_keys.issubset(info.keys())
            if terminated or truncated:
                break
    finally:
        env.close()


def test_demo_flight_headless_takeoff() -> None:
    result = run_demo_flight(gui=False, duration_sec=2.0)
    assert result.steps > 0
    assert result.max_altitude > 0.4
    assert all(math.isfinite(coord) for coord in result.final_position)


def test_select_device_and_rl_imports() -> None:
    assert select_device("cpu") == "cpu"
    assert select_device("auto") in {"cuda", "mps", "cpu"}
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("tpu")

    import stable_baselines3
    import tensorboard
    import torch

    assert torch.__version__
    assert stable_baselines3.__version__
    assert tensorboard.__version__
