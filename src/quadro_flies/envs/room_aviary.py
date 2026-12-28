"""Indoor room obstacle environment built on gym-pybullet-drones."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned static rectangular obstacle in world coordinates (meters)."""

    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.75, 0.25, 0.20, 1.0)


@dataclass(frozen=True)
class RoomConfig:
    """Configuration for the bounded indoor room navigation task."""

    x_bounds: tuple[float, float] = (-2.5, 2.5)
    y_bounds: tuple[float, float] = (-2.5, 2.5)
    z_bounds: tuple[float, float] = (0.0, 2.5)
    start_xyz: tuple[float, float, float] = (-1.5, 0.0, 0.5)
    goal_xyz: tuple[float, float, float] = (1.5, 0.0, 1.0)
    goal_radius: float = 0.25
    episode_len_sec: float = 10.0
    obstacles: tuple[ObstacleBox, ...] = (
        ObstacleBox(position=(-0.3, 0.35, 1.0), half_extents=(0.15, 0.15, 1.0)),
        ObstacleBox(position=(0.5, -0.35, 1.0), half_extents=(0.15, 0.15, 1.0)),
    )


class RoomAviary(BaseRLAviary):
    """Single-drone indoor obstacle navigation environment using velocity control."""

    def __init__(
        self,
        drone_model: DroneModel = DroneModel.CF2X,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui: bool = False,
        record: bool = False,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.VEL,
        config: RoomConfig | None = None,
    ) -> None:
        self.config = config or RoomConfig()
        self.obstacle_ids: list[int] = []
        self.goal_marker_id: int | None = None
        self._goal_xyz = np.array(self.config.goal_xyz, dtype=np.float64)

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=np.array([self.config.start_xyz], dtype=np.float64),
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
        )

    def _addObstacles(self) -> None:
        """Spawn static room pillar obstacles and a non-colliding goal marker."""
        self.obstacle_ids = []
        for obstacle in self.config.obstacles:
            collision_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=obstacle.half_extents,
                physicsClientId=self.CLIENT,
            )
            visual_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=obstacle.half_extents,
                rgbaColor=obstacle.rgba,
                physicsClientId=self.CLIENT,
            )
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision_id,
                baseVisualShapeIndex=visual_id,
                basePosition=obstacle.position,
                physicsClientId=self.CLIENT,
            )
            self.obstacle_ids.append(body_id)

        goal_visual_id = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.config.goal_radius,
            rgbaColor=(0.15, 0.85, 0.30, 0.45),
            physicsClientId=self.CLIENT,
        )
        self.goal_marker_id = p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=goal_visual_id,
            basePosition=self.config.goal_xyz,
            physicsClientId=self.CLIENT,
        )

    def _distance_to_goal(self, pos: np.ndarray) -> float:
        return float(np.linalg.norm(self._goal_xyz - pos))

    def _is_out_of_bounds(self, pos: np.ndarray) -> bool:
        x_min, x_max = self.config.x_bounds
        y_min, y_max = self.config.y_bounds
        z_min, z_max = self.config.z_bounds
        return bool(
            pos[0] < x_min
            or pos[0] > x_max
            or pos[1] < y_min
            or pos[1] > y_max
            or pos[2] < z_min
            or pos[2] > z_max
        )

    def _has_collision(self) -> bool:
        drone_id = int(self.DRONE_IDS[0])
        for obs_id in self.obstacle_ids:
            contacts = p.getContactPoints(
                bodyA=drone_id,
                bodyB=obs_id,
                physicsClientId=self.CLIENT,
            )
            if contacts:
                return True
        return False

    def _computeReward(self) -> float:
        """Dense distance-to-goal shaping with terminal goal bonus and penalties."""
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        dist = self._distance_to_goal(pos)

        if self._has_collision() or self._is_out_of_bounds(pos):
            return -10.0
        if dist <= self.config.goal_radius:
            return 100.0
        return -dist

    def _computeTerminated(self) -> bool:
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        return (
            self._distance_to_goal(pos) <= self.config.goal_radius
            or self._has_collision()
            or self._is_out_of_bounds(pos)
        )

    def _computeTruncated(self) -> bool:
        return bool(self.step_counter / self.PYB_FREQ > self.config.episode_len_sec)

    def _computeInfo(self) -> dict[str, float | bool]:
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        dist = self._distance_to_goal(pos)
        return {
            "distance_to_goal": dist,
            "collided": self._has_collision(),
            "out_of_bounds": self._is_out_of_bounds(pos),
            "reached_goal": dist <= self.config.goal_radius,
        }
