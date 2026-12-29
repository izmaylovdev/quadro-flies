"""Indoor room obstacle environment built on gym-pybullet-drones."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType

from quadro_flies.envs.textures import RoomTexturePaths, write_room_textures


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
    include_walls: bool = True
    wall_thickness: float = 0.08
    enable_textures: bool = True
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
        self.wall_ids: list[int] = []
        self.goal_marker_id: int | None = None
        self._goal_xyz = np.array(self.config.goal_xyz, dtype=np.float64)

        # Generate textures BEFORE super().__init__(), which triggers _addObstacles().
        self._tex_dir: tempfile.TemporaryDirectory[str] | None = None
        self._tex_paths: RoomTexturePaths | None = None
        if self.config.enable_textures:
            self._tex_dir = tempfile.TemporaryDirectory(prefix="quadro_flies_tex_")
            self._tex_paths = write_room_textures(Path(self._tex_dir.name))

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
        """Spawn static obstacles, perimeter walls, textures, and goal marker."""
        self.obstacle_ids = []
        self.wall_ids = []

        # Reload texture IDs on every reset because BaseAviary.reset() calls
        # p.resetSimulation(), which invalidates previously loaded texture IDs.
        wall_tex_id: int | None = None
        obstacle_tex_id: int | None = None
        floor_tex_id: int | None = None
        if self.config.enable_textures and self._tex_paths is not None:
            wall_tex_id = p.loadTexture(str(self._tex_paths.wall), physicsClientId=self.CLIENT)
            obstacle_tex_id = p.loadTexture(
                str(self._tex_paths.obstacle), physicsClientId=self.CLIENT
            )
            floor_tex_id = p.loadTexture(str(self._tex_paths.floor), physicsClientId=self.CLIENT)
            if hasattr(self, "PLANE_ID"):
                p.changeVisualShape(
                    self.PLANE_ID,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=floor_tex_id,
                    physicsClientId=self.CLIENT,
                )

        for obstacle in self.config.obstacles:
            collision_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=obstacle.half_extents,
                physicsClientId=self.CLIENT,
            )
            rgba = (1.0, 1.0, 1.0, 1.0) if obstacle_tex_id is not None else obstacle.rgba
            visual_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=obstacle.half_extents,
                rgbaColor=rgba,
                physicsClientId=self.CLIENT,
            )
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision_id,
                baseVisualShapeIndex=visual_id,
                basePosition=obstacle.position,
                physicsClientId=self.CLIENT,
            )
            if obstacle_tex_id is not None:
                p.changeVisualShape(
                    body_id,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=obstacle_tex_id,
                    physicsClientId=self.CLIENT,
                )
            self.obstacle_ids.append(body_id)

        if self.config.include_walls:
            self._spawn_walls(wall_tex_id=wall_tex_id)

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

    def _spawn_walls(self, wall_tex_id: int | None) -> None:
        """Spawn 4 perimeter walls whose inner faces align with room bounds."""
        x_min, x_max = self.config.x_bounds
        y_min, y_max = self.config.y_bounds
        z_min, z_max = self.config.z_bounds
        t = self.config.wall_thickness
        half_t = t / 2.0

        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        cz = 0.5 * (z_min + z_max)
        half_x = 0.5 * (x_max - x_min)
        half_y = 0.5 * (y_max - y_min)
        half_z = 0.5 * (z_max - z_min)

        wall_specs = (
            ((x_max + half_t, cy, cz), (half_t, half_y + t, half_z)),  # +X wall
            ((x_min - half_t, cy, cz), (half_t, half_y + t, half_z)),  # -X wall
            ((cx, y_max + half_t, cz), (half_x, half_t, half_z)),      # +Y wall
            ((cx, y_min - half_t, cz), (half_x, half_t, half_z)),      # -Y wall
        )
        rgba = (1.0, 1.0, 1.0, 1.0) if wall_tex_id is not None else (0.78, 0.80, 0.84, 1.0)
        for pos, half_extents in wall_specs:
            col_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                physicsClientId=self.CLIENT,
            )
            vis_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=rgba,
                physicsClientId=self.CLIENT,
            )
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=pos,
                physicsClientId=self.CLIENT,
            )
            if wall_tex_id is not None:
                p.changeVisualShape(
                    body_id,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=wall_tex_id,
                    physicsClientId=self.CLIENT,
                )
            self.wall_ids.append(body_id)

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
        for body_id in (*self.obstacle_ids, *self.wall_ids):
            contacts = p.getContactPoints(
                bodyA=drone_id,
                bodyB=body_id,
                physicsClientId=self.CLIENT,
            )
            if contacts:
                return True
        return False

    def close(self) -> None:
        """Disconnect PyBullet and remove temporary texture files."""
        super().close()
        if self._tex_dir is not None:
            self._tex_dir.cleanup()
            self._tex_dir = None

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
