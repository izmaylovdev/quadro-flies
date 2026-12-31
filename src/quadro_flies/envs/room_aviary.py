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
    terminate_on_goal: bool = True
    episode_len_sec: float = 10.0
    include_walls: bool = True
    wall_thickness: float = 0.08
    enable_textures: bool = True
    hold_yaw: bool = True
    show_home_pad: bool = False
    home_pad_radius: float = 0.30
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
        self.home_pad_ids: list[int] = []
        self.goal_marker_id: int | None = None
        self._goal_xyz = np.array(self.config.goal_xyz, dtype=np.float64)
        self._target_yaw: float = 0.0

        # Generate textures BEFORE super().__init__(), which triggers _addObstacles().
        self._tex_dir: tempfile.TemporaryDirectory[str] | None = None
        self._tex_paths: RoomTexturePaths | None = None
        if self.config.enable_textures:
            self._tex_dir = tempfile.TemporaryDirectory(prefix="quadro_flies_tex_")
            self._tex_paths = write_room_textures(
                Path(self._tex_dir.name),
                num_obstacles=max(1, len(self.config.obstacles)),
            )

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

    def set_target_yaw(self, yaw_rad: float) -> None:
        """Set the desired heading (radians) used by ``ActionType.VEL`` heading hold."""
        self._target_yaw = float(yaw_rad)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        self._target_yaw = 0.0
        obs, info = super().reset(seed=seed, options=options)
        self._target_yaw = float(self.INIT_RPYS[0, 2])
        return obs, info

    def _preprocessAction(self, action: np.ndarray) -> np.ndarray:
        """Hold ``self._target_yaw`` during velocity control instead of drifting."""
        if self.ACT_TYPE != ActionType.VEL or not self.config.hold_yaw:
            return super()._preprocessAction(action)
        self.action_buffer.append(np.array(action))
        rpm = np.zeros((self.NUM_DRONES, 4))
        for k in range(action.shape[0]):
            target = action[k, :]
            state = self._getDroneStateVector(k)
            norm = float(np.linalg.norm(target[0:3]))
            v_unit_vector = (target[0:3] / norm) if norm != 0.0 else np.zeros(3)
            temp, _, _ = self.ctrl[k].computeControl(
                control_timestep=self.CTRL_TIMESTEP,
                cur_pos=state[0:3],
                cur_quat=state[3:7],
                cur_vel=state[10:13],
                cur_ang_vel=state[13:16],
                target_pos=state[0:3],
                target_rpy=np.array([0.0, 0.0, self._target_yaw]),
                target_vel=self.SPEED_LIMIT * np.abs(target[3]) * v_unit_vector,
            )
            rpm[k, :] = temp
        return rpm

    def _addObstacles(self) -> None:
        """Spawn static obstacles, perimeter walls, textures, and goal marker."""
        self.obstacle_ids = []
        self.wall_ids = []
        self.home_pad_ids = []

        # Reload texture IDs on every reset because BaseAviary.reset() calls
        # p.resetSimulation(), which invalidates previously loaded texture IDs.
        wall_tex_ids: list[int] = []
        obstacle_tex_ids: list[int] = []
        floor_tex_id: int | None = None
        if self.config.enable_textures and self._tex_paths is not None:
            wall_files = self._tex_paths.walls or (self._tex_paths.wall,)
            obstacle_files = self._tex_paths.obstacles or (self._tex_paths.obstacle,)
            wall_tex_ids = [
                p.loadTexture(str(wp), physicsClientId=self.CLIENT) for wp in wall_files
            ]
            obstacle_tex_ids = [
                p.loadTexture(str(op), physicsClientId=self.CLIENT) for op in obstacle_files
            ]
            floor_tex_id = p.loadTexture(str(self._tex_paths.floor), physicsClientId=self.CLIENT)
            if hasattr(self, "PLANE_ID"):
                p.changeVisualShape(
                    self.PLANE_ID,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=floor_tex_id,
                    physicsClientId=self.CLIENT,
                )

        for idx, obstacle in enumerate(self.config.obstacles):
            collision_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=obstacle.half_extents,
                physicsClientId=self.CLIENT,
            )
            obs_tex_id = obstacle_tex_ids[idx % len(obstacle_tex_ids)] if obstacle_tex_ids else None
            rgba = (1.0, 1.0, 1.0, 1.0) if obs_tex_id is not None else obstacle.rgba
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
            if obs_tex_id is not None:
                p.changeVisualShape(
                    body_id,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=obs_tex_id,
                    physicsClientId=self.CLIENT,
                )
            self.obstacle_ids.append(body_id)

        if self.config.include_walls:
            self._spawn_walls(wall_tex_ids=wall_tex_ids)

        if self.config.show_home_pad:
            sx = float(self.config.start_xyz[0])
            sy = float(self.config.start_xyz[1])
            outer_r = float(self.config.home_pad_radius)
            inner_r = max(0.08, outer_r * 0.40)
            outer_vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=outer_r,
                length=0.012,
                rgbaColor=(0.15, 0.72, 0.92, 0.85),
                physicsClientId=self.CLIENT,
            )
            outer_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=outer_vis,
                basePosition=(sx, sy, 0.006),
                physicsClientId=self.CLIENT,
            )
            inner_vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=inner_r,
                length=0.016,
                rgbaColor=(0.95, 0.95, 0.95, 0.95),
                physicsClientId=self.CLIENT,
            )
            inner_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=inner_vis,
                basePosition=(sx, sy, 0.008),
                physicsClientId=self.CLIENT,
            )
            self.home_pad_ids.extend([outer_id, inner_id])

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

    def _spawn_walls(self, wall_tex_ids: list[int] | None) -> None:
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
        has_tex = bool(wall_tex_ids)
        rgba = (1.0, 1.0, 1.0, 1.0) if has_tex else (0.78, 0.80, 0.84, 1.0)
        for idx, (pos, half_extents) in enumerate(wall_specs):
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
            if wall_tex_ids:
                tex_id = wall_tex_ids[idx % len(wall_tex_ids)]
                p.changeVisualShape(
                    body_id,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=tex_id,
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
            (
                self.config.terminate_on_goal
                and self._distance_to_goal(pos) <= self.config.goal_radius
            )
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
