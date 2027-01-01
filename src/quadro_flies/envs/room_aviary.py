"""Indoor room obstacle environment built on gym-pybullet-drones."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType
from PIL import Image

from quadro_flies.envs.textures import (
    RoomTexturePaths,
    generate_aruco_board_texture,
    write_room_textures,
)


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned static rectangular obstacle in world coordinates (meters)."""

    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.75, 0.25, 0.20, 1.0)


@dataclass(frozen=True)
class ArucoMarkerSpec:
    """Visual ArUco marker signboard spawned in the room for Search & Find missions."""

    marker_id: int
    position: tuple[float, float, float]
    yaw_deg: float = 0.0
    size_m: float = 0.42
    thickness_m: float = 0.03
    label: str = ""
    flip_horizontal: bool = False


@dataclass(frozen=True)
class DynamicObstacleSpec:
    """Kinematic moving obstacle patrolling along waypoints in ping-pong order."""

    name: str
    waypoints: tuple[tuple[float, float, float], ...]
    half_extents: tuple[float, float, float] = (0.14, 0.14, 0.80)
    speed_m_s: float = 0.38
    rgba: tuple[float, float, float, float] = (0.85, 0.30, 0.78, 1.0)
    start_phase: float = 0.0


def _eval_dynamic_position(
    spec: DynamicObstacleSpec,
    elapsed_sec: float,
) -> tuple[float, float, float]:
    """Compute world position for a ping-pong piecewise-linear moving obstacle."""
    pts = spec.waypoints
    if not pts:
        return (0.0, 0.0, 0.0)
    if len(pts) == 1 or spec.speed_m_s <= 0.0:
        return (float(pts[0][0]), float(pts[0][1]), float(pts[0][2]))

    seg_lens: list[float] = []
    total_len = 0.0
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        d = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
        seg_lens.append(d)
        total_len += d
    if total_len <= 1e-6:
        return (float(pts[0][0]), float(pts[0][1]), float(pts[0][2]))

    cycle = 2.0 * total_len
    s = (float(spec.start_phase) * cycle + float(elapsed_sec) * float(spec.speed_m_s)) % cycle
    if s > total_len:
        s = cycle - s

    acc = 0.0
    for i, seg_d in enumerate(seg_lens):
        if s <= acc + seg_d or i == len(seg_lens) - 1:
            t = 0.0 if seg_d <= 1e-6 else max(0.0, min(1.0, (s - acc) / seg_d))
            p0 = pts[i]
            p1 = pts[i + 1]
            return (
                float(p0[0] + t * (p1[0] - p0[0])),
                float(p0[1] + t * (p1[1] - p0[1])),
                float(p0[2] + t * (p1[2] - p0[2])),
            )
        acc += seg_d
    return (float(pts[-1][0]), float(pts[-1][1]), float(pts[-1][2]))


@dataclass(frozen=True)
class RoomConfig:
    """Configuration for the bounded indoor room navigation task."""

    x_bounds: tuple[float, float] = (-2.5, 2.5)
    y_bounds: tuple[float, float] = (-2.5, 2.5)
    z_bounds: tuple[float, float] = (0.0, 2.5)
    start_xyz: tuple[float, float, float] = (-1.5, 0.0, 0.5)
    start_yaw_rad: float = 0.0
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
    aruco_markers: tuple[ArucoMarkerSpec, ...] = ()
    dynamic_obstacles: tuple[DynamicObstacleSpec, ...] = ()


def _write_signboard_obj(path: Path, half_thickness: float, half_size: float) -> Path:
    """Write a double-sided vertical signboard OBJ with exact [0, 1]^2 UVs."""
    ht = float(half_thickness)
    hs = float(half_size)
    obj_txt = (
        f"v  {ht} -{hs} -{hs}\n"
        f"v  {ht}  {hs} -{hs}\n"
        f"v  {ht}  {hs}  {hs}\n"
        f"v  {ht} -{hs}  {hs}\n"
        f"v -{ht}  {hs} -{hs}\n"
        f"v -{ht} -{hs} -{hs}\n"
        f"v -{ht} -{hs}  {hs}\n"
        f"v -{ht}  {hs}  {hs}\n"
        "vt 0.0 0.0\n"
        "vt 1.0 0.0\n"
        "vt 1.0 1.0\n"
        "vt 0.0 1.0\n"
        "vn  1.0 0.0 0.0\n"
        "vn -1.0 0.0 0.0\n"
        "f 1/1/1 2/2/1 3/3/1\n"
        "f 1/1/1 3/3/1 4/4/1\n"
        "f 5/1/2 6/2/2 7/3/2\n"
        "f 5/1/2 7/3/2 8/4/2\n"
    )
    path.write_text(obj_txt, encoding="utf-8")
    return path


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
        self.dynamic_obstacle_ids: list[int] = []
        self._dyn_elapsed_sec: float = 0.0
        self._dyn_positions: list[tuple[float, float, float]] = []
        self.wall_ids: list[int] = []
        self.home_pad_ids: list[int] = []
        self.aruco_marker_ids: list[int] = []
        self.goal_marker_id: int | None = None
        self._goal_xyz = np.array(self.config.goal_xyz, dtype=np.float64)
        self._target_yaw: float = float(self.config.start_yaw_rad)

        # Generate textures BEFORE super().__init__(), which triggers _addObstacles().
        self._tex_dir: tempfile.TemporaryDirectory[str] | None = None
        self._tex_paths: RoomTexturePaths | None = None
        self._aruco_tex_paths: list[Path] = []
        self._aruco_obj_paths: list[Path] = []
        if self.config.enable_textures or self.config.aruco_markers:
            self._tex_dir = tempfile.TemporaryDirectory(prefix="quadro_flies_tex_")
        if self.config.enable_textures and self._tex_dir is not None:
            self._tex_paths = write_room_textures(
                Path(self._tex_dir.name),
                num_obstacles=max(1, len(self.config.obstacles)),
            )
        if self.config.aruco_markers and self._tex_dir is not None:
            for idx, spec in enumerate(self.config.aruco_markers):
                aruco_path = Path(self._tex_dir.name) / f"aruco_{idx}_{spec.marker_id}.png"
                aruco_rgb = generate_aruco_board_texture(
                    marker_id=spec.marker_id,
                    size=256,
                    flip_horizontal=spec.flip_horizontal,
                )
                Image.fromarray(aruco_rgb).save(aruco_path)
                self._aruco_tex_paths.append(aruco_path)
                obj_path = Path(self._tex_dir.name) / f"aruco_{idx}.obj"
                _write_signboard_obj(
                    obj_path,
                    half_thickness=float(spec.thickness_m) * 0.5,
                    half_size=float(spec.size_m) * 0.5,
                )
                self._aruco_obj_paths.append(obj_path)

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=np.array([self.config.start_xyz], dtype=np.float64),
            initial_rpys=np.array([[0.0, 0.0, float(self.config.start_yaw_rad)]], dtype=np.float64),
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

    def get_dynamic_obstacle_positions(self) -> list[tuple[str, tuple[float, float, float]]]:
        """Return ``(name, (x, y, z))`` for all kinematic moving obstacles."""
        return [
            (spec.name, self._dyn_positions[i])
            for i, spec in enumerate(self.config.dynamic_obstacles)
            if i < len(self._dyn_positions)
        ]

    def read_proximity_ring(
        self,
        max_range_m: float = 2.0,
    ) -> tuple[float, float, float, float]:
        """Simulate a 4-way Multi-Ranger ToF ring: ``(front, left, back, right)`` meters."""
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        _, _, yaw = p.getEulerFromQuaternion(state[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        start_r = 0.10
        end_r = max(start_r + 0.05, float(max_range_m))
        # Body axes: +X front, +Y left, -X back, -Y right.
        dirs_body = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
        ray_from: list[list[float]] = []
        ray_to: list[list[float]] = []
        for dx_b, dy_b in dirs_body:
            wx = cy * dx_b - sy * dy_b
            wy = sy * dx_b + cy * dy_b
            ray_from.append(
                [float(pos[0]) + start_r * wx, float(pos[1]) + start_r * wy, float(pos[2])]
            )
            ray_to.append(
                [float(pos[0]) + end_r * wx, float(pos[1]) + end_r * wy, float(pos[2])]
            )
        results = p.rayTestBatch(ray_from, ray_to, physicsClientId=self.CLIENT)
        dists: list[float] = []
        span = end_r - start_r
        for res in results:
            hit_uid = int(res[0])
            frac = float(res[2])
            if hit_uid >= 0 and 0.0 <= frac <= 1.0:
                dists.append(start_r + frac * span)
            else:
                dists.append(float(end_r))
        return (dists[0], dists[1], dists[2], dists[3])

    def step(self, action: np.ndarray):
        """Advance dynamic obstacles along their patrol paths before physics step."""
        if self.dynamic_obstacle_ids:
            self._dyn_elapsed_sec += float(self.CTRL_TIMESTEP)
            for idx, (spec, body_id) in enumerate(
                zip(self.config.dynamic_obstacles, self.dynamic_obstacle_ids, strict=False)
            ):
                pos = _eval_dynamic_position(spec, self._dyn_elapsed_sec)
                self._dyn_positions[idx] = pos
                p.resetBasePositionAndOrientation(
                    body_id,
                    pos,
                    (0.0, 0.0, 0.0, 1.0),
                    physicsClientId=self.CLIENT,
                )
        return super().step(action)

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        self._target_yaw = 0.0
        self._dyn_elapsed_sec = 0.0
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
        self.dynamic_obstacle_ids = []
        self._dyn_elapsed_sec = 0.0
        self._dyn_positions = []
        self.wall_ids = []
        self.home_pad_ids = []
        self.aruco_marker_ids = []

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

        for spec in self.config.dynamic_obstacles:
            init_pos = _eval_dynamic_position(spec, 0.0)
            col_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=spec.half_extents,
                physicsClientId=self.CLIENT,
            )
            vis_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=spec.half_extents,
                rgbaColor=spec.rgba,
                physicsClientId=self.CLIENT,
            )
            dyn_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=init_pos,
                physicsClientId=self.CLIENT,
            )
            self.dynamic_obstacle_ids.append(dyn_id)
            self._dyn_positions.append(init_pos)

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

        # Spawn optional visual ArUco marker signboards (double-sided mesh, non-colliding).
        for idx, spec in enumerate(self.config.aruco_markers):
            if idx >= len(self._aruco_obj_paths):
                continue
            vis_id = p.createVisualShape(
                p.GEOM_MESH,
                fileName=str(self._aruco_obj_paths[idx]),
                rgbaColor=(1.0, 1.0, 1.0, 1.0),
                physicsClientId=self.CLIENT,
            )
            orn = p.getQuaternionFromEuler([0.0, 0.0, math.radians(float(spec.yaw_deg))])
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis_id,
                basePosition=spec.position,
                baseOrientation=orn,
                physicsClientId=self.CLIENT,
            )
            if idx < len(self._aruco_tex_paths):
                tex_id = p.loadTexture(str(self._aruco_tex_paths[idx]), physicsClientId=self.CLIENT)
                p.changeVisualShape(
                    body_id,
                    -1,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    textureUniqueId=tex_id,
                    physicsClientId=self.CLIENT,
                )
            self.aruco_marker_ids.append(body_id)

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
        for body_id in (*self.obstacle_ids, *self.dynamic_obstacle_ids, *self.wall_ids):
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
