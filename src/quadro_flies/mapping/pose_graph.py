"""Pure-NumPy 2D SE(2) pose-graph optimizer for loop-closure SLAM (zero ML).

Implements textbook Gauss-Newton / Levenberg-Marquardt optimization over
SE(2) poses ``(x, y, yaw)`` with analytical Jacobians and Huber IRLS robust
weighting on loop-closure edges (Grisetti et al., 2010).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap_angle(rad: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi]``."""
    return math.atan2(math.sin(rad), math.cos(rad))


@dataclass(frozen=True)
class Pose2D:
    """Planar SE(2) pose in meters and radians."""

    x: float
    y: float
    yaw: float


def se2_compose(a: Pose2D, b: Pose2D) -> Pose2D:
    """Compose two SE(2) transforms ``a ⊕ b``."""
    c = math.cos(a.yaw)
    s = math.sin(a.yaw)
    return Pose2D(
        x=a.x + c * b.x - s * b.y,
        y=a.y + s * b.x + c * b.y,
        yaw=wrap_angle(a.yaw + b.yaw),
    )


def se2_inverse(a: Pose2D) -> Pose2D:
    """Invert an SE(2) transform ``a^{-1}``."""
    c = math.cos(a.yaw)
    s = math.sin(a.yaw)
    return Pose2D(
        x=-(c * a.x + s * a.y),
        y=s * a.x - c * a.y,
        yaw=wrap_angle(-a.yaw),
    )


def se2_between(a: Pose2D, b: Pose2D) -> Pose2D:
    """Return relative transform ``a^{-1} ⊕ b`` expressing ``b`` in frame ``a``."""
    c = math.cos(a.yaw)
    s = math.sin(a.yaw)
    dx = b.x - a.x
    dy = b.y - a.y
    return Pose2D(
        x=c * dx + s * dy,
        y=-s * dx + c * dy,
        yaw=wrap_angle(b.yaw - a.yaw),
    )


@dataclass(frozen=True)
class PoseGraphEdge:
    """Relative SE(2) constraint between two pose-graph nodes."""

    from_id: int
    to_id: int
    measurement: Pose2D
    info_diag: tuple[float, float, float]
    is_loop: bool = False


@dataclass(frozen=True)
class PoseGraphOptimizationResult:
    """Summary of a pose-graph Gauss-Newton optimization run."""

    iterations: int
    initial_cost: float
    final_cost: float
    converged: bool


class PoseGraph2D:
    """2D SE(2) pose graph solved with damped Gauss-Newton and Huber IRLS."""

    def __init__(self) -> None:
        self.nodes: list[Pose2D] = []
        self.edges: list[PoseGraphEdge] = []

    def reset(self) -> None:
        """Remove all nodes and edges."""
        self.nodes.clear()
        self.edges.clear()

    def add_node(self, pose: Pose2D) -> int:
        """Append a node and return its integer ID."""
        node_id = len(self.nodes)
        self.nodes.append(Pose2D(float(pose.x), float(pose.y), wrap_angle(float(pose.yaw))))
        return node_id

    def add_odometry_edge(
        self,
        from_id: int,
        to_id: int,
        measurement: Pose2D,
        info_diag: tuple[float, float, float] = (25.0, 25.0, 40.0),
    ) -> None:
        """Add a sequential odometry constraint between consecutive keyframes."""
        self.edges.append(
            PoseGraphEdge(
                from_id=from_id,
                to_id=to_id,
                measurement=measurement,
                info_diag=info_diag,
                is_loop=False,
            )
        )

    def add_loop_edge(
        self,
        from_id: int,
        to_id: int,
        measurement: Pose2D,
        info_diag: tuple[float, float, float] = (60.0, 60.0, 90.0),
    ) -> None:
        """Add a loop-closure constraint (protected by Huber IRLS)."""
        self.edges.append(
            PoseGraphEdge(
                from_id=from_id,
                to_id=to_id,
                measurement=measurement,
                info_diag=info_diag,
                is_loop=True,
            )
        )

    @staticmethod
    def edge_error_and_jacobians(
        pose_i: Pose2D,
        pose_j: Pose2D,
        meas: Pose2D,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute residual ``e`` and analytical Jacobians ``(A_ij, B_ij)``.

        Error is defined as ``e = se2_between(pose_i, pose_j) - meas`` with
        wrapped angle difference.
        """
        c_i = math.cos(pose_i.yaw)
        s_i = math.sin(pose_i.yaw)
        dpx = pose_j.x - pose_i.x
        dpy = pose_j.y - pose_i.y

        err_x = c_i * dpx + s_i * dpy - meas.x
        err_y = -s_i * dpx + c_i * dpy - meas.y
        err_yaw = wrap_angle(wrap_angle(pose_j.yaw - pose_i.yaw) - meas.yaw)
        e = np.array([err_x, err_y, err_yaw], dtype=np.float64)

        a_ij = np.array(
            [
                [-c_i, -s_i, -s_i * dpx + c_i * dpy],
                [s_i, -c_i, -c_i * dpx - s_i * dpy],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        b_ij = np.array(
            [
                [c_i, s_i, 0.0],
                [-s_i, c_i, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return e, a_ij, b_ij

    def _compute_cost(self, huber_delta: float) -> float:
        total = 0.0
        for edge in self.edges:
            e, _, _ = self.edge_error_and_jacobians(
                self.nodes[edge.from_id],
                self.nodes[edge.to_id],
                edge.measurement,
            )
            omega = np.diag(edge.info_diag)
            quad = float(e.T @ omega @ e)
            if edge.is_loop:
                r = math.sqrt(max(0.0, quad))
                if r > huber_delta:
                    total += 2.0 * huber_delta * r - huber_delta * huber_delta
                else:
                    total += quad
            else:
                total += quad
        return 0.5 * total

    def optimize(
        self,
        max_iterations: int = 15,
        damping: float = 1e-3,
        huber_delta: float = 0.35,
        tol: float = 1e-5,
    ) -> PoseGraphOptimizationResult:
        """Optimize all node poses in place while keeping node 0 anchored."""
        n = len(self.nodes)
        if n <= 1 or not self.edges:
            return PoseGraphOptimizationResult(
                iterations=0,
                initial_cost=0.0,
                final_cost=0.0,
                converged=True,
            )

        initial_cost = self._compute_cost(huber_delta=huber_delta)
        converged = False
        iters_done = 0

        for it in range(1, max_iterations + 1):
            iters_done = it
            dim = 3 * n
            h_mat = np.zeros((dim, dim), dtype=np.float64)
            b_vec = np.zeros(dim, dtype=np.float64)

            # Anchor node 0 firmly so the gauge freedom is fixed.
            h_mat[0:3, 0:3] += 1e6 * np.eye(3, dtype=np.float64)

            for edge in self.edges:
                i = edge.from_id
                j = edge.to_id
                e, a_ij, b_ij = self.edge_error_and_jacobians(
                    self.nodes[i],
                    self.nodes[j],
                    edge.measurement,
                )
                omega = np.diag(edge.info_diag)
                weight = 1.0
                if edge.is_loop:
                    r = math.sqrt(max(0.0, float(e.T @ omega @ e)))
                    if r > huber_delta and r > 1e-12:
                        weight = huber_delta / r

                w_omega = weight * omega
                si = slice(3 * i, 3 * i + 3)
                sj = slice(3 * j, 3 * j + 3)

                at_w = a_ij.T @ w_omega
                bt_w = b_ij.T @ w_omega
                h_mat[si, si] += at_w @ a_ij
                h_mat[si, sj] += at_w @ b_ij
                h_mat[sj, si] += bt_w @ a_ij
                h_mat[sj, sj] += bt_w @ b_ij
                b_vec[si] += at_w @ e
                b_vec[sj] += bt_w @ e

            h_mat += damping * np.eye(dim, dtype=np.float64)
            try:
                dx = np.linalg.solve(h_mat, -b_vec)
            except np.linalg.LinAlgError:
                break

            for idx in range(n):
                p_old = self.nodes[idx]
                self.nodes[idx] = Pose2D(
                    x=p_old.x + float(dx[3 * idx]),
                    y=p_old.y + float(dx[3 * idx + 1]),
                    yaw=wrap_angle(p_old.yaw + float(dx[3 * idx + 2])),
                )

            if float(np.linalg.norm(dx)) < tol:
                converged = True
                break

        final_cost = self._compute_cost(huber_delta=huber_delta)
        return PoseGraphOptimizationResult(
            iterations=iters_done,
            initial_cost=initial_cost,
            final_cost=final_cost,
            converged=converged or final_cost <= initial_cost,
        )
