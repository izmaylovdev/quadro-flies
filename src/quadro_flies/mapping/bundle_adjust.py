"""Sparse bundle adjustment: refine camera poses and 3D points together (zero ML)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

_MIN_DEPTH = 1e-4
# Cost per observation, in px^2, of a large change in focal length.
_FOCAL_PRIOR = 1.0


def hat(v: np.ndarray) -> np.ndarray:
    """Return the ``(N, 3, 3)`` cross-product matrices of ``(N, 3)`` vectors."""
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -v[:, 2], v[:, 1]
    out[:, 1, 0], out[:, 1, 2] = v[:, 2], -v[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -v[:, 1], v[:, 0]
    return out


def apply_twist(poses: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """Left-multiply ``(N, 4, 4)`` poses by small ``(N, 6)`` motions (translation, rotation)."""
    w = twist[:, 3:]
    theta = np.linalg.norm(w, axis=1)
    safe = np.maximum(theta, 1e-12)
    a = np.where(theta < 1e-8, 1.0, np.sin(safe) / safe)[:, None, None]
    b = np.where(theta < 1e-8, 0.5, (1.0 - np.cos(safe)) / safe**2)[:, None, None]
    k = hat(w)
    rot = np.eye(3) + a * k + b * (k @ k)
    out = poses.copy()
    out[:, :3, :3] = rot @ poses[:, :3, :3]
    out[:, :3, 3] = np.einsum("nij,nj->ni", rot, poses[:, :3, 3]) + twist[:, :3]
    return out


def project(points_cam: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Project ``(N, 3)`` camera-frame points to pixels."""
    z = np.maximum(points_cam[:, 2], _MIN_DEPTH)
    return np.column_stack(
        [k[0, 0] * points_cam[:, 0] / z + k[0, 2], k[1, 1] * points_cam[:, 1] / z + k[1, 2]]
    )


def _projection_jacobian(points_cam: np.ndarray, k: np.ndarray) -> np.ndarray:
    z = np.maximum(points_cam[:, 2], _MIN_DEPTH)
    jac = np.zeros((len(points_cam), 2, 3))
    jac[:, 0, 0] = k[0, 0] / z
    jac[:, 0, 2] = -k[0, 0] * points_cam[:, 0] / z**2
    jac[:, 1, 1] = k[1, 1] / z
    jac[:, 1, 2] = -k[1, 1] * points_cam[:, 1] / z**2
    return jac


def refine_pose(
    pose: np.ndarray,
    points: np.ndarray,
    uv: np.ndarray,
    k: np.ndarray,
    inlier_px: float = 3.0,
    rounds: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine one world-to-camera pose and return it with the inlier mask."""
    pose = pose.copy()
    gate = inlier_px * 8.0  # starts loose, because the first pose is only a prediction
    for _ in range(rounds):
        for _ in range(3):
            cam = points @ pose[:3, :3].T + pose[:3, 3]
            res = project(cam, k) - uv
            err = np.linalg.norm(res, axis=1)
            weight = np.where(err < inlier_px, 1.0, inlier_px / np.maximum(err, 1e-9))
            weight[(err > gate) | (cam[:, 2] < _MIN_DEPTH)] = 0.0
            if np.count_nonzero(weight) < 6:
                return pose, np.zeros(len(points), dtype=bool)
            jp = _projection_jacobian(cam, k)
            jac = np.concatenate([jp, -jp @ hat(cam)], axis=2)
            wj = jac * weight[:, None, None]
            h = np.einsum("nki,nkj->ij", wj, jac)
            g = np.einsum("nki,nk->i", wj, res)
            h[np.diag_indices(6)] *= 1.0 + 1e-6
            h[np.diag_indices(6)] += 1e-9
            pose = apply_twist(pose[None], -np.linalg.solve(h, g)[None])[0]
        gate = max(inlier_px, gate / 2.0)
    cam = points @ pose[:3, :3].T + pose[:3, 3]
    err = np.linalg.norm(project(cam, k) - uv, axis=1)
    return pose, (err < inlier_px) & (cam[:, 2] > _MIN_DEPTH)


@dataclass(frozen=True)
class BundleResult:
    """Refined geometry and the final error of every observation."""

    poses: np.ndarray       # (C, 4, 4) world-to-camera
    points: np.ndarray      # (P, 3)
    intrinsics: np.ndarray  # (3, 3)
    errors_px: np.ndarray   # (N,)


def bundle_adjust(
    poses: np.ndarray,
    points: np.ndarray,
    cam_idx: np.ndarray,
    pt_idx: np.ndarray,
    uv: np.ndarray,
    intrinsics: np.ndarray,
    fixed: np.ndarray,
    iterations: int = 8,
    huber_px: float = 1.5,
    refine_focal: bool = False,
    focal_guess: float | None = None,
) -> BundleResult:
    """Minimise reprojection error with Levenberg-Marquardt and a Schur complement.

    ``uv`` and ``intrinsics`` put the centre of the first pixel at ``(0, 0)``. Cameras
    marked in ``fixed`` don't move. ``refine_focal`` also solves one shared focal length, held
    near ``focal_guess`` (default: the one in ``intrinsics``) unless the views clearly disagree.
    """
    poses, points, k = poses.copy(), points.copy(), intrinsics.copy()
    free = np.flatnonzero(~fixed)
    slot = np.full(len(poses), -1)
    slot[free] = np.arange(len(free))
    n_obs, n_pts = len(uv), len(points)
    n_cam = 6 * len(free) + int(refine_focal)
    focal0 = k[0, 0] if focal_guess is None else focal_guess
    # Grows with the data, or small lens errors in many observations would outvote it.
    prior = _FOCAL_PRIOR * n_obs

    def evaluate(ps: np.ndarray, xs: np.ndarray, km: np.ndarray):
        cam = np.einsum("nij,nj->ni", ps[cam_idx, :3, :3], xs[pt_idx]) + ps[cam_idx, :3, 3]
        res = project(cam, km) - uv
        err = np.linalg.norm(res, axis=1)
        cost = np.where(err < huber_px, 0.5 * err**2, huber_px * (err - 0.5 * huber_px))
        # A point behind a camera must never look like an improvement.
        total = float(cost.sum() + 1e4 * np.count_nonzero(cam[:, 2] < _MIN_DEPTH))
        if refine_focal:
            total += 0.5 * prior * np.log(km[0, 0] / focal0) ** 2
        return cam, res, err, total

    cam, res, err, cost = evaluate(poses, points, k)
    damping = 1e-4
    rows = np.arange(2 * n_obs).reshape(n_obs, 2)
    moving = slot[cam_idx] >= 0
    for _ in range(iterations):
        weight = np.sqrt(np.where(err < huber_px, 1.0, huber_px / np.maximum(err, 1e-9)))
        jp = _projection_jacobian(cam, k) * weight[:, None, None]
        rw = res * weight[:, None]
        j_pt = jp @ poses[cam_idx, :3, :3]
        j_cam = np.concatenate([jp, -jp @ hat(cam)], axis=2)[moving]

        r_idx = np.broadcast_to(rows[moving][:, :, None], j_cam.shape)
        c_idx = np.broadcast_to(
            (6 * slot[cam_idx[moving]])[:, None, None] + np.arange(6), j_cam.shape
        )
        data, ri, ci = [j_cam.ravel()], [r_idx.ravel()], [c_idx.ravel()]
        if refine_focal:
            # The parameter is log(focal), so its derivative is the offset from the centre.
            j_f = (res + uv - k[:2, 2]) * weight[:, None]
            data.append(j_f.ravel())
            ri.append(rows.ravel())
            ci.append(np.full(2 * n_obs, n_cam - 1))
        jc = sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(ri), np.concatenate(ci))),
            shape=(2 * n_obs, n_cam),
        )
        p_idx = (3 * pt_idx)[:, None, None] + np.arange(3)
        jx = sparse.csr_matrix(
            (
                j_pt.ravel(),
                (
                    np.broadcast_to(rows[:, :, None], j_pt.shape).ravel(),
                    np.broadcast_to(p_idx, j_pt.shape).ravel(),
                ),
            ),
            shape=(2 * n_obs, 3 * n_pts),
        )
        u = (jc.T @ jc).toarray()
        g_cam = jc.T @ rw.ravel()
        if refine_focal:
            u[-1, -1] += prior
            g_cam[-1] += prior * np.log(k[0, 0] / focal0)
        w = (jc.T @ jx).tocsr()
        per_obs = np.einsum("nki,nkj->nij", j_pt, j_pt).reshape(n_obs, 9)
        v = np.column_stack(
            [np.bincount(pt_idx, per_obs[:, i], minlength=n_pts) for i in range(9)]
        ).reshape(n_pts, 3, 3)
        g_pt = np.asarray(jx.T @ rw.ravel()).reshape(n_pts, 3)

        improved = False
        for _ in range(5):
            vd = v.copy()
            diag = np.einsum("nii->ni", vd)
            diag += damping * diag + 1e-9
            v_inv = np.linalg.inv(vd)
            v_inv_sparse = sparse.bsr_matrix(
                (v_inv, np.arange(n_pts), np.arange(n_pts + 1)), shape=(3 * n_pts, 3 * n_pts)
            )
            y = w @ v_inv_sparse
            s = u - (y @ w.T).toarray()
            s[np.diag_indices(n_cam)] += damping * np.diag(u) + 1e-9
            try:
                dc = cho_solve(cho_factor(s), -(g_cam - y @ g_pt.ravel()))
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            dx = -np.einsum(
                "nij,nj->ni", v_inv, g_pt + np.asarray(w.T @ dc).reshape(n_pts, 3)
            )
            new_poses = poses.copy()
            new_poses[free] = apply_twist(poses[free], dc[: 6 * len(free)].reshape(-1, 6))
            new_points = points + dx
            new_k = k.copy()
            if refine_focal:
                new_k[[0, 1], [0, 1]] *= np.exp(np.clip(dc[-1], -0.2, 0.2))
            trial = evaluate(new_poses, new_points, new_k)
            if np.isfinite(trial[3]) and trial[3] < cost:
                improved = True
                break
            damping *= 10.0
        if not improved:
            break
        gain = (cost - trial[3]) / max(cost, 1e-12)
        poses, points, k = new_poses, new_points, new_k
        cam, res, err, cost = trial
        damping = max(damping / 10.0, 1e-9)
        if gain < 1e-5:
            break
    err = np.where(cam[:, 2] < _MIN_DEPTH, np.inf, err)
    return BundleResult(poses=poses, points=points, intrinsics=k, errors_px=err)
