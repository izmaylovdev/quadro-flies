"""Classical Farneback optical flow motion-direction detector (zero ML).

Comparing two consecutive grayscale frames yields a dense 2D pixel motion field
``(fx, fy)`` telling us where each pixel moved on screen:

- Drone moves **RIGHT**    -> scene shifts **LEFT**  (``fx < 0``)
- Drone moves **UP**       -> scene shifts **DOWN**  (``fy > 0``)
- Drone moves **FORWARD**  -> pixels **expand radially outward** from center
- Drone moves **BACKWARD** -> pixels **contract radially inward** toward center

On a real quadrotor, pitching nose-down to fly forward or drifting slightly in
yaw injects rotational pixel flow that can easily dwarf translational flow.
We solve this the same way embedded flight controllers do:

1. **IMU rotational homography derotation**: subtract the exact pixel shift
   predicted by the camera rotation ``H_rot = K * R_rel * K^-1``.
2. **Half-frame Focus-of-Expansion decomposition**: compare median flow in the
   left vs. right and top vs. bottom halves so asymmetric obstacle depth does
   not bleed across axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
import pybullet as p

# Transform vectors from drone body frame (+X fwd, +Y left, +Z up)
# into OpenCV camera image frame (+X right, +Y down, +Z forward).
_BODY_TO_CAM_AXES = np.array(
    [
        [0.0, -1.0, 0.0],  # cam +X (right)   = body -Y
        [0.0, 0.0, -1.0],  # cam +Y (down)    = body -Z
        [1.0, 0.0, 0.0],   # cam +Z (forward) = body +X
    ],
    dtype=np.float64,
)


class MotionDirection(str, Enum):
    """Discrete dominant drone translation direction."""

    STATIONARY = "STATIONARY"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"


@dataclass(frozen=True)
class OpticalFlowConfig:
    """Hyperparameters for Farneback optical flow and direction classification."""

    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 15
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.2
    min_motion_px: float = 0.035
    forward_gain: float = 1.65
    ema_alpha: float = 0.35


@dataclass(frozen=True)
class FlowEstimate:
    """Output of a single ``OpticalFlowDetector.update`` call."""

    direction: MotionDirection
    flow_xy: np.ndarray        # (H, W, 2) float32 per-pixel (dx, dy)
    mean_fx: float
    mean_fy: float
    radial_divergence: float
    mean_magnitude_px: float
    scores: dict[str, float]   # signed {"forward", "right", "up"} scores


def compute_rotational_flow(
    height: int,
    width: int,
    intrinsics: np.ndarray,
    prev_quat: np.ndarray,
    curr_quat: np.ndarray,
) -> np.ndarray:
    """Predict per-pixel optical flow ``(dx, dy)`` caused purely by camera rotation.

    Uses the infinite-plane rotational homography ``H_rot = K * R_rel * K^-1``,
    which is exact for pure rotation regardless of scene depth.
    """
    r_prev_w = np.array(p.getMatrixFromQuaternion(prev_quat), dtype=np.float64).reshape(3, 3)
    r_curr_w = np.array(p.getMatrixFromQuaternion(curr_quat), dtype=np.float64).reshape(3, 3)
    r_rel_cam = _BODY_TO_CAM_AXES @ (r_curr_w.T @ r_prev_w) @ _BODY_TO_CAM_AXES.T

    k = np.asarray(intrinsics, dtype=np.float64)
    h_rot = k @ r_rel_cam @ np.linalg.inv(k)

    yy, xx = np.indices((height, width), dtype=np.float64)
    denom = h_rot[2, 0] * xx + h_rot[2, 1] * yy + h_rot[2, 2]
    u_rot = (h_rot[0, 0] * xx + h_rot[0, 1] * yy + h_rot[0, 2]) / denom
    v_rot = (h_rot[1, 0] * xx + h_rot[1, 1] * yy + h_rot[1, 2]) / denom
    return np.stack([u_rot - xx, v_rot - yy], axis=-1).astype(np.float32)


def _decompose_half_frame_flow(flow: np.ndarray) -> dict[str, float]:
    """Separate translation vs. radial expansion using left/right and top/bottom medians."""
    h, w = flow.shape[:2]
    fx = flow[..., 0]
    fy = flow[..., 1]

    left_end = max(1, int(w * 0.45))
    right_start = min(w - 1, int(w * 0.55))
    top_end = max(1, int(h * 0.45))
    bottom_start = min(h - 1, int(h * 0.55))

    fx_l = float(np.median(fx[:, :left_end]))
    fx_r = float(np.median(fx[:, right_start:]))
    fy_t = float(np.median(fy[:top_end, :]))
    fy_b = float(np.median(fy[bottom_start:, :]))

    # Horizontal: same sign => lateral translation; opposite sign => expansion/contraction.
    if fx_l * fx_r > 0.0:
        right_score = -0.5 * (fx_l + fx_r)
        h_div = 0.0
    else:
        right_score = 0.0
        h_div = 0.5 * (fx_r - fx_l)

    # Vertical: same sign => up/down translation; opposite sign => expansion/contraction.
    if fy_t * fy_b > 0.0:
        up_score = 0.5 * (fy_t + fy_b)
        v_div = 0.0
    else:
        up_score = 0.0
        v_div = 0.5 * (fy_b - fy_t)

    forward_score = 0.5 * (h_div + v_div)
    return {
        "forward": forward_score,
        "right": right_score,
        "up": up_score,
    }


class OpticalFlowDetector:
    """Estimate dominant drone translation direction from consecutive RGB frames."""

    def __init__(self, config: OpticalFlowConfig | None = None) -> None:
        self.config = config or OpticalFlowConfig()
        self._prev_gray: np.ndarray | None = None
        self._prev_quat: np.ndarray | None = None
        self._ema_scores: dict[str, float] | None = None

    def reset(self) -> None:
        """Clear previous frame, attitude, and smoothing state."""
        self._prev_gray = None
        self._prev_quat = None
        self._ema_scores = None

    def _classify_scores(self, scores: dict[str, float]) -> MotionDirection:
        weighted_fwd = scores["forward"] * self.config.forward_gain
        right = scores["right"]
        up = scores["up"]

        magnitudes = {
            "forward": abs(weighted_fwd),
            "right": abs(right),
            "up": abs(up),
        }
        dominant_axis = max(magnitudes, key=magnitudes.get)  # type: ignore[arg-type]
        if magnitudes[dominant_axis] < self.config.min_motion_px:
            return MotionDirection.STATIONARY

        if dominant_axis == "forward":
            return MotionDirection.FORWARD if weighted_fwd > 0.0 else MotionDirection.BACKWARD
        if dominant_axis == "right":
            return MotionDirection.RIGHT if right > 0.0 else MotionDirection.LEFT
        return MotionDirection.UP if up > 0.0 else MotionDirection.DOWN

    def update(
        self,
        rgb_frame: np.ndarray,
        camera_quat: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> FlowEstimate:
        """Process the next RGB frame and return the estimated motion direction.

        When both ``camera_quat`` and ``intrinsics`` are supplied, rotational
        pixel shift between the previous and current frame is subtracted via
        homography derotation before classifying translation.
        """
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_quat = (
                np.asarray(camera_quat, dtype=np.float64).copy()
                if camera_quat is not None
                else None
            )
            zero_flow = np.zeros((h, w, 2), dtype=np.float32)
            zero_scores = {"forward": 0.0, "right": 0.0, "up": 0.0}
            self._ema_scores = zero_scores.copy()
            return FlowEstimate(
                direction=MotionDirection.STATIONARY,
                flow_xy=zero_flow,
                mean_fx=0.0,
                mean_fy=0.0,
                radial_divergence=0.0,
                mean_magnitude_px=0.0,
                scores=zero_scores,
            )

        raw_flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            None,
            pyr_scale=self.config.pyr_scale,
            levels=self.config.levels,
            winsize=self.config.winsize,
            iterations=self.config.iterations,
            poly_n=self.config.poly_n,
            poly_sigma=self.config.poly_sigma,
            flags=0,
        )

        if camera_quat is not None and intrinsics is not None and self._prev_quat is not None:
            rot_flow = compute_rotational_flow(
                height=h,
                width=w,
                intrinsics=intrinsics,
                prev_quat=self._prev_quat,
                curr_quat=camera_quat,
            )
            flow = raw_flow - rot_flow
        else:
            flow = raw_flow

        self._prev_gray = gray
        self._prev_quat = (
            np.asarray(camera_quat, dtype=np.float64).copy()
            if camera_quat is not None
            else None
        )

        fx = flow[..., 0]
        fy = flow[..., 1]
        mean_fx = float(np.mean(fx))
        mean_fy = float(np.mean(fy))
        mean_mag = float(np.mean(np.sqrt(fx * fx + fy * fy)))

        raw_scores = _decompose_half_frame_flow(flow)
        radial_div = raw_scores["forward"]

        if self._ema_scores is None:
            self._ema_scores = raw_scores.copy()
        else:
            alpha = self.config.ema_alpha
            for key, value in raw_scores.items():
                self._ema_scores[key] = alpha * value + (1.0 - alpha) * self._ema_scores[key]

        smoothed = self._ema_scores.copy()
        direction = self._classify_scores(smoothed)

        return FlowEstimate(
            direction=direction,
            flow_xy=flow,
            mean_fx=mean_fx,
            mean_fy=mean_fy,
            radial_divergence=radial_div,
            mean_magnitude_px=mean_mag,
            scores=smoothed,
        )


def classify_ground_truth_velocity(
    vel_world: np.ndarray,
    quat: np.ndarray,
    speed_threshold: float = 0.08,
) -> MotionDirection:
    """Classify simulator world velocity in the drone body frame (+X fwd, +Y left, +Z up)."""
    rot_drone = np.array(p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
    vel_body = rot_drone.T @ np.asarray(vel_world, dtype=np.float64)
    if float(np.linalg.norm(vel_body)) < speed_threshold:
        return MotionDirection.STATIONARY

    axis = int(np.argmax(np.abs(vel_body)))
    value = float(vel_body[axis])
    if axis == 0:
        return MotionDirection.FORWARD if value > 0.0 else MotionDirection.BACKWARD
    if axis == 1:
        return MotionDirection.LEFT if value > 0.0 else MotionDirection.RIGHT
    return MotionDirection.UP if value > 0.0 else MotionDirection.DOWN


def render_flow_overlay(
    rgb: np.ndarray,
    estimate: FlowEstimate,
    gt_direction: MotionDirection | None = None,
    scale: int | None = None,
    arrow_step: int | None = None,
    arrow_gain: float = 4.0,
    max_arrow_px: float = 28.0,
    display_flow: np.ndarray | None = None,
    footer_text: str | None = None,
) -> np.ndarray:
    """Return an upscaled RGB image with optical-flow arrows and direction HUD."""
    h, w = rgb.shape[:2]
    eff_scale = max(1, round(640 / w)) if scale is None else max(1, scale)
    out_w = max(1, w * eff_scale)
    out_h = max(1, h * eff_scale)
    canvas = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR).copy()

    # Draw subsampled flow arrows in bright cyan-green with capped length.
    step = max(10, w // 12) if arrow_step is None else max(4, arrow_step)
    flow = estimate.flow_xy if display_flow is None else display_flow
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx = float(flow[y, x, 0])
            fy = float(flow[y, x, 1])
            mag = float(np.hypot(fx, fy))
            if mag < 0.08:
                continue
            dx_px = fx * arrow_gain * eff_scale
            dy_px = fy * arrow_gain * eff_scale
            len_px = float(np.hypot(dx_px, dy_px))
            if len_px > max_arrow_px:
                clamp = max_arrow_px / len_px
                dx_px *= clamp
                dy_px *= clamp
            start = (int(x * eff_scale), int(y * eff_scale))
            end = (int(round(start[0] + dx_px)), int(round(start[1] + dy_px)))
            cv2.arrowedLine(
                canvas,
                start,
                end,
                color=(0, 255, 160),
                thickness=1,
                tipLength=0.35,
            )

    # Top HUD bar (canvas is RGB).
    bar_h = 48
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (out_w, bar_h), (18, 22, 30), thickness=-1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)

    pred_text = f"Flow: {estimate.direction.value}"
    matched = gt_direction is None or estimate.direction == gt_direction
    status_color = (70, 240, 120) if matched else (255, 175, 45)
    cv2.putText(
        canvas,
        pred_text,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        status_color,
        1,
        cv2.LINE_AA,
    )

    if gt_direction is not None:
        cv2.putText(
            canvas,
            f"GT: {gt_direction.value}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 232, 240),
            1,
            cv2.LINE_AA,
        )

    scores = estimate.scores
    score_text = f"F:{scores['forward']:+.2f} R:{scores['right']:+.2f} U:{scores['up']:+.2f}"
    cv2.putText(
        canvas,
        score_text,
        (max(160, out_w - 250), 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )

    if footer_text:
        footer_h = 28
        footer_overlay = canvas.copy()
        cv2.rectangle(
            footer_overlay,
            (0, out_h - footer_h),
            (out_w, out_h),
            (18, 22, 30),
            thickness=-1,
        )
        cv2.addWeighted(footer_overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)
        cv2.putText(
            canvas,
            footer_text,
            (10, out_h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (215, 225, 238),
            1,
            cv2.LINE_AA,
        )

    return canvas
