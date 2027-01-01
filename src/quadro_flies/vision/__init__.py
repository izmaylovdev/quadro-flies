"""Classical (non-ML) computer vision utilities for quadro-flies."""

from quadro_flies.vision.aruco_detector import (
    ArucoDetection,
    ArucoTargetDetector,
    TrackedArucoTarget,
    render_aruco_overlay,
)
from quadro_flies.vision.optical_flow import (
    FlowEstimate,
    MotionDirection,
    OpticalFlowConfig,
    OpticalFlowDetector,
    classify_ground_truth_velocity,
    compute_rotational_flow,
    render_flow_overlay,
)

__all__ = [
    "ArucoDetection",
    "ArucoTargetDetector",
    "FlowEstimate",
    "MotionDirection",
    "OpticalFlowConfig",
    "OpticalFlowDetector",
    "TrackedArucoTarget",
    "classify_ground_truth_velocity",
    "compute_rotational_flow",
    "render_aruco_overlay",
    "render_flow_overlay",
]
