"""Classical 2D occupancy mapping and COLMAP dataset export / verification."""

from quadro_flies.mapping.colmap_eval import (
    ColmapCamera,
    ColmapImagePose,
    PoseComparisonMetrics,
    Sim3Alignment,
    align_poses_sim3,
    evaluate_poses_against_gt,
    load_colmap_cameras_txt,
    load_colmap_images_txt,
    render_trajectory_comparison,
    umeyama_sim3,
    write_ply_xyz_rgb,
)
from quadro_flies.mapping.colmap_export import (
    ColmapExportConfig,
    ColmapExporter,
    ColmapExportSummary,
)
from quadro_flies.mapping.colmap_verify import (
    ColmapVerifyConfig,
    ColmapVerifyResult,
    ReconstructionReport,
    run_colmap_verification,
)
from quadro_flies.mapping.geometry import (
    backproject_depth_to_world,
    camera_to_world_rotation,
    rotation_matrix_to_wxyz,
    world_to_colmap_pose,
    wxyz_to_rotation_matrix,
)
from quadro_flies.mapping.occupancy_grid import (
    FrontierCluster,
    OccupancyGrid,
    OccupancyGridConfig,
    extract_horizontal_scan,
    yaw_from_quaternion,
)
from quadro_flies.mapping.pose_graph import (
    Pose2D,
    PoseGraph2D,
    PoseGraphEdge,
    PoseGraphOptimizationResult,
    se2_between,
    se2_compose,
    se2_inverse,
    wrap_angle,
)
from quadro_flies.mapping.slam_frontend import (
    LoopClosureEvent,
    SlamConfig,
    SlamKeyframe,
    SlamStepResult,
    VisualSlamSystem,
)
from quadro_flies.mapping.slam_metrics import (
    SlamDriftMetrics,
    compute_slam_drift_metrics,
    render_slam_drift_plot,
)
from quadro_flies.mapping.visual_odometry import (
    RGBDVisualOdometry,
    VOConfig,
    VOEstimate,
    backproject_pixels_cam,
)

__all__ = [
    "ColmapCamera",
    "ColmapExportConfig",
    "ColmapExportSummary",
    "ColmapExporter",
    "ColmapImagePose",
    "ColmapVerifyConfig",
    "ColmapVerifyResult",
    "FrontierCluster",
    "LoopClosureEvent",
    "OccupancyGrid",
    "OccupancyGridConfig",
    "Pose2D",
    "PoseComparisonMetrics",
    "PoseGraph2D",
    "PoseGraphEdge",
    "PoseGraphOptimizationResult",
    "RGBDVisualOdometry",
    "ReconstructionReport",
    "Sim3Alignment",
    "SlamConfig",
    "SlamDriftMetrics",
    "SlamKeyframe",
    "SlamStepResult",
    "VOConfig",
    "VOEstimate",
    "VisualSlamSystem",
    "align_poses_sim3",
    "backproject_depth_to_world",
    "backproject_pixels_cam",
    "camera_to_world_rotation",
    "compute_slam_drift_metrics",
    "evaluate_poses_against_gt",
    "extract_horizontal_scan",
    "load_colmap_cameras_txt",
    "load_colmap_images_txt",
    "render_slam_drift_plot",
    "render_trajectory_comparison",
    "rotation_matrix_to_wxyz",
    "run_colmap_verification",
    "se2_between",
    "se2_compose",
    "se2_inverse",
    "umeyama_sim3",
    "world_to_colmap_pose",
    "wrap_angle",
    "write_ply_xyz_rgb",
    "wxyz_to_rotation_matrix",
    "yaw_from_quaternion",
]
