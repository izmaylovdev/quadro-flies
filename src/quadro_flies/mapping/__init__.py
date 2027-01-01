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
    yaw_from_quaternion,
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
    "OccupancyGrid",
    "OccupancyGridConfig",
    "PoseComparisonMetrics",
    "ReconstructionReport",
    "Sim3Alignment",
    "align_poses_sim3",
    "backproject_depth_to_world",
    "camera_to_world_rotation",
    "evaluate_poses_against_gt",
    "load_colmap_cameras_txt",
    "load_colmap_images_txt",
    "render_trajectory_comparison",
    "rotation_matrix_to_wxyz",
    "run_colmap_verification",
    "umeyama_sim3",
    "world_to_colmap_pose",
    "write_ply_xyz_rgb",
    "wxyz_to_rotation_matrix",
    "yaw_from_quaternion",
]
