"""Command-line entry point for quadro-flies."""

from __future__ import annotations

import argparse
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.envs.room_aviary import RoomAviary
from quadro_flies.mapping.colmap_verify import ColmapVerifyConfig, run_colmap_verification
from quadro_flies.mapping.mono_slam import MonocularSlam, MonoSlamConfig
from quadro_flies.sim.demo_flight import run_demo_flight
from quadro_flies.sim.explore_demo import run_explore_demo
from quadro_flies.sim.mission_demo import run_mission_demo
from quadro_flies.sim.pov_demo import run_pov_flow_demo, run_pov_manual_flight
from quadro_flies.ui import DashboardServer, run_simulation, run_video
from quadro_flies.utils.device import select_device
from quadro_flies.video.calibration import CameraCalibration, FrameRectifier
from quadro_flies.video.sources import (
    SIYI_ZR10_CALIBRATION,
    VideoSourceError,
    hide_credentials,
    open_video_source,
)
from quadro_flies.video.tools import run_calibration, run_preview

# Typical along the longer side for webcams and a phone's main camera.
_DEFAULT_FOV_DEG = 65.0
_SOURCE_HELP = "Camera number (0), /dev/videoN, stream URL (rtsp://...), zr10, or a video file."


def _parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, such as 1280x720") from None
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("width and height must be positive")
    return width, height


def _add_webcam_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--capture-size",
        type=_parse_size,
        default=None,
        help="Webcam capture mode as WIDTHxHEIGHT (default: the camera's own).",
    )
    parser.add_argument(
        "--lock-focus",
        action="store_true",
        help="Turn off webcam autofocus, which shifts the calibration. Stays off afterwards.",
    )


def _add_lens_arguments(parser: argparse.ArgumentParser) -> None:
    lens_group = parser.add_mutually_exclusive_group()
    lens_group.add_argument(
        "--calibration",
        default=None,
        help="Calibration JSON from calibrate-camera, used to remove lens distortion.",
    )
    lens_group.add_argument(
        "--hfov",
        type=float,
        default=None,
        help="Approximate horizontal field of view in degrees, if not calibrated.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Resize frames to this width in pixels (default: no resizing).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quadro-flies",
        description="Autonomous indoor quadrotor navigation in gym-pybullet-drones",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run a PID takeoff, hover, and square waypoint demo in CtrlAviary.",
    )
    demo_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a PyBullet GUI window (DIRECT mode).",
    )
    demo_parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help="Simulation duration in seconds (default: 8.0).",
    )

    check_parser = subparsers.add_parser(
        "env-check",
        help="Instantiate RoomAviary and run a short velocity-control rollout.",
    )
    check_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a PyBullet GUI window (DIRECT mode).",
    )
    check_parser.add_argument(
        "--steps",
        type=int,
        default=120,
        help="Maximum environment steps to execute (default: 120).",
    )
    check_parser.add_argument(
        "--device",
        default="auto",
        help="Preferred compute device: auto, cpu, cuda, or mps (default: auto).",
    )

    pov_parser = subparsers.add_parser(
        "pov-demo",
        help="Run a drone POV camera + classical optical flow calibration demo.",
    )
    pov_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening PyBullet or OpenCV GUI windows.",
    )
    pov_parser.add_argument(
        "--width",
        type=int,
        default=240,
        help="Onboard POV camera width in pixels (default: 240).",
    )
    pov_parser.add_argument(
        "--height",
        type=int,
        default=180,
        help="Onboard POV camera height in pixels (default: 180).",
    )
    pov_parser.add_argument(
        "--phase-sec",
        type=float,
        default=2.0,
        help="Duration in seconds for each calibration flight phase (default: 2.0).",
    )
    pov_parser.add_argument(
        "--speed",
        type=float,
        default=0.50,
        help="Cruise velocity scale in (0, 1] for smooth viewing (default: 0.50).",
    )
    pov_parser.add_argument(
        "--rigid-camera",
        action="store_true",
        help="Disable 2-axis horizon gimbal stabilization to view raw FPV tilt.",
    )
    pov_parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously replay the calibration sequence until you press Q/Esc.",
    )
    pov_parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Close GUI windows automatically when the scripted sequence finishes.",
    )
    pov_parser.add_argument(
        "--manual",
        action="store_true",
        help="Fly interactively with keyboard controls (WASD, U/J, Space, G, R, Q).",
    )
    pov_parser.add_argument(
        "--save-frames",
        default=None,
        help="Optional directory to save raw POV PNGs, flow overlays, and metadata.json.",
    )
    pov_parser.add_argument(
        "--no-imu-derotation",
        action="store_true",
        help="Disable IMU rotational flow derotation to observe raw pitch/yaw coupling.",
    )

    explore_parser = subparsers.add_parser(
        "explore",
        help="Run autonomous frontier-based 2D SLAM exploration and COLMAP export.",
    )
    explore_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening PyBullet or OpenCV GUI windows.",
    )
    explore_parser.add_argument(
        "--manual",
        action="store_true",
        help="Start in manual flight mode (press M anytime to switch Auto/Manual).",
    )
    explore_parser.add_argument(
        "--layout",
        choices=("default", "cluttered", "furniture", "apartment", "multilevel"),
        default="default",
        help="Room obstacle preset (default: default).",
    )
    explore_parser.add_argument(
        "--duration",
        type=float,
        default=45.0,
        help="Max exploration duration in seconds for headless/no-wait runs (default: 45.0).",
    )
    explore_parser.add_argument(
        "--speed",
        type=float,
        default=0.80,
        help="Cruise velocity scale in (0, 1] (default: 0.80).",
    )
    explore_parser.add_argument(
        "--width",
        type=int,
        default=240,
        help="Onboard POV camera width in pixels (default: 240).",
    )
    explore_parser.add_argument(
        "--height",
        type=int,
        default=180,
        help="Onboard POV camera height in pixels (default: 180).",
    )
    explore_parser.add_argument(
        "--resolution",
        type=float,
        default=0.05,
        help="Occupancy grid cell resolution in meters (default: 0.05).",
    )
    explore_parser.add_argument(
        "--save-map",
        default=None,
        help="Optional path prefix to save rendered 2D map PNG and raw log-odds NPZ.",
    )
    explore_parser.add_argument(
        "--export-colmap",
        default=None,
        help="Optional directory to export COLMAP dataset and sparse_cloud.ply.",
    )
    explore_parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Close GUI windows automatically when duration ends.",
    )
    explore_parser.add_argument(
        "--pose-source",
        choices=("slam", "vo", "gt"),
        default="slam",
        help="Pose source: slam (VO+loop closure), vo (no loops), or gt (default: slam).",
    )
    explore_parser.add_argument(
        "--imu-yaw-drift-deg-s",
        type=float,
        default=0.0,
        help="Optional synthetic MEMS gyro yaw drift rate (deg/s) to test loop closure.",
    )
    explore_parser.add_argument(
        "--no-25d",
        action="store_true",
        help="Disable 2.5D height/elevation map (use flat 2D occupancy grid).",
    )
    explore_parser.add_argument(
        "--no-rth",
        action="store_true",
        help="Disable automatic Return-to-Home docking when exploration completes.",
    )
    mode_3d = explore_parser.add_mutually_exclusive_group()
    mode_3d.add_argument(
        "--3d",
        dest="enable_3d",
        action="store_true",
        default=None,
        help="Enable true 3D voxel mapping and 3D A* flight planning.",
    )
    mode_3d.add_argument(
        "--no-3d",
        dest="enable_3d",
        action="store_false",
        help="Disable 3D voxel mapping (use 2D/2.5D grid even on 'multilevel').",
    )
    explore_parser.add_argument(
        "--voxel-resolution",
        type=float,
        default=0.10,
        help="3D voxel grid resolution in meters (default: 0.10).",
    )
    explore_parser.add_argument(
        "--save-voxel-ply",
        default=None,
        help="Optional path to export colored occupied 3D voxels as ASCII .ply.",
    )
    explore_parser.add_argument(
        "--save-bundle",
        default=None,
        help="Optional directory to save a persistent SLAM map bundle for missions.",
    )
    explore_parser.add_argument(
        "--sensor-noise",
        choices=("none", "realistic", "harsh"),
        default="none",
        help="Optional sensor noise & dropout preset (default: none).",
    )
    ekf_group = explore_parser.add_mutually_exclusive_group()
    ekf_group.add_argument(
        "--ekf",
        dest="enable_ekf",
        action="store_true",
        default=None,
        help="Enable 9-state EKF state estimation (auto-on when --sensor-noise != none).",
    )
    ekf_group.add_argument(
        "--no-ekf",
        dest="enable_ekf",
        action="store_false",
        help="Disable EKF state estimation.",
    )
    explore_parser.add_argument(
        "--battery-sec",
        type=float,
        default=240.0,
        help="Simulated battery hover capacity in seconds (0 disables; default: 240.0).",
    )
    explore_parser.add_argument(
        "--dynamic-obstacles",
        action="store_true",
        help="Spawn moving obstacles with reactive avoidance and ghost-wall clearing.",
    )
    explore_parser.add_argument(
        "--trajectory-mode",
        choices=("min-snap", "cubic", "discrete"),
        default="min-snap",
        help="Path tracking mode: min-snap spline, cubic spline, or discrete (default: min-snap).",
    )

    mission_parser = subparsers.add_parser(
        "mission",
        help="Run Patrol or Search & Find missions on a saved SLAM map bundle.",
    )
    mission_parser.add_argument(
        "--map",
        dest="map_bundle",
        required=True,
        help="Path to a persistent SLAM map bundle saved with --save-bundle.",
    )
    mission_parser.add_argument(
        "--type",
        dest="mission_type",
        choices=("patrol", "search"),
        default="patrol",
        help="Mission profile: patrol or search (default: patrol).",
    )
    mission_parser.add_argument(
        "--waypoints",
        default=None,
        help="Optional comma-separated waypoint names (default: all non-home rooms).",
    )
    mission_parser.add_argument(
        "--target-id",
        type=int,
        default=7,
        help="ArUco marker ID (DICT_4X4_50) for search missions (default: 7).",
    )
    mission_parser.add_argument(
        "--target-room",
        default=None,
        help="Optional room name where the ArUco target signboard is placed.",
    )
    mission_parser.add_argument(
        "--kidnapped",
        action="store_true",
        help="Spawn at an unknown pose and relocalize visually via ORB+PnP spin.",
    )
    mission_parser.add_argument(
        "--spawn-xyz",
        default=None,
        help="Optional custom spawn coordinates 'x,y,z' in meters.",
    )
    mission_parser.add_argument(
        "--spawn-yaw-deg",
        type=float,
        default=None,
        help="Optional custom spawn heading in degrees.",
    )
    mission_parser.add_argument(
        "--pose-source",
        choices=("slam", "gt"),
        default="slam",
        help="Pose source: slam (relocalization+VO) or gt (default: slam).",
    )
    mission_parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to save mission_report.json, mission_map.png, and photos.",
    )
    mission_parser.add_argument(
        "--duration",
        type=float,
        default=95.0,
        help="Max mission duration in seconds for headless/no-wait runs (default: 95.0).",
    )
    mission_parser.add_argument(
        "--speed",
        type=float,
        default=0.80,
        help="Cruise velocity scale in (0, 1] (default: 0.80).",
    )
    mission_parser.add_argument(
        "--width",
        type=int,
        default=240,
        help="Onboard POV camera width in pixels (default: 240).",
    )
    mission_parser.add_argument(
        "--height",
        type=int,
        default=180,
        help="Onboard POV camera height in pixels (default: 180).",
    )
    mission_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening PyBullet or OpenCV GUI windows.",
    )
    mission_parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Close GUI windows automatically when duration ends.",
    )
    mission_parser.add_argument(
        "--no-rth",
        action="store_true",
        help="Disable automatic Return-to-Home docking at mission completion.",
    )
    mission_parser.add_argument(
        "--sensor-noise",
        choices=("none", "realistic", "harsh"),
        default="none",
        help="Optional sensor noise & dropout preset (default: none).",
    )
    m_ekf_group = mission_parser.add_mutually_exclusive_group()
    m_ekf_group.add_argument(
        "--ekf",
        dest="enable_ekf",
        action="store_true",
        default=None,
        help="Enable 9-state EKF state estimation (auto-on when --sensor-noise != none).",
    )
    m_ekf_group.add_argument(
        "--no-ekf",
        dest="enable_ekf",
        action="store_false",
        help="Disable EKF state estimation.",
    )
    mission_parser.add_argument(
        "--battery-sec",
        type=float,
        default=240.0,
        help="Simulated battery hover capacity in seconds (0 disables; default: 240.0).",
    )
    mission_parser.add_argument(
        "--dynamic-obstacles",
        action="store_true",
        help="Spawn moving obstacles with reactive avoidance and ghost-wall clearing.",
    )
    mission_parser.add_argument(
        "--trajectory-mode",
        choices=("min-snap", "cubic", "discrete"),
        default="min-snap",
        help="Path tracking mode: min-snap spline, cubic spline, or discrete (default: min-snap).",
    )

    colmap_parser = subparsers.add_parser(
        "colmap-verify",
        help="Validate a COLMAP export end-to-end with pycolmap (triangulation + SfM).",
    )
    colmap_parser.add_argument(
        "dataset_dir",
        help="Path to an existing --export-colmap dataset (or target directory with --capture).",
    )
    colmap_parser.add_argument(
        "--capture",
        action="store_true",
        help="Run a headless autonomous exploration flight first to generate the dataset.",
    )
    colmap_parser.add_argument(
        "--mode",
        choices=("both", "sfm", "triangulate"),
        default="both",
        help="Verification pipeline to execute (default: both).",
    )
    colmap_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for COLMAP database, models, PLY clouds, and report JSON.",
    )
    colmap_parser.add_argument(
        "--layout",
        choices=("default", "cluttered", "furniture", "apartment", "multilevel"),
        default="default",
        help="Room preset when --capture is set (default: default).",
    )
    colmap_parser.add_argument(
        "--duration",
        type=float,
        default=35.0,
        help="Exploration duration in seconds when --capture is set (default: 35.0).",
    )
    colmap_parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="POV camera width in pixels when --capture is set (default: 320).",
    )
    colmap_parser.add_argument(
        "--height",
        type=int,
        default=240,
        help="POV camera height in pixels when --capture is set (default: 240).",
    )
    colmap_parser.add_argument(
        "--max-features",
        type=int,
        default=4096,
        help="Maximum SIFT features per image (default: 4096).",
    )
    colmap_parser.add_argument(
        "--refine-intrinsics",
        action="store_true",
        help="Allow bundle adjustment to refine focal length.",
    )

    preview_parser = subparsers.add_parser(
        "video-preview",
        help="Show a webcam, video file, or IP camera as SLAM will receive it.",
    )
    preview_parser.add_argument("source", help=_SOURCE_HELP)
    _add_lens_arguments(preview_parser)
    preview_parser.add_argument(
        "--headless",
        action="store_true",
        help="Read frames and print statistics without opening a window.",
    )
    preview_parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many frames.",
    )
    _add_webcam_arguments(preview_parser)

    calibrate_parser = subparsers.add_parser(
        "calibrate-camera",
        help="Calibrate a camera from a printed chessboard.",
    )
    calibrate_parser.add_argument("source", help=_SOURCE_HELP)
    calibrate_parser.add_argument(
        "--output",
        required=True,
        help="Where to save the calibration JSON.",
    )
    calibrate_parser.add_argument(
        "--columns", type=int, default=9, help="Inner corners per row (default: 9)."
    )
    calibrate_parser.add_argument(
        "--rows", type=int, default=6, help="Inner corners per column (default: 6)."
    )
    calibrate_parser.add_argument(
        "--square-mm", type=float, default=25.0, help="Square size in mm (default: 25)."
    )
    calibrate_parser.add_argument(
        "--views", type=int, default=20, help="Distinct board views to collect (default: 20)."
    )
    calibrate_parser.add_argument(
        "--headless", action="store_true", help="Run without opening a window."
    )
    _add_webcam_arguments(calibrate_parser)

    ui_parser = subparsers.add_parser(
        "ui",
        help="Show live video and the map being built in a browser.",
    )
    ui_parser.add_argument(
        "source",
        nargs="?",
        default="sim",
        help="sim for the simulator (default), or any video source. " + _SOURCE_HELP,
    )
    ui_parser.add_argument(
        "--layout",
        choices=["default", "cluttered", "furniture", "apartment", "multilevel"],
        default="multilevel",
        help="Simulated room (default: multilevel).",
    )
    ui_parser.add_argument(
        "--duration",
        type=float,
        default=600.0,
        help="Longest simulated flight in seconds (default: 600).",
    )
    ui_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to serve on (default: this computer only). There is no password.",
    )
    ui_parser.add_argument(
        "--port", type=int, default=8080, help="Port to serve on; 0 picks a free one."
    )
    ui_parser.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser tab."
    )
    _add_lens_arguments(ui_parser)
    _add_webcam_arguments(ui_parser)

    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    result = run_demo_flight(gui=not args.headless, duration_sec=args.duration)
    x, y, z = result.final_position
    print(
        f"Demo finished: steps={result.steps}, "
        f"final_pos=({x:.3f}, {y:.3f}, {z:.3f}), "
        f"max_altitude={result.max_altitude:.3f}m"
    )
    return 0


def _cmd_env_check(args: argparse.Namespace) -> int:
    device = select_device(args.device)
    print(f"Compute device: {device}")

    gui = not args.headless
    env = RoomAviary(gui=gui)
    try:
        obs, info = env.reset(seed=42)
        print(f"Observation space: {env.observation_space.shape} ({env.observation_space.dtype})")
        print(f"Action space:      {env.action_space.shape} ({env.action_space.dtype})")
        print(f"Initial obs shape: {obs.shape}")
        print(f"Obstacles spawned: {len(env.obstacle_ids)}")

        action = np.array([[1.0, 0.0, 0.25, 0.6]], dtype=np.float32)
        start_time = time.time()
        reward = 0.0
        steps_run = 0
        for i in range(max(1, args.steps)):
            obs, reward, terminated, truncated, info = env.step(action)
            steps_run = i + 1
            if gui:
                sync(i, start_time, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break

        print(
            f"Rollout finished: steps={steps_run}, reward={reward:.3f}, "
            f"distance_to_goal={info['distance_to_goal']:.3f}m, "
            f"collided={info['collided']}, "
            f"out_of_bounds={info['out_of_bounds']}, "
            f"reached_goal={info['reached_goal']}"
        )
    except KeyboardInterrupt:
        pass
    finally:
        env.close()

    return 0


def _cmd_pov_demo(args: argparse.Namespace) -> int:
    if args.manual:
        if args.headless:
            print("Error: --manual requires GUI windows (remove --headless).")
            return 2
        result = run_pov_manual_flight(
            width=args.width,
            height=args.height,
            speed_scale=args.speed,
            stabilize_horizon=not args.rigid_camera,
            use_imu_derotation=not args.no_imu_derotation,
            save_frames_dir=args.save_frames,
        )
    else:
        result = run_pov_flow_demo(
            gui=not args.headless,
            width=args.width,
            height=args.height,
            phase_sec=args.phase_sec,
            speed_scale=args.speed,
            stabilize_horizon=not args.rigid_camera,
            use_imu_derotation=not args.no_imu_derotation,
            wait_on_finish=not args.no_wait,
            loop=args.loop,
            save_frames_dir=args.save_frames,
        )
    print(
        f"POV flow demo finished: frames={result.total_frames}, "
        f"evaluated={result.evaluated_frames}, "
        f"overall_accuracy={result.overall_accuracy * 100:.1f}%"
    )
    for phase_name, acc in result.phase_accuracies.items():
        print(f"  {phase_name:<10s} {acc * 100:5.1f}%")
    if result.saved_dir is not None:
        print(f"Saved frames and metadata to: {result.saved_dir}")
    return 0


def _cmd_explore(args: argparse.Namespace) -> int:
    if args.manual and args.headless:
        print("Error: --manual requires GUI windows (remove --headless).")
        return 2
    result = run_explore_demo(
        gui=not args.headless,
        manual_start=args.manual,
        layout=args.layout,
        duration_sec=args.duration,
        speed_scale=args.speed,
        width=args.width,
        height=args.height,
        resolution_m=args.resolution,
        save_map_prefix=args.save_map,
        export_colmap_dir=args.export_colmap,
        wait_on_finish=not args.no_wait,
        pose_source=args.pose_source,
        imu_yaw_drift_deg_s=args.imu_yaw_drift_deg_s,
        enable_25d=not args.no_25d,
        enable_rth=not args.no_rth,
        enable_3d=args.enable_3d,
        voxel_resolution_m=args.voxel_resolution,
        save_voxel_ply=args.save_voxel_ply,
        save_bundle_dir=args.save_bundle,
        sensor_noise=args.sensor_noise,
        enable_ekf=args.enable_ekf,
        battery_hover_sec=args.battery_sec,
        dynamic_obstacles=args.dynamic_obstacles,
        trajectory_mode=args.trajectory_mode,
    )
    home_err_str = f"{result.home_error_m:.3f}m" if result.home_error_m is not None else "n/a"
    ekf_tag = "+EKF" if result.ekf_enabled else ""
    print(
        f"Explore finished [{result.pose_source.upper()}{ekf_tag}]: frames={result.total_frames}, "
        f"state={result.final_state.value}, "
        f"coverage={result.coverage_ratio * 100:.1f}%, "
        f"collisions={result.collisions}, "
        f"completed={result.completed}, "
        f"rth={result.returned_home} (home_err={home_err_str}), "
        f"bat={result.battery_remaining_pct:.1f}% "
        f"(low_rth={result.low_battery_rth_triggered}), "
        f"max_z={result.max_flight_z_m:.2f}m, "
        f"low_obs={result.low_obstacle_cells}, "
        f"slam_kf={result.slam_keyframes}, "
        f"loops={result.loop_closures}, "
        f"keyframes={result.keyframes_exported}"
    )
    if result.ekf_enabled:
        print(f"  EKF gyro bias estimate: {result.ekf_final_gyro_bias_deg_s:+.2f} deg/s")
    if result.trajectory_metrics is not None:
        tm = result.trajectory_metrics
        print(
            f"  Smoothness: speed={tm.mean_speed_m_s:.2f}m/s, "
            f"rms_accel={tm.rms_accel_m_s2:.2f}m/s^2, "
            f"rms_jerk={tm.rms_jerk_m_s3:.2f}m/s^3, "
            f"stop_frac={tm.stop_fraction * 100:.1f}%, "
            f"CTE RMSE={tm.cte_rmse_m:.3f}m (max={tm.cte_max_m:.3f}m)"
        )
    if result.drift_metrics is not None:
        dm = result.drift_metrics
        print(
            f"  Drift vs GT: ATE RMSE={dm.ate_rmse_m:.4f}m "
            f"(med={dm.ate_median_m:.4f}m, max={dm.ate_max_m:.4f}m, "
            f"final={dm.final_drift_m:.4f}m) | "
            f"RPE trans={dm.rpe_trans_rmse_m:.4f}m, yaw={dm.rpe_yaw_rmse_deg:.2f}deg | "
            f"Yaw RMSE={dm.yaw_rmse_deg:.2f}deg"
        )
    if result.map_png_path is not None:
        print(f"Saved map PNG: {result.map_png_path}")
    if result.map_npz_path is not None:
        print(f"Saved map NPZ: {result.map_npz_path}")
    if result.trajectory_png_path is not None:
        print(f"Saved trajectory PNG: {result.trajectory_png_path}")
    if result.voxel_occupied_count > 0:
        print(
            f"  3D Voxels: occ={result.voxel_occupied_count}, "
            f"z_range=[{result.min_flight_z_m:.2f}, {result.max_flight_z_m:.2f}]m"
        )
    if result.voxel_ply_path is not None:
        print(f"Saved 3D voxel PLY: {result.voxel_ply_path}")
    if result.voxel_iso_png_path is not None:
        print(f"Saved 3D isometric PNG: {result.voxel_iso_png_path}")
    if result.colmap_dir is not None:
        print(f"Exported COLMAP dataset: {result.colmap_dir}")
    if result.bundle_dir is not None:
        print(f"Saved SLAM map bundle: {result.bundle_dir}")
    return 0


def _cmd_mission(args: argparse.Namespace) -> int:
    wp_list = None
    if args.waypoints:
        wp_list = [w.strip() for w in str(args.waypoints).split(",") if w.strip()]
    spawn_xyz = None
    if args.spawn_xyz:
        parts = [float(v.strip()) for v in str(args.spawn_xyz).split(",")]
        if len(parts) != 3:
            print("Error: --spawn-xyz must be 'x,y,z'.")
            return 2
        spawn_xyz = (parts[0], parts[1], parts[2])

    res = run_mission_demo(
        map_bundle_dir=args.map_bundle,
        mission_type=args.mission_type,
        gui=not args.headless,
        duration_sec=args.duration,
        speed_scale=args.speed,
        width=args.width,
        height=args.height,
        waypoint_names=wp_list,
        target_ids=(int(args.target_id),),
        target_room=args.target_room,
        kidnapped=args.kidnapped,
        spawn_xyz=spawn_xyz,
        spawn_yaw_deg=args.spawn_yaw_deg,
        pose_source=args.pose_source,
        enable_rth=not args.no_rth,
        output_dir=args.output_dir,
        wait_on_finish=not args.no_wait,
        sensor_noise=args.sensor_noise,
        enable_ekf=args.enable_ekf,
        battery_hover_sec=args.battery_sec,
        dynamic_obstacles=args.dynamic_obstacles,
        trajectory_mode=args.trajectory_mode,
    )
    reloc_str = "n/a"
    if res.kidnapped:
        if res.relocalized and res.relocalization_time_sec is not None:
            reloc_str = (
                f"OK in {res.relocalization_time_sec:.1f}s "
                f"(pos_err={res.relocalization_pos_err_m:.3f}m, "
                f"yaw_err={res.relocalization_yaw_err_deg:.1f}deg)"
            )
        else:
            reloc_str = "FAILED"
    ekf_tag = "+EKF" if res.ekf_enabled else ""
    print(
        f"Mission finished [{res.mission_type.value.upper()}{ekf_tag} / {res.layout}]: "
        f"state={res.final_state.value}, completed={res.completed}, "
        f"frames={res.total_frames}, collisions={res.collisions}, "
        f"reloc={reloc_str}, visited={list(res.waypoints_visited)}, "
        f"photos={len(res.photos_saved)}, "
        f"bat={res.battery_remaining_pct:.1f}% (low_rth={res.low_battery_rth_triggered}), "
        f"rth={res.returned_home} (home_err={res.home_error_m:.3f}m)"
    )
    if res.found_targets:
        for mid, tgt in res.found_targets.items():
            tx, ty, tz = tgt.world_xyz
            print(
                f"  Found ArUco ID:{mid} at ({tx:.2f}, {ty:.2f}, {tz:.2f})m "
                f"({tgt.sightings} sightings, best_depth={tgt.best_depth_m:.2f}m)"
            )
    if res.drift_metrics is not None:
        print(
            f"  Drift vs GT: ATE RMSE={res.drift_metrics.ate_rmse_m:.4f}m, "
            f"Yaw RMSE={res.drift_metrics.yaw_rmse_deg:.2f}deg"
        )
    if res.trajectory_metrics is not None:
        tm = res.trajectory_metrics
        print(
            f"  Smoothness: speed={tm.mean_speed_m_s:.2f}m/s, "
            f"rms_accel={tm.rms_accel_m_s2:.2f}m/s^2, "
            f"rms_jerk={tm.rms_jerk_m_s3:.2f}m/s^3, "
            f"stop_frac={tm.stop_fraction * 100:.1f}%, "
            f"CTE RMSE={tm.cte_rmse_m:.3f}m (max={tm.cte_max_m:.3f}m)"
        )
    if res.mission_map_png_path is not None:
        print(f"Saved mission map PNG: {res.mission_map_png_path}")
    if res.report_json_path is not None:
        print(f"Saved mission report JSON: {res.report_json_path}")
    return 0


def _cmd_colmap_verify(args: argparse.Namespace) -> int:
    if args.capture:
        exp = run_explore_demo(
            gui=False,
            layout=args.layout,
            duration_sec=args.duration,
            width=args.width,
            height=args.height,
            export_colmap_dir=args.dataset_dir,
            pose_source="gt",
            enable_rth=False,
        )
        print(
            f"Captured dataset: frames={exp.total_frames}, "
            f"coverage={exp.coverage_ratio * 100:.1f}%, "
            f"collisions={exp.collisions}, "
            f"keyframes={exp.keyframes_exported}"
        )

    cfg = ColmapVerifyConfig(
        mode=args.mode,
        max_num_features=args.max_features,
        refine_intrinsics=args.refine_intrinsics,
    )
    res = run_colmap_verification(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        config=cfg,
    )
    if res.triangulate is not None:
        tri = res.triangulate
        print(
            f"[Triangulate] reg={tri.num_registered_images}/{tri.num_input_images}, "
            f"points3D={tri.num_points3d}, "
            f"reproj={tri.mean_reprojection_error_px:.3f}px, "
            f"track={tri.mean_track_length:.2f}, "
            f"time={tri.elapsed_sec:.1f}s"
        )
        print(f"  PLY: {tri.ply_path}")
    if res.sfm is not None:
        sfm = res.sfm
        pm = sfm.pose_metrics
        print(
            f"[SfM] reg={sfm.num_registered_images}/{sfm.num_input_images} "
            f"({pm.registration_ratio * 100:.1f}%), "
            f"points3D={sfm.num_points3d}, "
            f"reproj={sfm.mean_reprojection_error_px:.3f}px, "
            f"track={sfm.mean_track_length:.2f}, "
            f"time={sfm.elapsed_sec:.1f}s"
        )
        if pm is not None:
            print(
                f"  Pose vs GT (Sim3 scale={pm.sim3_scale:.3f}): "
                f"ATE RMSE={pm.ate_rmse_m:.4f}m (med={pm.ate_median_m:.4f}m, "
                f"max={pm.ate_max_m:.4f}m), "
                f"Rot med={pm.rot_median_deg:.2f}deg (max={pm.rot_max_deg:.2f}deg)"
            )
        print(f"  PLY: {sfm.ply_path}")
    if res.comparison_png is not None:
        print(f"  Comparison plot: {res.comparison_png}")
    print(f"  Report JSON: {res.report_json}")
    return 0


def _cmd_video_preview(args: argparse.Namespace) -> int:
    try:
        calibration = CameraCalibration.load(args.calibration) if args.calibration else None
        rectifier = FrameRectifier(calibration, output_width=args.width, hfov_deg=args.hfov)
        source = open_video_source(
            args.source, rectifier, capture_size=args.capture_size, lock_focus=args.lock_focus
        )
        try:
            result = run_preview(source, gui=not args.headless, max_frames=args.max_frames)
        finally:
            source.close()
    except (OSError, ValueError, VideoSourceError) as exc:
        print(f"Error: {exc}")
        return 1
    size = "none" if result.size is None else f"{result.size[0]}x{result.size[1]}"
    print(
        f"Preview finished: frames={result.frames}, dropped={result.dropped}, "
        f"duration={result.duration_sec:.2f}s, size={size}, "
        f"intrinsics={'yes' if result.calibrated else 'no'}"
    )
    return 0


def _cmd_calibrate_camera(args: argparse.Namespace) -> int:
    try:
        source = open_video_source(
            args.source, capture_size=args.capture_size, lock_focus=args.lock_focus
        )
        try:
            calib = run_calibration(
                source,
                columns=args.columns,
                rows=args.rows,
                square_m=args.square_mm / 1000.0,
                target_views=args.views,
                gui=not args.headless,
            )
        finally:
            source.close()
        path = calib.save(args.output)
    except KeyboardInterrupt:
        print("Calibration cancelled.")
        return 1
    except (OSError, ValueError, VideoSourceError) as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Saved calibration: {path} (error={calib.rms_px:.3f}px, aim for under 0.5px)")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    source = None
    slam = None
    try:
        if args.source != "sim":
            calibration = CameraCalibration.load(args.calibration) if args.calibration else None
            guess = None
            if calibration is None and args.hfov is None:
                if args.source.lower() == "zr10":
                    calibration = SIYI_ZR10_CALIBRATION
                else:
                    guess = _DEFAULT_FOV_DEG  # a starting point that SLAM refines
            rectifier = FrameRectifier(
                calibration,
                output_width=args.width,
                hfov_deg=args.hfov,
                long_side_fov_deg=guess,
            )
            source = open_video_source(
                args.source, rectifier, capture_size=args.capture_size, lock_focus=args.lock_focus
            )
        with DashboardServer(args.host, args.port) as server:
            print(f"Dashboard: {server.url} (press Ctrl+C to stop)", flush=True)
            if not server.local_only:
                print("Warning: anyone who can reach this computer can watch.", flush=True)
            if not args.no_browser:
                webbrowser.open(server.url)
            if source is None:
                run_simulation(server, layout=args.layout, duration_sec=args.duration)
            else:
                name = args.source
                name = hide_credentials(name) if "://" in name else Path(name).name
                slam = MonocularSlam(
                    MonoSlamConfig(
                        refine_focal=calibration is None, background=source.is_live
                    )
                )
                run_video(
                    server, source, f"Camera {name}" if name.isdecimal() else name, slam
                )
            # Keep the final video frame and map on screen.
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        print("Dashboard stopped.")
    except (OSError, ValueError, VideoSourceError) as exc:
        print(f"Error: {exc}")
        return 1
    finally:
        if slam is not None:
            slam.close()
        if source is not None:
            source.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "env-check":
        return _cmd_env_check(args)
    if args.command == "pov-demo":
        return _cmd_pov_demo(args)
    if args.command == "explore":
        return _cmd_explore(args)
    if args.command == "mission":
        return _cmd_mission(args)
    if args.command == "colmap-verify":
        return _cmd_colmap_verify(args)
    if args.command == "video-preview":
        return _cmd_video_preview(args)
    if args.command == "calibrate-camera":
        return _cmd_calibrate_camera(args)
    if args.command == "ui":
        return _cmd_ui(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
