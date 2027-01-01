"""Command-line entry point for quadro-flies."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import numpy as np
from gym_pybullet_drones.utils.utils import sync

from quadro_flies.envs.room_aviary import RoomAviary
from quadro_flies.sim.demo_flight import run_demo_flight
from quadro_flies.sim.explore_demo import run_explore_demo
from quadro_flies.sim.pov_demo import run_pov_flow_demo, run_pov_manual_flight
from quadro_flies.utils.device import select_device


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
        choices=("default", "cluttered"),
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
    )
    print(
        f"Explore finished: frames={result.total_frames}, "
        f"state={result.final_state.value}, "
        f"coverage={result.coverage_ratio * 100:.1f}%, "
        f"collisions={result.collisions}, "
        f"completed={result.completed}, "
        f"keyframes={result.keyframes_exported}"
    )
    if result.map_png_path is not None:
        print(f"Saved map PNG: {result.map_png_path}")
    if result.map_npz_path is not None:
        print(f"Saved map NPZ: {result.map_npz_path}")
    if result.colmap_dir is not None:
        print(f"Exported COLMAP dataset: {result.colmap_dir}")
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
    parser.error(f"Unknown command: {args.command}")
    return 2
