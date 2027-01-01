# quadro-flies

Autonomous indoor quadrotor navigation experiments built on [`gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones) with PyBullet physics and Gymnasium RL interfaces.

## Roadmap

1. **Simulation baseline** — reproducible Ubuntu + macOS setup, PID takeoff/waypoint demo, and custom `RoomAviary` obstacle environment.
2. **Obstacle-room RL** — reward shaping, raycast/depth observations, and PPO training via `stable-baselines3` / PyTorch.
3. **Robustness & vision** — domain randomization, moving obstacles, and onboard camera policies.
4. **Performance & sim-to-real** — optional `C++`/`Rust` native modules (`pybind11`/`PyO3`) and real hardware deployment.

---

## Setup

### macOS (Apple Silicon M1–M4 & Intel) — Recommended via `conda-forge`

PyPI does not ship prebuilt macOS `arm64` wheels for `pybullet`, and building from source with Apple Clang often fails. Using `conda-forge` installs prebuilt native `pybullet` binaries with zero compilation:

```bash
conda env create -f environment.yml
conda activate quadro-flies
pip install -e ".[all]"
```

*(Optional for future video recording: `brew install ffmpeg`.)*

<details>
<summary>macOS pure-venv fallback (if not using Conda)</summary>

```bash
xcode-select --install
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
CFLAGS="-Dfdopen=fdopen" pip install pybullet --no-cache-dir
pip install -e ".[all]"
```
</details>

### Ubuntu / Linux

With standard `venv` + `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[all]"
```

*(On Ubuntu, ensure `build-essential` and `python3-dev` are installed if `pybullet` compiles from source. You can also use `conda env create -f environment.yml` on Linux if preferred.)*

---

## Quickstart

```bash
# 3D PyBullet GUI demo: PID takeoff, hover, and square waypoint flight
quadro-flies demo

# Custom indoor obstacle room check (prints device, spaces, and rollout metrics)
quadro-flies env-check

# Headless runs (no GUI window required)
quadro-flies demo --headless --duration 2.0
quadro-flies env-check --headless --steps 60

# Run tests and linter
pytest -v
ruff check src tests
```

You can also invoke the CLI via `python -m quadro_flies <subcommand>`.

---

## Live Dashboard

Watch the video and the map being built, side by side in a browser:

```bash
quadro-flies ui                       # autonomous flight in the simulator, video + map
quadro-flies ui 0                     # webcam, video + sparse map
quadro-flies ui rtsp://host:554/live  # any other source from "Real Cameras" below
```

In the 3D map, drag to rotate, scroll to zoom, and right-drag (or Shift-drag) to move. Touch and the
keyboard (arrows, `+`, `-`, `0`) work too.

The page is only reachable from this computer. `--host 0.0.0.0` opens it to the network, with no
password.

Real cameras are mapped from plain video with classical monocular SLAM (corner tracking, bundle
adjustment, ORB place recognition; no ML and no depth sensor):

- **Start by moving the camera slowly sideways.** Turning on the spot gives no depth, so it can't
  start or extend the map.
- **Scale is arbitrary.** Shape and proportions are right, but one camera can't measure meters.
- **Blank walls give no points**, so the map is a point cloud, not free space a drone can plan in.
- **Keep the zoom fixed and calibrate the lens.** A wrong lens makes turning look like travelling
  and produces a convincing but false map. `zr10` uses built-in values for the lens zoomed fully
  out; for other cameras pass `--calibration`. Without one, the field of view starts from `--hfov`
  and is refined a little, and lens distortion is ignored.
- If tracking is lost, point the camera back at a place it has already mapped. Otherwise a new,
  separate map piece starts after about a second, and a recording ends by showing the largest.
- A phone video works as it is, upright or sideways. Bare walls and fast turns lose tracking.

---

## Real Cameras

Preview a webcam, recorded video, or IP camera exactly as vision code will receive it:

```bash
quadro-flies video-preview 0                                # webcam number, or /dev/videoN
quadro-flies video-preview flight.mp4                       # every frame, in order
quadro-flies video-preview rtsp://user:pass@host:554/live   # IP camera, newest frame only
quadro-flies video-preview zr10                             # SIYI ZR10 at its default address
```

Calibrate each camera once per resolution and zoom level, using a printed chessboard with 9x6
inner corners, then pass the result to the preview to remove lens distortion:

```bash
quadro-flies calibrate-camera 0 --capture-size 1280x720 --output calibration/webcam.json
quadro-flies video-preview 0 --capture-size 1280x720 --calibration calibration/webcam.json --width 320
```

These sources provide RGB only. `quadro-flies ui` maps them with monocular SLAM; the RGB-D SLAM and
the autonomous explorer still need depth.

---

## Cross-Platform Notes

- **macOS Retina blank window:** If the PyBullet GUI opens blank/white on a HiDPI display, slightly resize the window once to trigger a redraw.
- **Main-thread GUI rule:** On macOS, Cocoa/OpenGL requires all `gui=True` PyBullet windows and simulation loops to run on the main thread. Headless runs (`--headless` / `gui=False`) use `p.DIRECT`.
- **Compute device helper:** Use `quadro_flies.utils.select_device("auto")` in training scripts to automatically pick `cuda` (Linux/NVIDIA), `mps` (macOS Apple Silicon), or `cpu`.

---

## Repository Layout

```text
quadro-flies/
├── .gitattributes
├── .gitignore
├── environment.yml              # Cross-platform conda-forge spec (prebuilt pybullet)
├── pyproject.toml               # Single source of truth for deps & CLI entry point
├── README.md
├── src/
│   └── quadro_flies/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py               # `quadro-flies demo` / `env-check`
│       ├── envs/
│       │   ├── __init__.py
│       │   └── room_aviary.py   # Custom BaseRLAviary obstacle room (ActionType.VEL)
│       ├── sim/
│       │   ├── __init__.py
│       │   └── demo_flight.py   # CtrlAviary + DSLPIDControl demo
│       └── utils/
│           ├── __init__.py
│           └── device.py        # CUDA / MPS / CPU selector
└── tests/
    └── test_smoke.py            # Headless pytest smoke suite
```
