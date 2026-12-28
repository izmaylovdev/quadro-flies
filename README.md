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
