"""Regression tests for bugs found while reviewing the milestone 3-7 stack."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from quadro_flies.control.mission_controller import (
    MissionConfig,
    MissionController,
    MissionState,
)
from quadro_flies.control.vacuum_explorer import VacuumExplorer
from quadro_flies.mapping.map_bundle import NamedWaypoint
from quadro_flies.mapping.occupancy_grid import OccupancyGrid
from quadro_flies.sim import explore_demo

DT = 1.0 / 30.0
CLEAR = SimpleNamespace(depth_m=np.full((60, 80), 3.0))
BLOCKED = SimpleNamespace(depth_m=np.full((60, 80), 0.4))


def _controller() -> tuple[MissionController, OccupancyGrid]:
    grid = OccupancyGrid()
    grid.log_odds[:] = -2.0
    ctl = MissionController(MissionConfig())
    ctl.reset([NamedWaypoint("study", (2.0, 0.0, 1.0))], home_xyz=(-2.0, 0.0, 1.0))
    return ctl, grid


def test_avoidance_does_not_mark_waypoint_visited() -> None:
    ctl, grid = _controller()
    pos = np.array([-2.0, 0.0, 1.0])
    for _ in range(3):
        ctl.step(CLEAR, pos, 0.0, grid, DT)
    assert ctl.step(BLOCKED, pos, 0.0, grid, DT).state == MissionState.AVOID_RECOVERY
    for _ in range(25):
        cmd = ctl.step(CLEAR, pos, 0.0, grid, DT)
    assert ctl.waypoints_visited == []
    assert cmd.state == MissionState.NAVIGATE_WAYPOINT
    assert cmd.active_waypoint_name == "study"

    ctl.step(CLEAR, np.array([2.0, 0.0, 1.0]), 0.0, grid, DT)
    assert ctl.waypoints_visited == ["study"]


def test_permanently_blocked_waypoint_is_skipped() -> None:
    ctl, grid = _controller()
    pos = np.array([-1.0, 0.0, 1.0])
    for _ in range(2000):
        # Depth reads blocked only while heading for the waypoint.
        frame = BLOCKED if ctl.state == MissionState.NAVIGATE_WAYPOINT else CLEAR
        ctl.step(frame, pos, 0.0, grid, DT)
        if ctl.state == MissionState.RETURN_HOME:
            break
    assert ctl.state == MissionState.RETURN_HOME
    assert ctl.waypoints_visited == []


def test_manual_to_auto_toggle_keeps_home_pad(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive the GUI loop without a display: M (manual), M (auto), Q (quit)."""
    real_aviary = explore_demo.RoomAviary
    monkeypatch.setattr(
        explore_demo, "RoomAviary", lambda gui, **kw: real_aviary(gui=False, **kw)
    )
    keys = iter([-1, ord("m"), -1, ord("m"), -1, ord("q")])
    monkeypatch.setattr(explore_demo.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(explore_demo.cv2, "waitKeyEx", lambda *_: next(keys))
    monkeypatch.setattr(explore_demo.cv2, "getWindowProperty", lambda *_: 1.0)
    monkeypatch.setattr(explore_demo.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(explore_demo.p, "getKeyboardEvents", lambda **_: {})
    monkeypatch.setattr(explore_demo, "sync", lambda *_: None)

    homes: list[tuple[float, float] | None] = []
    real_reset = VacuumExplorer.reset

    def _spy(self, initial_yaw=0.0, home_xy=None):
        homes.append(home_xy)
        real_reset(self, initial_yaw=initial_yaw, home_xy=home_xy)

    monkeypatch.setattr(VacuumExplorer, "reset", _spy)
    explore_demo.run_explore_demo(gui=True, layout="default")
    assert len(homes) == 2  # takeoff, then manual -> auto
    assert homes[0] is not None
    assert homes[1] == homes[0]
