"""Simulated LiPo battery and power-budget monitor for autonomous RTH.

Models hover baseline power, extra climb draw, slight descent savings, and
horizontal drag power. Continuously compares remaining energy against the
energy required to fly back home along the estimated return path distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatteryConfig:
    """Parameters for the simulated quadrotor battery and return-home reserve."""

    nominal_hover_sec: float = 240.0
    hover_power_w: float = 12.0
    climb_power_w_per_ms: float = 8.0
    descent_power_w_per_ms: float = -2.0
    horiz_drag_w_per_ms2: float = 3.5
    idle_power_w: float = 0.5
    reserve_soc: float = 0.12
    return_safety_margin: float = 1.45
    dock_time_sec: float = 6.0
    cruise_speed_m_s: float = 0.70
    climb_speed_m_s: float = 0.45
    cell_v_full: float = 4.20
    cell_v_empty: float = 3.30


@dataclass(frozen=True)
class BatteryState:
    """Telemetry snapshot emitted on each battery monitor tick."""

    soc: float
    remaining_pct: float
    remaining_wh: float
    capacity_wh: float
    instant_power_w: float
    voltage_v: float
    estimated_return_wh: float
    should_return_home: bool
    depleted: bool
    low_battery_triggered: bool


class BatteryMonitor:
    """Energy budget monitor that triggers low-battery Return-to-Home."""

    def __init__(self, config: BatteryConfig | None = None) -> None:
        self.config = config or BatteryConfig()
        self.capacity_wh = (
            float(self.config.hover_power_w) * float(self.config.nominal_hover_sec) / 3600.0
            if self.config.nominal_hover_sec > 0.0
            else 0.0
        )
        self._remaining_wh = self.capacity_wh
        self._low_battery_triggered = False

    def reset(self) -> None:
        """Recharge battery to 100% and clear low-battery latch."""
        self._remaining_wh = self.capacity_wh
        self._low_battery_triggered = False

    @property
    def enabled(self) -> bool:
        """Return True when battery simulation is active."""
        return self.config.nominal_hover_sec > 0.0 and self.capacity_wh > 0.0

    def estimate_return_energy_wh(
        self,
        path_length_m: float,
        climb_m: float = 0.0,
    ) -> float:
        """Estimate energy (Wh) needed to fly ``path_length_m`` home and dock."""
        c = self.config
        v_cruise = max(0.15, float(c.cruise_speed_m_s))
        v_climb = max(0.15, float(c.climb_speed_m_s))
        t_horiz = max(0.0, float(path_length_m)) / v_cruise
        p_cruise = float(c.hover_power_w) + float(c.horiz_drag_w_per_ms2) * (v_cruise * v_cruise)
        t_climb = max(0.0, float(climb_m)) / v_climb
        p_climb = float(c.hover_power_w) + float(c.climb_power_w_per_ms) * v_climb
        base_wh = (
            t_horiz * p_cruise + t_climb * p_climb + float(c.dock_time_sec) * float(c.hover_power_w)
        ) / 3600.0
        return base_wh * float(c.return_safety_margin)

    def _voltage_from_soc(self, soc: float) -> float:
        s = max(0.0, min(1.0, float(soc)))
        c = self.config
        return float(c.cell_v_empty) + (float(c.cell_v_full) - float(c.cell_v_empty)) * (
            0.15 * s + 0.85 * (s**0.55)
        )

    def step(
        self,
        vel_world: np.ndarray,
        dt: float,
        return_path_length_m: float,
        return_climb_m: float = 0.0,
        is_docked: bool = False,
    ) -> BatteryState:
        """Advance battery discharge by ``dt`` seconds and evaluate RTH trigger."""
        if not self.enabled:
            return BatteryState(
                soc=1.0,
                remaining_pct=100.0,
                remaining_wh=0.0,
                capacity_wh=0.0,
                instant_power_w=0.0,
                voltage_v=float(self.config.cell_v_full),
                estimated_return_wh=0.0,
                should_return_home=False,
                depleted=False,
                low_battery_triggered=False,
            )

        c = self.config
        dt_s = max(0.0, float(dt))
        vel = np.asarray(vel_world, dtype=np.float64).reshape(3)
        if is_docked:
            power_w = float(c.idle_power_w)
        else:
            vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
            power_w = max(
                0.65 * float(c.hover_power_w),
                float(c.hover_power_w)
                + float(c.climb_power_w_per_ms) * max(0.0, vz)
                + float(c.descent_power_w_per_ms) * max(0.0, -vz)
                + float(c.horiz_drag_w_per_ms2) * (vx * vx + vy * vy),
            )

        self._remaining_wh = max(0.0, self._remaining_wh - power_w * dt_s / 3600.0)
        soc = self._remaining_wh / self.capacity_wh
        est_ret_wh = self.estimate_return_energy_wh(return_path_length_m, return_climb_m)
        reserve_wh = float(c.reserve_soc) * self.capacity_wh
        if not is_docked and (
            self._remaining_wh <= (est_ret_wh + reserve_wh) or soc <= float(c.reserve_soc)
        ):
            self._low_battery_triggered = True

        return BatteryState(
            soc=soc,
            remaining_pct=soc * 100.0,
            remaining_wh=self._remaining_wh,
            capacity_wh=self.capacity_wh,
            instant_power_w=power_w,
            voltage_v=self._voltage_from_soc(soc),
            estimated_return_wh=est_ret_wh,
            should_return_home=bool(self._low_battery_triggered),
            depleted=bool(self._remaining_wh <= 0.0),
            low_battery_triggered=bool(self._low_battery_triggered),
        )
