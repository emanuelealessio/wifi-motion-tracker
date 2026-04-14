"""RoomMap: coordinate system, grid generation, and intensity calculations."""

from __future__ import annotations

import math

import numpy as np

from wifi_tracker.config import APConfig, AppConfig


class RoomMap:
    """Coordinate system and grid for a physical room.

    Origin (0, 0) is the bottom-left corner.
    Grid cells index (row, col) correspond to (y_m, x_m) coordinates.

    Parameters
    ----------
    config : AppConfig
        Full application config; room dimensions and AP positions are read here.
    """

    def __init__(self, config: AppConfig) -> None:
        self.width_m = config.room.width_m
        self.height_m = config.room.height_m
        self.res = config.room.grid_resolution_m
        self.ap_configs: list[APConfig] = config.access_points

        self.cols = max(1, int(self.width_m / self.res))
        self.rows = max(1, int(self.height_m / self.res))

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def empty_grid(self) -> np.ndarray:
        return np.zeros((self.rows, self.cols), dtype=float)

    def meters_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Convert room coordinates (m) to (row, col) grid indices."""
        col = int(x_m / self.res)
        row = int(y_m / self.res)
        col = max(0, min(self.cols - 1, col))
        row = max(0, min(self.rows - 1, row))
        return row, col

    def grid_to_meters(self, row: int, col: int) -> tuple[float, float]:
        """Convert grid indices back to room coordinates (centre of cell)."""
        x = (col + 0.5) * self.res
        y = (row + 0.5) * self.res
        return x, y

    # ------------------------------------------------------------------
    # Grid builders
    # ------------------------------------------------------------------

    def signal_strength_grid(self, ap_readings: dict[str, float]) -> np.ndarray:
        """IDW-interpolated RSSI grid from current AP RSSI readings.

        Parameters
        ----------
        ap_readings : {bssid: rssi_dbm}

        Returns
        -------
        np.ndarray of shape (rows, cols) with interpolated dBm values.
        Cells are 0.0 when no configured AP is visible.
        """
        # Map bssid → (x, y, rssi) for APs that have a known position
        anchors: list[tuple[float, float, float]] = []
        for ap in self.ap_configs:
            rssi = ap_readings.get(ap.bssid)
            if rssi is not None:
                anchors.append((ap.x, ap.y, rssi))

        if not anchors:
            return self.empty_grid()

        grid = self.empty_grid()
        weight_grid = self.empty_grid()

        for ap_x, ap_y, rssi in anchors:
            for row in range(self.rows):
                for col in range(self.cols):
                    cx, cy = self.grid_to_meters(row, col)
                    d = math.hypot(cx - ap_x, cy - ap_y)
                    d = max(d, 0.1)
                    w = 1.0 / (d ** 2)
                    grid[row, col] += w * rssi
                    weight_grid[row, col] += w

        nonzero = weight_grid > 0
        grid[nonzero] /= weight_grid[nonzero]
        return grid

    def motion_intensity_grid(self, variance_map: dict[str, float]) -> np.ndarray:
        """Gaussian-splat motion intensity from per-AP variance.

        Each AP contributes a 2D Gaussian blob centred at its position,
        scaled by its RSSI variance.  Cells near APs with high variance
        (i.e. lots of signal change → motion nearby) are brightest.

        Parameters
        ----------
        variance_map : {bssid: variance_value}

        Returns
        -------
        np.ndarray (rows, cols), values in [0, 1].
        """
        if not variance_map or not self.ap_configs:
            return self.empty_grid()

        max_var = max(variance_map.values()) if variance_map else 1.0
        max_var = max(max_var, 1e-6)

        grid = self.empty_grid()

        for ap in self.ap_configs:
            var = variance_map.get(ap.bssid, 0.0)
            if var <= 0:
                continue

            # Sigma of the Gaussian blob: wider when variance is high
            sigma = 0.5 + 2.5 * math.sqrt(var / max_var)   # metres: 0.5 – 3.0 m

            ap_row, ap_col = self.meters_to_grid(ap.x, ap.y)

            # Only compute within ±3σ to avoid full-grid scan on every AP
            radius_cells = int(math.ceil(3 * sigma / self.res))

            for drow in range(-radius_cells, radius_cells + 1):
                for dcol in range(-radius_cells, radius_cells + 1):
                    row = ap_row + drow
                    col = ap_col + dcol
                    if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
                        continue
                    cx, cy = self.grid_to_meters(row, col)
                    dx = cx - ap.x
                    dy = cy - ap.y
                    gauss = math.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2))
                    grid[row, col] += var * gauss

        # Normalize to [0, 1]
        g_max = grid.max()
        if g_max > 0:
            grid /= g_max
        return grid

    def accumulate(
        self,
        grid: np.ndarray,
        new_grid: np.ndarray,
        alpha: float = 0.1,
    ) -> np.ndarray:
        """EMA temporal accumulation: (1-alpha)*grid + alpha*new_grid.

        Produces a smooth "motion trail" that fades old frames gradually.
        """
        return (1.0 - alpha) * grid + alpha * new_grid
