"""Tests for mapping/visualization modules."""

from __future__ import annotations

import numpy as np
import pytest

from wifi_tracker.mapping.room_map import RoomMap


class TestRoomMap:
    def test_grid_shape(self, app_config):
        room = RoomMap(app_config)
        g = room.empty_grid()
        # 10m / 0.5m = 20 cols, 8m / 0.5m = 16 rows
        assert g.shape == (16, 20)
        assert g.dtype == float

    def test_meters_to_grid_origin(self, app_config):
        room = RoomMap(app_config)
        row, col = room.meters_to_grid(0.0, 0.0)
        assert row == 0
        assert col == 0

    def test_meters_to_grid_clamped(self, app_config):
        room = RoomMap(app_config)
        row, col = room.meters_to_grid(999.0, 999.0)
        assert row == room.rows - 1
        assert col == room.cols - 1

    def test_grid_to_meters_roundtrip(self, app_config):
        room = RoomMap(app_config)
        x_m, y_m = 3.0, 2.0
        row, col = room.meters_to_grid(x_m, y_m)
        rx, ry = room.grid_to_meters(row, col)
        assert abs(rx - x_m) < room.res
        assert abs(ry - y_m) < room.res

    def test_signal_strength_grid_empty_when_no_aps(self, app_config):
        room = RoomMap(app_config)
        grid = room.signal_strength_grid({})
        assert grid.sum() == 0.0

    def test_signal_strength_grid_nonzero_with_readings(self, app_config):
        room = RoomMap(app_config)
        ap_readings = {
            "aa:bb:cc:dd:ee:01": -55.0,
            "aa:bb:cc:dd:ee:02": -70.0,
            "aa:bb:cc:dd:ee:03": -65.0,
        }
        grid = room.signal_strength_grid(ap_readings)
        assert grid.max() != 0.0
        assert grid.shape == room.empty_grid().shape

    def test_motion_intensity_grid_normalized(self, app_config):
        room = RoomMap(app_config)
        variance_map = {
            "aa:bb:cc:dd:ee:01": 5.0,
            "aa:bb:cc:dd:ee:02": 2.0,
            "aa:bb:cc:dd:ee:03": 3.5,
        }
        grid = room.motion_intensity_grid(variance_map)
        assert grid.max() <= 1.0 + 1e-9
        assert grid.min() >= 0.0

    def test_motion_intensity_zero_variance(self, app_config):
        room = RoomMap(app_config)
        variance_map = {
            "aa:bb:cc:dd:ee:01": 0.0,
            "aa:bb:cc:dd:ee:02": 0.0,
        }
        grid = room.motion_intensity_grid(variance_map)
        assert grid.sum() == pytest.approx(0.0)

    def test_accumulate_converges(self, app_config):
        room = RoomMap(app_config)
        acc = room.empty_grid()
        new_frame = np.ones_like(acc)
        for _ in range(100):
            acc = room.accumulate(acc, new_frame, alpha=0.1)
        # After many steps, accumulated grid should approach 1.0
        assert acc.mean() > 0.9

    def test_accumulate_fades(self, app_config):
        room = RoomMap(app_config)
        acc = np.ones(room.empty_grid().shape)
        zero_frame = room.empty_grid()
        for _ in range(50):
            acc = room.accumulate(acc, zero_frame, alpha=0.1)
        assert acc.mean() < 0.1


class TestHeatmapRenderer:
    def test_render_returns_figure(self, app_config):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from wifi_tracker.mapping.room_map import RoomMap
        from wifi_tracker.mapping.heatmap import HeatmapRenderer

        room = RoomMap(app_config)
        renderer = HeatmapRenderer(room)
        grid = np.random.rand(room.rows, room.cols)

        fig = renderer.render(grid, title="Test")
        assert fig is not None
        plt.close("all")

    def test_render_saves_png(self, app_config, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        from wifi_tracker.mapping.room_map import RoomMap
        from wifi_tracker.mapping.heatmap import HeatmapRenderer

        room = RoomMap(app_config)
        renderer = HeatmapRenderer(room)
        grid = np.zeros((room.rows, room.cols))

        out = str(tmp_path / "test_heatmap.png")
        renderer.render(grid, output_path=out)
        assert (tmp_path / "test_heatmap.png").exists()
