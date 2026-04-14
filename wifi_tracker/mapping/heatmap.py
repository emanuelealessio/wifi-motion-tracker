"""Matplotlib heatmap renderer for static and multi-panel figures."""

from __future__ import annotations

from typing import Optional

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from wifi_tracker.mapping.room_map import RoomMap
from wifi_tracker.storage.models import MotionEvent


class HeatmapRenderer:
    """Render room heatmaps from intensity grids produced by RoomMap."""

    def __init__(self, room_map: RoomMap) -> None:
        self.room = room_map

    # ------------------------------------------------------------------
    def render(
        self,
        intensity_grid: np.ndarray,
        title: str = "WiFi Motion Heatmap",
        colormap: str = "hot",
        show_aps: bool = True,
        motion_events: Optional[list[MotionEvent]] = None,
        output_path: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> plt.Figure:
        """Create a room heatmap figure.

        Parameters
        ----------
        intensity_grid : np.ndarray (rows × cols)
        title : figure title
        colormap : matplotlib colormap name
        show_aps : draw AP position markers
        motion_events : optional list of MotionEvent with (x, y) to overlay
        output_path : if given, save PNG there instead of returning
        vmin/vmax : colormap range (auto if None)
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        extent = [0, self.room.width_m, 0, self.room.height_m]
        im = ax.imshow(
            np.flipud(intensity_grid),   # flip so y=0 is at bottom
            cmap=colormap,
            extent=extent,
            aspect="equal",
            interpolation="bilinear",
            vmin=vmin,
            vmax=vmax,
            origin="upper",
        )

        # Room boundary
        rect = mpatches.Rectangle(
            (0, 0), self.room.width_m, self.room.height_m,
            linewidth=2, edgecolor="white", facecolor="none"
        )
        ax.add_patch(rect)

        # AP markers
        if show_aps and self.room.ap_configs:
            for ap in self.room.ap_configs:
                ax.plot(ap.x, ap.y, marker="^", color="cyan",
                        markersize=12, markeredgecolor="black", zorder=5)
                ax.annotate(
                    ap.ssid or ap.bssid[-5:],
                    (ap.x, ap.y),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                    color="cyan",
                )

        # Motion event markers
        if motion_events:
            xs = [e.x for e in motion_events if e.x is not None]
            ys = [e.y for e in motion_events if e.y is not None]
            if xs:
                ax.scatter(xs, ys, c="lime", s=60, zorder=6,
                           edgecolors="black", linewidths=0.5,
                           label="Detected motion")
                ax.legend(loc="upper right", fontsize=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Motion Intensity", fontsize=10)

        ax.set_xlabel("X (m)", fontsize=11)
        ax.set_ylabel("Y (m)", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlim(0, self.room.width_m)
        ax.set_ylim(0, self.room.height_m)

        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        return fig

    # ------------------------------------------------------------------
    def render_multi_panel(
        self,
        cumulative_grid: np.ndarray,
        rssi_grid: np.ndarray,
        rssi_history: dict[str, list[float]],
        motion_scores: list[float],
        motion_events: Optional[list[MotionEvent]] = None,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """4-panel summary figure.

        Top-left   : cumulative motion heatmap
        Top-right  : signal strength field (IDW RSSI)
        Bottom-left: per-AP RSSI time series (line chart)
        Bottom-right: composite motion score over time (bar chart)
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        extent = [0, self.room.width_m, 0, self.room.height_m]

        # ── top-left: cumulative motion ────────────────────────────────
        ax = axes[0, 0]
        im = ax.imshow(
            np.flipud(cumulative_grid), cmap="hot", extent=extent,
            aspect="equal", interpolation="bilinear", origin="upper",
        )
        self._add_ap_markers(ax)
        if motion_events:
            xs = [e.x for e in motion_events if e.x is not None]
            ys = [e.y for e in motion_events if e.y is not None]
            if xs:
                ax.scatter(xs, ys, c="lime", s=40, zorder=6, edgecolors="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Intensity")
        ax.set_title("Cumulative Motion Heatmap")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        # ── top-right: signal strength ─────────────────────────────────
        ax = axes[0, 1]
        im2 = ax.imshow(
            np.flipud(rssi_grid), cmap="viridis", extent=extent,
            aspect="equal", interpolation="bilinear", origin="upper",
        )
        self._add_ap_markers(ax)
        fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04).set_label("RSSI (dBm)")
        ax.set_title("Signal Strength Field")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        # ── bottom-left: RSSI time series ──────────────────────────────
        ax = axes[1, 0]
        for bssid, history in rssi_history.items():
            label = bssid[-8:]
            ax.plot(history, label=label, linewidth=1)
        ax.set_title("Per-AP RSSI over Time")
        ax.set_xlabel("Scan #")
        ax.set_ylabel("RSSI (dBm)")
        if rssi_history:
            ax.legend(loc="lower right", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # ── bottom-right: composite motion score ──────────────────────
        ax = axes[1, 1]
        if motion_scores:
            ax.bar(range(len(motion_scores)), motion_scores,
                   color="orangered", alpha=0.7, width=1.0)
            ax.axhline(0.5, color="white", linestyle="--",
                       linewidth=1, label="Motion threshold")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
        ax.set_title("Composite Motion Score")
        ax.set_xlabel("Scan #")
        ax.set_ylabel("Score (0–1)")
        ax.grid(True, alpha=0.3)

        fig.suptitle("WiFi Motion Tracker — Session Summary", fontsize=15,
                     fontweight="bold")
        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        return fig

    # ------------------------------------------------------------------
    def _add_ap_markers(self, ax) -> None:
        for ap in self.room.ap_configs:
            ax.plot(ap.x, ap.y, marker="^", color="cyan",
                    markersize=10, markeredgecolor="black", zorder=5)
