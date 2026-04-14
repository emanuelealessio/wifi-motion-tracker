"""Real-time animated heatmap using matplotlib FuncAnimation."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional, Tuple

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from wifi_tracker.mapping.room_map import RoomMap
from wifi_tracker.storage.models import MotionEvent

logger = logging.getLogger(__name__)

# Data frame passed from scan thread to animation thread
_FrameT = Tuple[np.ndarray, list[MotionEvent], float]  # (grid, events, score)


class LiveView:
    """Real-time animated heatmap driven by a background scan loop.

    Thread model
    ------------
    - Main thread runs ``start()`` which calls ``plt.show()`` (blocking).
    - Caller runs the scan loop in a worker thread and calls ``push()`` with
      each new (intensity_grid, motion_events, composite_score) tuple.
    - FuncAnimation drains the queue on each frame interval.

    Parameters
    ----------
    room_map : RoomMap
    update_interval_ms : int
        Animation frame interval in milliseconds.
    colormap : str
        Matplotlib colormap for the heatmap.
    no_gui : bool
        When True, write PNG frames to *frame_dir* instead of displaying.
    frame_dir : str
        Directory for PNG frames when *no_gui* is True.
    """

    def __init__(
        self,
        room_map: RoomMap,
        update_interval_ms: int = 2000,
        colormap: str = "hot",
        no_gui: bool = False,
        frame_dir: str = "./data/maps/live",
    ) -> None:
        self.room = room_map
        self._interval_ms = update_interval_ms
        self._colormap = colormap
        self._no_gui = no_gui
        self._frame_dir = frame_dir
        self._queue: queue.Queue[_FrameT] = queue.Queue(maxsize=10)
        self._stop_event = threading.Event()
        self._frame_count = 0
        self._anim: Optional[animation.FuncAnimation] = None

        if no_gui:
            import os
            os.makedirs(frame_dir, exist_ok=True)
            matplotlib.use("Agg")

        self._fig, self._axes = plt.subplots(1, 2, figsize=(14, 6))
        self._setup_axes()

        extent = [0, room_map.width_m, 0, room_map.height_m]
        empty = room_map.empty_grid()

        self._im = self._axes[0].imshow(
            np.flipud(empty), cmap=self._colormap,
            extent=extent, aspect="equal",
            interpolation="bilinear",
            vmin=0.0, vmax=1.0, origin="upper",
        )
        self._score_bars = None
        self._score_history: list[float] = []

    def _setup_axes(self) -> None:
        extent = [0, self.room.width_m, 0, self.room.height_m]

        ax = self._axes[0]
        ax.set_xlim(0, self.room.width_m)
        ax.set_ylim(0, self.room.height_m)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Motion Intensity (live)")

        ax2 = self._axes[1]
        ax2.set_xlim(0, 60)
        ax2.set_ylim(0, 1)
        ax2.set_xlabel("Scan #")
        ax2.set_ylabel("Composite motion score")
        ax2.set_title("Motion Score (live)")
        ax2.axhline(0.5, color="red", linestyle="--", linewidth=1,
                    label="threshold")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        for ap in self.room.ap_configs:
            ax.plot(ap.x, ap.y, marker="^", color="cyan",
                    markersize=10, markeredgecolor="black", zorder=5)

        self._fig.tight_layout()

    # ------------------------------------------------------------------
    def push(self, grid: np.ndarray, events: list[MotionEvent], score: float) -> None:
        """Non-blocking push of a new data frame from the scan thread."""
        try:
            self._queue.put_nowait((grid, events, score))
        except queue.Full:
            # Drop oldest frame if queue is full
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait((grid, events, score))

    def start(self, data_callback: Optional[Callable] = None) -> None:
        """Start the animation loop.

        If *data_callback* is provided it is called each frame (signature:
        ``callback() → (grid, events, score)``); otherwise the internal queue
        is drained.  This method blocks until the window is closed or
        ``stop()`` is called.
        """
        def _update(frame_num: int):
            return self._update_frame(frame_num, data_callback)

        self._anim = animation.FuncAnimation(
            self._fig,
            _update,
            interval=self._interval_ms,
            blit=False,
            cache_frame_data=False,
        )

        if self._no_gui:
            # Run N frames and save to disk
            for i in range(300):   # cap at 300 frames in no-gui mode
                if self._stop_event.is_set():
                    break
                self._update_frame(i, data_callback)
                self._fig.savefig(
                    f"{self._frame_dir}/frame_{i:05d}.png",
                    dpi=100, bbox_inches="tight",
                )
        else:
            try:
                plt.show()
            except KeyboardInterrupt:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._anim:
            self._anim.event_source.stop()

    # ------------------------------------------------------------------
    def _update_frame(
        self, frame_num: int, callback: Optional[Callable]
    ) -> list:
        """Animation update callback — redraws imshow in-place."""
        try:
            if callback:
                frame = callback()
            else:
                frame = self._queue.get_nowait()
        except queue.Empty:
            return []

        grid, events, score = frame
        self._im.set_data(np.flipud(grid))

        # Update score history
        self._score_history.append(score)
        ax2 = self._axes[1]
        ax2.cla()
        ax2.set_ylim(0, 1)
        ax2.set_xlabel("Scan #")
        ax2.set_ylabel("Composite motion score")
        ax2.set_title("Motion Score (live)")
        ax2.axhline(0.5, color="red", linestyle="--", linewidth=1)
        ax2.grid(True, alpha=0.3)
        history = self._score_history[-60:]   # last 60 frames
        ax2.bar(range(len(history)), history, color="orangered",
                alpha=0.7, width=1.0)

        self._frame_count += 1
        return [self._im]
