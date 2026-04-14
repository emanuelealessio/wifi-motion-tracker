"""Motion detection from RSSI variance changes."""

from __future__ import annotations

import math
import time
from typing import Optional

from wifi_tracker.processing.rssi_processor import RSSIProcessor
from wifi_tracker.storage.models import MotionEvent


class MotionDetector:
    """Derive MotionEvents from RSSI variance changes.

    Algorithm
    ---------
    For each AP:
      1. If variance > motion_threshold AND
         |variance - prev_variance| > spike_threshold:
         → candidate motion event with confidence = tanh(var / threshold)
      2. Hysteresis: transition to "motion detected" only after
         *hysteresis_count* consecutive candidate triggers.
      3. A composite room-level score is computed as the weighted average of
         per-AP motion scores (weight = 1 / variance_std across APs, so
         APs with stable baseline contribute more).
    """

    def __init__(
        self,
        motion_threshold: float = 3.0,
        spike_threshold: float = 1.5,
        hysteresis_count: int = 2,
    ) -> None:
        self._threshold = motion_threshold
        self._spike = spike_threshold
        self._hysteresis = hysteresis_count

        self._prev_variance: dict[str, float] = {}
        self._trigger_count: dict[str, int] = {}
        self._motion_score: dict[str, float] = {}
        self._composite: float = 0.0
        self._motion_active: bool = False

    # ------------------------------------------------------------------
    def update(self, processor: RSSIProcessor) -> list[MotionEvent]:
        """Process latest processor state; return new MotionEvents (may be empty)."""
        events: list[MotionEvent] = []
        now = time.time()

        for bssid, variance in processor.all_variances().items():
            prev = self._prev_variance.get(bssid, variance)
            delta = abs(variance - prev)
            self._prev_variance[bssid] = variance

            triggered = (variance > self._threshold) and (delta > self._spike)

            if triggered:
                self._trigger_count[bssid] = self._trigger_count.get(bssid, 0) + 1
            else:
                self._trigger_count[bssid] = 0

            score = math.tanh(variance / max(self._threshold, 1e-6))
            self._motion_score[bssid] = score

            if self._trigger_count.get(bssid, 0) >= self._hysteresis:
                confidence = min(1.0, score)
                events.append(
                    MotionEvent(
                        timestamp=now,
                        ap_bssid=bssid,
                        variance=variance,
                        confidence=confidence,
                    )
                )

        self._composite = (
            sum(self._motion_score.values()) / len(self._motion_score)
            if self._motion_score else 0.0
        )
        self._motion_active = self._composite > 0.5

        return events

    # ------------------------------------------------------------------
    def composite_score(self) -> float:
        """Weighted average of per-AP motion scores → single 0–1 room score."""
        return self._composite

    def is_motion_detected(self) -> bool:
        """True if the composite score crossed the 0.5 threshold."""
        return self._motion_active

    def per_ap_scores(self) -> dict[str, float]:
        return dict(self._motion_score)
