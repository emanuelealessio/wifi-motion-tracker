"""Position estimation from multi-AP RSSI.

Two strategies:
- TrilaterationPositioner  — needs ≥3 APs with known physical positions.
- FingerprintPositioner    — k-NN matching against a calibration database.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from wifi_tracker.config import APConfig
from wifi_tracker.storage.models import APReading


# ---------------------------------------------------------------------------
# Trilateration
# ---------------------------------------------------------------------------

class TrilaterationPositioner:
    """Estimate (x, y) using weighted least-squares trilateration.

    Path-loss model:  d = 10^((TxPower - RSSI) / (10 * n))

    The optimisation uses scipy if available (Nelder-Mead); otherwise it
    falls back to a weighted centroid (less accurate but dependency-free).
    """

    def __init__(
        self,
        ap_configs: list[APConfig],
        path_loss_exponent: float = 2.5,
    ) -> None:
        self._aps = {ap.bssid: ap for ap in ap_configs}
        self._n = path_loss_exponent

    def estimate(self, readings: list[APReading]) -> Optional[tuple[float, float]]:
        """Return (x_m, y_m) or None if fewer than 3 configured APs are visible."""
        anchors = []
        distances = []

        for r in readings:
            ap = self._aps.get(r.bssid)
            if ap is None:
                continue
            d = self._rssi_to_distance(r.rssi_dbm, ap.tx_power_dbm)
            anchors.append((ap.x, ap.y))
            distances.append(d)

        if len(anchors) < 3:
            return None

        return self._solve(anchors, distances)

    # Reference path loss at 1 m for 2.4 GHz — must match mock_scanner._PL_REF_1M
    _PL_REF_1M = 40.0

    def _rssi_to_distance(self, rssi: float, tx_power: float) -> float:
        """Convert RSSI (dBm) to estimated distance (m) using path-loss model.

        Inverse of: RSSI = TxPower - PL_REF - 10·n·log10(d)
        → d = 10^((TxPower - PL_REF - RSSI) / (10·n))
        """
        exp = (tx_power - self._PL_REF_1M - rssi) / (10.0 * self._n)
        return max(0.1, 10 ** exp)

    def _solve(
        self,
        anchors: list[tuple[float, float]],
        distances: list[float],
    ) -> tuple[float, float]:
        try:
            from scipy.optimize import minimize
            x0 = [
                sum(a[0] for a in anchors) / len(anchors),
                sum(a[1] for a in anchors) / len(anchors),
            ]
            result = minimize(
                self._wls_objective,
                x0,
                args=(anchors, distances),
                method="Nelder-Mead",
                options={"xatol": 0.01, "fatol": 0.01, "maxiter": 1000},
            )
            return float(result.x[0]), float(result.x[1])
        except ImportError:
            return self._weighted_centroid(anchors, distances)

    def _wls_objective(
        self,
        pos: list[float],
        anchors: list[tuple[float, float]],
        distances: list[float],
    ) -> float:
        """Sum of squared weighted residuals (weight = 1/d²)."""
        total = 0.0
        for (ax, ay), d_est in zip(anchors, distances):
            d_meas = math.hypot(pos[0] - ax, pos[1] - ay)
            w = 1.0 / max(d_est ** 2, 0.01)
            total += w * (d_meas - d_est) ** 2
        return total

    def _weighted_centroid(
        self,
        anchors: list[tuple[float, float]],
        distances: list[float],
    ) -> tuple[float, float]:
        """Fallback: inverse-distance-weighted centroid."""
        weights = [1.0 / max(d, 0.1) for d in distances]
        total_w = sum(weights)
        x = sum(w * a[0] for w, a in zip(weights, anchors)) / total_w
        y = sum(w * a[1] for w, a in zip(weights, anchors)) / total_w
        return x, y


# ---------------------------------------------------------------------------
# Fingerprinting
# ---------------------------------------------------------------------------

class FingerprintPositioner:
    """k-NN fingerprint matching against a calibration database.

    Calibration: collect N scans at known (x, y) positions.
    Inference: find k nearest neighbours in RSSI space, return weighted centroid.

    RSSI vectors are compared using Euclidean distance; missing BSSIDs are
    penalised with a configurable default value (default: -100 dBm).
    """

    def __init__(self, k: int = 3, missing_rssi: float = -100.0) -> None:
        self._k = k
        self._missing_rssi = missing_rssi
        self._fingerprints: list[dict] = []   # [{bssid: rssi, ..., 'x': f, 'y': f}]
        self._all_bssids: list[str] = []

    def calibrate(self, fingerprints: list[dict]) -> None:
        """Load fingerprint database.

        Each entry: {bssid: rssi_dbm, ..., 'x': float, 'y': float}
        """
        self._fingerprints = fingerprints
        bssids: set[str] = set()
        for fp in fingerprints:
            bssids.update(k for k in fp if k not in ("x", "y"))
        self._all_bssids = sorted(bssids)

    def estimate(self, readings: list[APReading]) -> Optional[tuple[float, float]]:
        if not self._fingerprints:
            return None

        query_vec = self._to_vector(
            {r.bssid: r.rssi_dbm for r in readings}, self._all_bssids
        )
        scored = []
        for fp in self._fingerprints:
            fp_vec = self._to_vector(
                {k: v for k, v in fp.items() if k not in ("x", "y")},
                self._all_bssids,
            )
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(query_vec, fp_vec)))
            scored.append((dist, fp["x"], fp["y"]))

        scored.sort(key=lambda t: t[0])
        top_k = scored[: self._k]

        weights = [1.0 / max(d, 1e-6) for d, _, _ in top_k]
        total_w = sum(weights)
        x = sum(w * px for w, (_, px, __) in zip(weights, top_k)) / total_w
        y = sum(w * py for w, (_, __, py) in zip(weights, top_k)) / total_w
        return x, y

    def _to_vector(self, rssi_map: dict, bssids: list[str]) -> list[float]:
        return [rssi_map.get(b, self._missing_rssi) for b in bssids]

    def save_calibration(self, path: str) -> None:
        Path(path).write_text(json.dumps(self._fingerprints, indent=2))

    def load_calibration(self, path: str) -> None:
        data = json.loads(Path(path).read_text())
        self.calibrate(data)
