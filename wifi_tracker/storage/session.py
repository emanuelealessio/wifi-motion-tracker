"""ScanSession: lifecycle manager for one data-collection run."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Optional

from wifi_tracker.storage.database import Database
from wifi_tracker.storage.models import APReading, MotionEvent, ScanResult


class ScanSession:
    """Opens a per-session SQLite database and streams data during a scan.

    Usage::

        with ScanSession(data_dir="./data") as session:
            result = scanner.scan_once()
            session.save_scan(result)
    """

    def __init__(
        self, data_dir: str, session_id: Optional[str] = None
    ) -> None:
        self.session_id = session_id or f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        sessions_dir = Path(data_dir) / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = str(sessions_dir / f"{self.session_id}.db")
        self._db: Optional[Database] = None

    # ------------------------------------------------------------------
    def __enter__(self) -> "ScanSession":
        self._db = Database(self.db_path)
        self._db.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._db:
            self._db.__exit__(exc_type, exc_val, exc_tb)
            self._db = None

    # ------------------------------------------------------------------
    def save_scan(self, result: ScanResult) -> None:
        assert self._db, "Session not open"
        rows = [
            (
                result.session_id,
                result.scan_index,
                r.timestamp,
                r.bssid,
                r.ssid,
                r.rssi_dbm,
                r.frequency_mhz,
                r.channel,
                result.scanner_backend,
            )
            for r in result.readings
        ]
        self._db.executemany(
            """INSERT INTO scans
               (session_id, scan_index, timestamp, bssid, ssid,
                rssi_dbm, frequency_mhz, channel, backend)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        self._db.commit()

    def save_motion_event(self, event: MotionEvent) -> None:
        assert self._db, "Session not open"
        self._db.execute(
            """INSERT INTO motion_events
               (timestamp, ap_bssid, variance, confidence, x, y)
               VALUES (?,?,?,?,?,?)""",
            (event.timestamp, event.ap_bssid, event.variance,
             event.confidence, event.x, event.y),
        )
        self._db.commit()

    # ------------------------------------------------------------------
    def load_scans(self, limit: int = 0) -> list[ScanResult]:
        """Load scan results grouped by scan_index."""
        assert self._db, "Session not open"
        sql = "SELECT * FROM scans ORDER BY scan_index, timestamp"
        if limit > 0:
            sql += f" LIMIT {limit * 50}"   # rough cap; grouped later
        rows = self._db.fetchall(sql)

        # Group by scan_index
        from collections import defaultdict
        groups: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            groups[row["scan_index"]].append(row)

        results = []
        for idx in sorted(groups):
            group = groups[idx]
            readings = [
                APReading(
                    bssid=r["bssid"],
                    ssid=r["ssid"] or "",
                    rssi_dbm=r["rssi_dbm"],
                    frequency_mhz=r["frequency_mhz"] or 0,
                    channel=r["channel"] or 0,
                    timestamp=r["timestamp"],
                )
                for r in group
            ]
            results.append(
                ScanResult(
                    session_id=group[0]["session_id"],
                    scan_index=idx,
                    readings=readings,
                    timestamp=group[0]["timestamp"],
                    scanner_backend=group[0]["backend"] or "unknown",
                )
            )
        return results

    def load_motion_events(self) -> list[MotionEvent]:
        assert self._db, "Session not open"
        rows = self._db.fetchall("SELECT * FROM motion_events ORDER BY timestamp")
        return [
            MotionEvent(
                timestamp=r["timestamp"],
                ap_bssid=r["ap_bssid"],
                variance=r["variance"],
                confidence=r["confidence"],
                x=r["x"],
                y=r["y"],
            )
            for r in rows
        ]

    def to_dataframe(self):
        """Return a pandas DataFrame of all scan readings.

        Columns: timestamp, bssid, ssid, rssi_dbm, frequency_mhz, channel, scan_index
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "pandas is required for to_dataframe(). "
                "Install it: pip install pandas"
            ) from e
        assert self._db, "Session not open"
        rows = self._db.fetchall("SELECT * FROM scans ORDER BY scan_index, timestamp")
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    @staticmethod
    def list_sessions(data_dir: str) -> list[str]:
        """Return sorted list of session IDs found in data_dir/sessions/."""
        sessions_dir = Path(data_dir) / "sessions"
        if not sessions_dir.exists():
            return []
        return sorted(p.stem for p in sessions_dir.glob("*.db"))
