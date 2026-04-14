"""Minimal SQLite context-manager wrapper."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


CREATE_SCANS_TABLE = """
CREATE TABLE IF NOT EXISTS scans (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT    NOT NULL,
    scan_index    INTEGER NOT NULL,
    timestamp     REAL    NOT NULL,
    bssid         TEXT    NOT NULL,
    ssid          TEXT,
    rssi_dbm      REAL    NOT NULL,
    frequency_mhz INTEGER,
    channel       INTEGER,
    backend       TEXT
);
"""

CREATE_MOTION_TABLE = """
CREATE TABLE IF NOT EXISTS motion_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  REAL    NOT NULL,
    ap_bssid   TEXT    NOT NULL,
    variance   REAL    NOT NULL,
    confidence REAL    NOT NULL,
    x          REAL,
    y          REAL
);
"""


class Database:
    """Thin wrapper around sqlite3 that auto-creates schema on first open."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> "Database":
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(CREATE_SCANS_TABLE)
        self._conn.execute(CREATE_MOTION_TABLE)
        self._conn.commit()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._conn:
            if exc_type is None:
                self._conn.commit()
            self._conn.close()
            self._conn = None

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        assert self._conn, "Database not open — use as context manager"
        return self._conn.execute(sql, params)

    def executemany(self, sql: str, params_list: list[tuple]) -> None:
        assert self._conn, "Database not open — use as context manager"
        self._conn.executemany(sql, params_list)

    def fetchall(self, sql: str, params: tuple = ()) -> list[dict]:
        assert self._conn, "Database not open — use as context manager"
        cursor = self._conn.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]

    def commit(self) -> None:
        if self._conn:
            self._conn.commit()
