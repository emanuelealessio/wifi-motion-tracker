"""Command-line interface: scan / analyze / map / live / calibrate."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from wifi_tracker.config import AppConfig, ConfigLoader


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")


# ---------------------------------------------------------------------------
# Sub-command: scan
# ---------------------------------------------------------------------------

def cmd_scan(args, config: AppConfig) -> int:
    """Collect WiFi scans to a session database."""
    from wifi_tracker.scanners.base import auto_detect_backend
    from wifi_tracker.scanners.mock_scanner import MockScanner
    from wifi_tracker.processing.rssi_processor import RSSIProcessor
    from wifi_tracker.processing.motion_detector import MotionDetector
    from wifi_tracker.storage.session import ScanSession

    backend_name = getattr(args, "backend", None) or config.scan.backend

    if backend_name == "mock":
        from wifi_tracker.scanners.mock_scanner import MockScanner
        backend = MockScanner(
            ap_configs=config.access_points,
            room_config=config.room,
            motion_pattern=getattr(args, "mock_pattern", "circle"),
        )
    elif backend_name == "auto":
        backend = auto_detect_backend(
            interface=config.scan.interface,
            sudo=config.scan.sudo,
            timeout_s=config.scan.timeout_s,
            session_id=None,
            ap_configs=config.access_points,
            room_config=config.room,
        )
    else:
        backend = _get_named_backend(backend_name, config)

    processor = RSSIProcessor(
        window_size=config.processing.variance_window,
        ema_alpha=config.processing.ema_alpha,
        kalman_enabled=config.processing.kalman_enabled,
    )
    detector = MotionDetector(
        motion_threshold=config.processing.motion_threshold,
    )

    scans_target = getattr(args, "scans", 0) or config.scan.scans_per_session
    interval = config.scan.interval_s

    with ScanSession(config.data_dir) as session:
        backend._session_id = session.session_id
        print(f"\nSession ID : {session.session_id}")
        print(f"Backend    : {backend.name()}")
        print(f"Interval   : {interval}s")
        print(f"Scans      : {'∞' if scans_target == 0 else scans_target}")
        print("-" * 60)

        scan_count = 0
        try:
            while scans_target == 0 or scan_count < scans_target:
                result = backend.scan_once()
                session.save_scan(result)
                processor.ingest(result.readings)
                events = detector.update(processor)
                for ev in events:
                    session.save_motion_event(ev)

                motion_str = "MOTION" if detector.is_motion_detected() else "quiet"
                score = detector.composite_score()

                _print_scan_row(scan_count, result, score, motion_str)
                scan_count += 1

                if scans_target == 0 or scan_count < scans_target:
                    time.sleep(interval)

        except KeyboardInterrupt:
            print("\nScan interrupted.")

    print(f"\nSession saved: {session.db_path}")
    return 0


def _print_scan_row(idx: int, result, score: float, motion_str: str) -> None:
    ap_count = len(result.readings)
    print(
        f"[{idx:04d}] {ap_count:3d} APs  "
        f"score={score:.2f}  [{motion_str}]"
    )
    for r in sorted(result.readings, key=lambda x: x.rssi_dbm, reverse=True)[:5]:
        print(f"       {r.bssid}  {r.ssid[:20]:<20}  {r.rssi_dbm:6.1f} dBm")


def _get_named_backend(name: str, config: AppConfig):
    from wifi_tracker.scanners.iw_scanner import IwScanner
    from wifi_tracker.scanners.iwlist_scanner import IwlistScanner
    from wifi_tracker.scanners.nmcli_scanner import NmcliScanner
    mapping = {
        "iw": lambda: IwScanner(config.scan.interface, config.scan.sudo,
                                 config.scan.timeout_s),
        "iwlist": lambda: IwlistScanner(config.scan.interface, config.scan.sudo,
                                         config.scan.timeout_s),
        "nmcli": lambda: NmcliScanner(config.scan.interface,
                                       config.scan.timeout_s),
    }
    if name not in mapping:
        print(f"Unknown backend '{name}'. Valid: iw, iwlist, nmcli, mock, auto")
        sys.exit(1)
    return mapping[name]()


# ---------------------------------------------------------------------------
# Sub-command: map
# ---------------------------------------------------------------------------

def cmd_map(args, config: AppConfig) -> int:
    """Render heatmaps from a saved session."""
    import matplotlib
    matplotlib.use("Agg")

    from wifi_tracker.storage.session import ScanSession
    from wifi_tracker.processing.rssi_processor import RSSIProcessor
    from wifi_tracker.processing.motion_detector import MotionDetector
    from wifi_tracker.mapping.room_map import RoomMap
    from wifi_tracker.mapping.heatmap import HeatmapRenderer
    from wifi_tracker.mapping.export import make_output_path, save_grid_png

    session_id = _resolve_session(args, config)
    if session_id is None:
        return 1

    with ScanSession(config.data_dir, session_id=session_id) as session:
        scans = session.load_scans()
        events = session.load_motion_events()

    if not scans:
        print(f"No scans found in session {session_id}")
        return 1

    processor = RSSIProcessor(
        window_size=config.processing.variance_window,
        ema_alpha=config.processing.ema_alpha,
    )
    detector = MotionDetector(motion_threshold=config.processing.motion_threshold)

    room = RoomMap(config)
    accumulated = room.empty_grid()
    rssi_history: dict[str, list[float]] = {}
    motion_scores: list[float] = []

    for scan in scans:
        processor.ingest(scan.readings)
        detector.update(processor)
        var_map = processor.all_variances()
        new_frame = room.motion_intensity_grid(var_map)
        accumulated = room.accumulate(accumulated, new_frame, alpha=0.15)
        motion_scores.append(detector.composite_score())
        for r in scan.readings:
            rssi_history.setdefault(r.bssid, []).append(r.rssi_dbm)

    renderer = HeatmapRenderer(room)

    # Simple heatmap
    out = getattr(args, "output", None) or make_output_path(
        config.data_dir, session_id, "_motion.png"
    )
    renderer.render(
        accumulated,
        title=f"Motion Heatmap — {session_id}",
        motion_events=events,
        output_path=out,
    )
    print(f"Heatmap saved: {out}")

    # Multi-panel
    rssi_grid = room.signal_strength_grid(processor.all_means())
    multi_out = make_output_path(config.data_dir, session_id, "_summary.png")
    renderer.render_multi_panel(
        cumulative_grid=accumulated,
        rssi_grid=rssi_grid,
        rssi_history=rssi_history,
        motion_scores=motion_scores,
        motion_events=events,
        output_path=multi_out,
    )
    print(f"Summary saved: {multi_out}")
    return 0


# ---------------------------------------------------------------------------
# Sub-command: analyze
# ---------------------------------------------------------------------------

def cmd_analyze(args, config: AppConfig) -> int:
    """Run motion detection on a saved session and print a report."""
    from wifi_tracker.storage.session import ScanSession
    from wifi_tracker.processing.rssi_processor import RSSIProcessor
    from wifi_tracker.processing.motion_detector import MotionDetector

    session_id = _resolve_session(args, config)
    if session_id is None:
        return 1

    with ScanSession(config.data_dir, session_id=session_id) as session:
        scans = session.load_scans()

    processor = RSSIProcessor(
        window_size=config.processing.variance_window,
        ema_alpha=config.processing.ema_alpha,
    )
    detector = MotionDetector(motion_threshold=config.processing.motion_threshold)

    motion_events_local: list = []
    peak_score = 0.0
    peak_time = None

    for scan in scans:
        processor.ingest(scan.readings)
        events = detector.update(processor)
        motion_events_local.extend(events)
        score = detector.composite_score()
        if score > peak_score:
            peak_score = score
            peak_time = scan.timestamp

    print(f"\n=== Analysis: {session_id} ===")
    print(f"Total scans       : {len(scans)}")
    print(f"Total APs seen    : {len(processor.tracked_bssids())}")
    print(f"Motion events     : {len(motion_events_local)}")
    print(f"Peak motion score : {peak_score:.3f}")
    if peak_time:
        import datetime
        print(f"Peak at           : {datetime.datetime.fromtimestamp(peak_time)}")
    print("\nPer-AP statistics:")
    for bssid, stats in processor.snapshot().items():
        print(f"  {bssid}  mean={stats['mean']:6.1f} dBm  "
              f"var={stats['variance']:6.3f}  samples={stats['samples']}")
    return 0


# ---------------------------------------------------------------------------
# Sub-command: live
# ---------------------------------------------------------------------------

def cmd_live(args, config: AppConfig) -> int:
    """Real-time scan + animated heatmap."""
    import threading

    from wifi_tracker.scanners.base import auto_detect_backend
    from wifi_tracker.scanners.mock_scanner import MockScanner
    from wifi_tracker.processing.rssi_processor import RSSIProcessor
    from wifi_tracker.processing.motion_detector import MotionDetector
    from wifi_tracker.storage.session import ScanSession
    from wifi_tracker.mapping.room_map import RoomMap
    from wifi_tracker.mapping.live_view import LiveView

    no_gui = getattr(args, "no_gui", False)
    backend_name = getattr(args, "backend", None) or config.scan.backend

    if backend_name == "mock":
        backend = MockScanner(
            ap_configs=config.access_points,
            room_config=config.room,
        )
    elif backend_name == "auto":
        backend = auto_detect_backend(
            interface=config.scan.interface,
            sudo=config.scan.sudo,
            timeout_s=config.scan.timeout_s,
            session_id=None,
            ap_configs=config.access_points,
            room_config=config.room,
        )
    else:
        backend = _get_named_backend(backend_name, config)

    processor = RSSIProcessor(
        window_size=config.processing.variance_window,
        ema_alpha=config.processing.ema_alpha,
    )
    detector = MotionDetector(motion_threshold=config.processing.motion_threshold)
    room = RoomMap(config)
    accumulated = room.empty_grid()

    view = LiveView(
        room_map=room,
        update_interval_ms=int(config.scan.interval_s * 1000),
        no_gui=no_gui,
        frame_dir=str(Path(config.data_dir) / "maps" / "live"),
    )

    stop = threading.Event()

    def _scan_worker():
        with ScanSession(config.data_dir) as session:
            backend._session_id = session.session_id
            print(f"Session: {session.session_id}")
            nonlocal accumulated
            while not stop.is_set():
                try:
                    result = backend.scan_once()
                    session.save_scan(result)
                    processor.ingest(result.readings)
                    events = detector.update(processor)
                    for ev in events:
                        session.save_motion_event(ev)
                    var_map = processor.all_variances()
                    frame = room.motion_intensity_grid(var_map)
                    accumulated = room.accumulate(accumulated, frame, alpha=0.15)
                    view.push(accumulated.copy(), events, detector.composite_score())
                    time.sleep(config.scan.interval_s)
                except Exception as exc:
                    logging.getLogger(__name__).error("Scan error: %s", exc)
                    time.sleep(1)

    worker = threading.Thread(target=_scan_worker, daemon=True)
    worker.start()

    try:
        view.start()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        view.stop()

    return 0


# ---------------------------------------------------------------------------
# Sub-command: calibrate
# ---------------------------------------------------------------------------

def cmd_calibrate(args, config: AppConfig) -> int:
    """Collect scans at a known (x, y) position for fingerprint calibration."""
    from wifi_tracker.scanners.base import auto_detect_backend
    from wifi_tracker.scanners.mock_scanner import MockScanner

    x_pos = float(args.x)
    y_pos = float(args.y)
    n_scans = int(getattr(args, "scans", 30))
    cal_path = getattr(args, "calibration_file", "data/calibration.json")

    backend_name = getattr(args, "backend", None) or config.scan.backend
    if backend_name == "mock":
        backend = MockScanner(ap_configs=config.access_points,
                              room_config=config.room)
    else:
        backend = auto_detect_backend(
            config.scan.interface, config.scan.sudo,
            config.scan.timeout_s, None,
            config.access_points, config.room,
        )

    print(f"Calibrating at position ({x_pos}, {y_pos}) — collecting {n_scans} scans")
    input("Press Enter when ready...")

    collected: list[dict] = []
    for i in range(n_scans):
        result = backend.scan_once()
        entry: dict = {"x": x_pos, "y": y_pos}
        for r in result.readings:
            entry[r.bssid] = r.rssi_dbm
        collected.append(entry)
        print(f"  [{i + 1}/{n_scans}] {len(result.readings)} APs")
        time.sleep(config.scan.interval_s)

    # Append to existing calibration file
    cal_file = Path(cal_path)
    existing: list[dict] = []
    if cal_file.exists():
        existing = json.loads(cal_file.read_text())
    existing.extend(collected)
    cal_file.parent.mkdir(parents=True, exist_ok=True)
    cal_file.write_text(json.dumps(existing, indent=2))
    print(f"\nCalibration saved: {cal_file} ({len(existing)} total fingerprints)")
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_session(args, config: AppConfig):
    from wifi_tracker.storage.session import ScanSession
    session_id = getattr(args, "session", None)
    if not session_id or session_id == "last":
        sessions = ScanSession.list_sessions(config.data_dir)
        if not sessions:
            print(f"No sessions found in {config.data_dir}/sessions/")
            return None
        session_id = sessions[-1]
        print(f"Using session: {session_id}")
    return session_id


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wifi-tracker",
        description="Track motion and position via WiFi RSSI field variations",
    )
    parser.add_argument(
        "--config", default="config/default.yaml",
        help="Path to YAML config (default: config/default.yaml)",
    )
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Collect WiFi scans")
    p_scan.add_argument("--scans", type=int, default=0,
                        help="Number of scans (0=infinite)")
    p_scan.add_argument("--backend", choices=["auto", "iw", "iwlist", "nmcli", "mock"],
                        help="Override scanner backend")
    p_scan.add_argument("--mock-pattern",
                        choices=["circle", "line", "random"], default="circle",
                        help="Body motion pattern for mock backend")

    # map
    p_map = sub.add_parser("map", help="Render heatmaps from a session")
    p_map.add_argument("--session", default="last",
                       help="Session ID or 'last' (default: last)")
    p_map.add_argument("--output", help="Output PNG path (optional)")

    # analyze
    p_ana = sub.add_parser("analyze", help="Analyze a saved session")
    p_ana.add_argument("--session", default="last",
                       help="Session ID or 'last' (default: last)")

    # live
    p_live = sub.add_parser("live", help="Real-time scan + heatmap")
    p_live.add_argument("--backend", choices=["auto", "iw", "iwlist", "nmcli", "mock"])
    p_live.add_argument("--no-gui", action="store_true",
                        help="Write PNG frames instead of showing GUI")

    # calibrate
    p_cal = sub.add_parser("calibrate",
                            help="Collect fingerprint calibration at (x, y)")
    p_cal.add_argument("--x", required=True, type=float, help="X position (m)")
    p_cal.add_argument("--y", required=True, type=float, help="Y position (m)")
    p_cal.add_argument("--scans", type=int, default=30,
                       help="Number of scans to collect (default: 30)")
    p_cal.add_argument("--calibration-file", default="data/calibration.json")
    p_cal.add_argument("--backend", choices=["auto", "iw", "iwlist", "nmcli", "mock"])

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    _setup_logging(args.verbose)

    # Load config — fall back to built-in defaults if file not found
    cfg_path = Path(args.config)
    if cfg_path.exists():
        config = ConfigLoader.from_yaml(cfg_path)
    else:
        logging.getLogger(__name__).warning(
            "Config file %s not found — using built-in defaults", cfg_path
        )
        config = ConfigLoader.defaults()

    dispatch = {
        "scan": cmd_scan,
        "map": cmd_map,
        "analyze": cmd_analyze,
        "live": cmd_live,
        "calibrate": cmd_calibrate,
    }
    sys.exit(dispatch[args.command](args, config))


if __name__ == "__main__":
    main()
