"""Folder watcher daemon: auto-runs M1->M4 pipeline when CSVs arrive in inbox/."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_full_pipeline


def ensure_inbox_dirs(inbox_dir: str | Path = "inbox") -> tuple[Path, Path, Path]:
    """Ensure inbox/, inbox/processed/, and inbox/failed/ exist."""
    base = Path(inbox_dir)
    processed_dir = base / "processed"
    failed_dir = base / "failed"
    base.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)
    return base, processed_dir, failed_dir


def _unique_path(target_dir: Path, filename: str) -> Path:
    """Return collision-safe path inside target_dir."""
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 1
    while True:
        alt = target_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1


def _wait_until_file_ready(file_path: Path, wait_sec: float = 0.5) -> None:
    """Wait briefly and confirm file size stabilizes before reading."""
    if wait_sec <= 0:
        return
    prev_size = file_path.stat().st_size if file_path.exists() else -1
    time.sleep(wait_sec)
    for _ in range(3):
        if not file_path.exists():
            return
        curr_size = file_path.stat().st_size
        if curr_size == prev_size and curr_size >= 0:
            return
        prev_size = curr_size
        time.sleep(wait_sec)


def process_inbox_once(
    inbox_dir: str | Path = "inbox",
    targets_csv_path: str | Path | None = "data/monthly_targets.csv",
    outputs_dir: str | Path = "outputs",
    offline: bool = False,
    wait_sec: float = 0.5,
) -> dict[str, Any]:
    """Scan inbox/ once, process any pending CSV files, and route to processed/ or failed/."""
    base, processed_dir, failed_dir = ensure_inbox_dirs(inbox_dir)
    csv_files = sorted(
        [
            p
            for p in base.iterdir()
            if p.is_file() and p.suffix.lower() == ".csv"
        ],
        key=lambda p: p.name.lower(),
    )

    processed_records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []

    if not csv_files:
        print(f"[watch_inbox] No pending CSV files in '{base}'.", flush=True)
        return {"processed": processed_records, "failed": failed_records}

    for csv_file in csv_files:
        _wait_until_file_ready(csv_file, wait_sec=wait_sec)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"\n[watch_inbox] Detected CSV: {csv_file.name}", flush=True)

        try:
            status = run_full_pipeline(
                sales_csv_path=csv_file,
                targets_csv_path=targets_csv_path,
                offline=offline,
                outputs_dir=outputs_dir,
            )
            dest_csv = _unique_path(processed_dir, f"{ts}_{csv_file.name}")
            shutil.move(str(csv_file), str(dest_csv))

            alerts = status.get("alert_counts", {})
            print(
                f"[watch_inbox] SUCCESS -> moved to '{dest_csv}' | "
                f"Alerts={alerts.get('total_alerts', 0)} "
                f"(critical={alerts.get('multi_flag_critical_count', 0)}) | "
                f"PDF='{status.get('pdf_path')}' | "
                f"Elapsed={status.get('elapsed_sec')}s",
                flush=True,
            )
            processed_records.append(
                {
                    "source": csv_file.name,
                    "moved_to": str(dest_csv),
                    "status": status,
                }
            )
        except Exception as exc:
            err_log_path = _unique_path(failed_dir, f"{ts}_error.txt")
            err_text = (
                f"Timestamp: {datetime.now().isoformat()}\n"
                f"Source File: {csv_file.name}\n"
                f"Error: {type(exc).__name__}: {exc}\n\n"
                f"Traceback:\n{traceback.format_exc()}"
            )
            err_log_path.write_text(err_text, encoding="utf-8")

            dest_failed = _unique_path(failed_dir, f"{ts}_{csv_file.name}")
            if csv_file.exists():
                shutil.move(str(csv_file), str(dest_failed))

            print(
                f"[watch_inbox] FAILED -> moved '{csv_file.name}' to '{dest_failed}' | "
                f"Error log='{err_log_path}' | Reason: {exc}",
                flush=True,
            )
            failed_records.append(
                {
                    "source": csv_file.name,
                    "moved_to": str(dest_failed),
                    "error_log": str(err_log_path),
                    "error": str(exc),
                }
            )

    return {"processed": processed_records, "failed": failed_records}


def watch_inbox_loop(
    inbox_dir: str | Path = "inbox",
    targets_csv_path: str | Path | None = "data/monthly_targets.csv",
    outputs_dir: str | Path = "outputs",
    interval_sec: float = 2.0,
    offline: bool = False,
    wait_sec: float = 0.5,
) -> None:
    """Poll inbox/ continuously at interval_sec until interrupted."""
    base, _, _ = ensure_inbox_dirs(inbox_dir)
    print(
        f"[watch_inbox] Watching '{base.resolve()}' every {interval_sec}s "
        f"(Ctrl+C to stop)...",
        flush=True,
    )
    try:
        while True:
            process_inbox_once(
                inbox_dir=base,
                targets_csv_path=targets_csv_path,
                outputs_dir=outputs_dir,
                offline=offline,
                wait_sec=wait_sec,
            )
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\n[watch_inbox] Stopped cleanly.", flush=True)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch inbox/ for new CSVs and run M1->M4 pipeline automatically."
    )
    parser.add_argument("--inbox", default="inbox", help="Inbox directory to watch.")
    parser.add_argument(
        "--targets",
        default="data/monthly_targets.csv",
        help="Monthly targets CSV path.",
    )
    parser.add_argument(
        "--outputs", default="outputs", help="Outputs directory path."
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=0.5,
        help="File write stability wait in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline strategy mode.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process pending files in inbox/ once and exit.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    targets_opt: str | None = args.targets if args.targets else None
    if args.once:
        process_inbox_once(
            inbox_dir=args.inbox,
            targets_csv_path=targets_opt,
            outputs_dir=args.outputs,
            offline=args.offline,
            wait_sec=args.wait,
        )
    else:
        watch_inbox_loop(
            inbox_dir=args.inbox,
            targets_csv_path=targets_opt,
            outputs_dir=args.outputs,
            interval_sec=args.interval,
            offline=args.offline,
            wait_sec=args.wait,
        )
