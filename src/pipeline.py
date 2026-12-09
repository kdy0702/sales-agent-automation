"""Unified M1 -> M2 -> M3 -> M4 end-to-end sales intelligence pipeline runner."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent import generate_strategy_plan
from src.analytics import analyze_sales, save_analysis_summary
from src.ingestion import ingest_data
from src.report_generator import generate_executive_report, generate_pdf_report


def _log_step(step_label: str, message: str) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] {step_label} {message}", flush=True)


def run_full_pipeline(
    sales_csv_path: str | Path,
    targets_csv_path: str | Path | None = "data/monthly_targets.csv",
    offline: bool = False,
    outputs_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Run M1 -> M2 -> M3 -> M4 sequentially and save pipeline_status.json."""
    pipeline_start = time.perf_counter()
    sales_path = Path(sales_csv_path)
    out_dir = Path(outputs_dir)
    reports_dir = out_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "analysis_summary.json"
    strategy_path = out_dir / "strategy_plan.json"
    html_path = out_dir / "executive_sales_report.html"
    pdf_path = out_dir / "executive_sales_report.pdf"
    status_path = out_dir / "pipeline_status.json"

    targets_arg: Path | None = None
    if targets_csv_path is not None:
        cand = Path(targets_csv_path)
        if cand.exists():
            targets_arg = cand

    stage_elapsed: dict[str, float] = {}

    try:
        # [1/4 M1 Ingestion]
        t0 = time.perf_counter()
        _log_step("[1/4 M1 Ingestion]", f"Loading & validating '{sales_path.name}'...")
        sales_df, targets_df, validation_report = ingest_data(
            sales_path=sales_path,
            targets_path=targets_arg,
        )
        stage_elapsed["m1_sec"] = round(time.perf_counter() - t0, 4)
        _log_step(
            "[1/4 M1 Ingestion]",
            f"Completed ({validation_report['valid_rows']}/{validation_report['total_rows']} valid rows, "
            f"{stage_elapsed['m1_sec']:.3f}s)",
        )

        # [2/4 M2 Analytics]
        t0 = time.perf_counter()
        _log_step("[2/4 M2 Analytics]", "Running 3-tier underperformance detection...")
        summary = analyze_sales(
            sales_df=sales_df,
            targets_df=targets_df,
            validation_report=validation_report,
        )
        save_analysis_summary(summary, output_path=summary_path)
        stage_elapsed["m2_sec"] = round(time.perf_counter() - t0, 4)
        counts = summary["underperforming_segments"]["summary_counts"]
        _log_step(
            "[2/4 M2 Analytics]",
            f"Saved -> {summary_path} (critical={counts['multi_flag_critical_count']}, "
            f"target_miss={counts['target_miss_count']}, {stage_elapsed['m2_sec']:.3f}s)",
        )

        # [3/4 M3 AI Agent]
        t0 = time.perf_counter()
        _log_step("[3/4 M3 AI Agent]", "Generating strategies & running verify_grounding...")
        strategy_plan = generate_strategy_plan(
            summary=summary,
            output_path=strategy_path,
            offline=offline,
        )
        stage_elapsed["m3_sec"] = round(time.perf_counter() - t0, 4)
        _log_step(
            "[3/4 M3 AI Agent]",
            f"Saved -> {strategy_path} (mode={strategy_plan.execution_mode}, "
            f"verified={strategy_plan.verified_count}/{strategy_plan.total_strategies}, "
            f"{stage_elapsed['m3_sec']:.3f}s)",
        )

        # [4/4 M4 Report]
        t0 = time.perf_counter()
        _log_step("[4/4 M4 Report]", "Generating HTML & PDF executive reports...")
        generate_executive_report(
            summary=summary,
            strategy_plan=strategy_plan,
            output_path=html_path,
        )
        generate_pdf_report(html_path=html_path, pdf_path=pdf_path)

        ts_label = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_pdf_path = reports_dir / f"executive_sales_report_{ts_label}.pdf"
        shutil.copy2(pdf_path, archive_pdf_path)
        stage_elapsed["m4_sec"] = round(time.perf_counter() - t0, 4)
        _log_step(
            "[4/4 M4 Report]",
            f"Saved HTML -> {html_path}, PDF -> {pdf_path}, Archive -> {archive_pdf_path} "
            f"({stage_elapsed['m4_sec']:.3f}s)",
        )

        total_elapsed = round(time.perf_counter() - pipeline_start, 4)
        total_alerts = (
            int(counts["target_miss_count"])
            + int(counts["margin_erosion_segment_count"])
            + int(counts["mom_drop_segment_count"])
        )

        status_payload: dict[str, Any] = {
            "last_run_at": datetime.now(timezone.utc).isoformat(),
            "source_file": sales_path.name,
            "source_path": str(sales_path),
            "elapsed_sec": total_elapsed,
            "stage_elapsed_sec": stage_elapsed,
            "status": "success",
            "error": None,
            "summary_path": str(summary_path),
            "strategy_path": str(strategy_path),
            "html_path": str(html_path),
            "pdf_path": str(pdf_path),
            "archive_pdf_path": str(archive_pdf_path),
            "alert_counts": {
                "total_alerts": total_alerts,
                **counts,
            },
            "grounding_verified": strategy_plan.overall_grounding_verified,
            "execution_mode": strategy_plan.execution_mode,
        }
        status_path.write_text(
            json.dumps(status_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return status_payload

    except Exception as exc:
        total_elapsed = round(time.perf_counter() - pipeline_start, 4)
        fail_payload: dict[str, Any] = {
            "last_run_at": datetime.now(timezone.utc).isoformat(),
            "source_file": sales_path.name,
            "source_path": str(sales_path),
            "elapsed_sec": total_elapsed,
            "stage_elapsed_sec": stage_elapsed,
            "status": "failed",
            "error": str(exc),
            "summary_path": str(summary_path) if summary_path.exists() else None,
            "strategy_path": str(strategy_path) if strategy_path.exists() else None,
            "html_path": str(html_path) if html_path.exists() else None,
            "pdf_path": str(pdf_path) if pdf_path.exists() else None,
            "archive_pdf_path": None,
        }
        status_path.write_text(
            json.dumps(fail_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _log_step("[ERROR]", f"Pipeline failed after {total_elapsed:.3f}s: {exc}")
        raise


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run unified M1->M2->M3->M4 sales intelligence pipeline."
    )
    parser.add_argument(
        "--input",
        default="data/Sample - Superstore.csv",
        help="Input sales CSV path.",
    )
    parser.add_argument(
        "--targets",
        default="data/monthly_targets.csv",
        help="Monthly targets CSV path (optional).",
    )
    parser.add_argument(
        "--outputs",
        default="outputs",
        help="Outputs directory path.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline rule-based strategy mode.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    targets_opt: str | None = args.targets if args.targets else None
    result = run_full_pipeline(
        sales_csv_path=args.input,
        targets_csv_path=targets_opt,
        offline=args.offline,
        outputs_dir=args.outputs,
    )
    print(
        f"Pipeline finished ({result['status']}) in {result['elapsed_sec']}s -> "
        f"PDF: {result['pdf_path']}"
    )
