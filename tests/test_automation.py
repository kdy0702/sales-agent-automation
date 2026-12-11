"""Automated tests for unified pipeline (src/pipeline.py), PDF export, and watch_inbox.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.analytics import analyze_sales
from src.app import format_kst_timestamp, load_pipeline_status
from src.ingestion import load_and_validate_sales, resolve_csv_path
from src.pipeline import run_full_pipeline
from src.report_generator import (
    _ReportHTMLParser,
    _register_reportlab_fonts,
    _render_html_to_pdf_reportlab,
    generate_executive_report,
    generate_pdf_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SALES_PATH = PROJECT_ROOT / "data" / "Sample - Superstore.csv"
REAL_TARGETS_PATH = PROJECT_ROOT / "data" / "monthly_targets.csv"


def test_run_full_pipeline_generates_pdf_archive_and_status(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    status = run_full_pipeline(
        sales_csv_path=REAL_SALES_PATH,
        targets_csv_path=REAL_TARGETS_PATH,
        offline=True,
        outputs_dir=out_dir,
    )

    assert status["status"] == "success"
    assert status["source_file"] == "Sample - Superstore.csv"
    assert status["elapsed_sec"] >= 0
    assert status["grounding_verified"] is True

    pdf_file = out_dir / "executive_sales_report.pdf"
    assert pdf_file.exists()
    assert pdf_file.stat().st_size >= 1024
    assert pdf_file.read_bytes()[:4] == b"%PDF"

    archive_files = list((out_dir / "reports").glob("executive_sales_report_*.pdf"))
    assert len(archive_files) == 1
    assert archive_files[0].stat().st_size >= 1024

    status_file = out_dir / "pipeline_status.json"
    assert status_file.exists()
    loaded_status = json.loads(status_file.read_text(encoding="utf-8"))
    assert loaded_status["status"] == "success"
    assert loaded_status["pdf_path"] == str(pdf_file)
    assert loaded_status["last_run_at"]


def test_generate_pdf_report_creates_valid_pdf(tmp_path: Path) -> None:
    html_path = tmp_path / "report.html"
    pdf_path = tmp_path / "report.pdf"
    generate_executive_report(
        summary=PROJECT_ROOT / "outputs" / "analysis_summary.json",
        strategy_plan=PROJECT_ROOT / "outputs" / "strategy_plan.json",
        output_path=html_path,
    )

    result_path = generate_pdf_report(html_path=html_path, pdf_path=pdf_path)
    assert result_path == pdf_path
    assert pdf_path.exists()
    assert pdf_path.stat().st_size >= 1024
    assert pdf_path.read_bytes()[:4] == b"%PDF"


def test_watch_inbox_once_processes_valid_and_isolates_invalid_csv(
    tmp_path: Path,
) -> None:
    inbox_dir = tmp_path / "inbox"
    out_dir = tmp_path / "outputs"
    inbox_dir.mkdir(parents=True, exist_ok=True)

    valid_csv = inbox_dir / "valid_sales.csv"
    valid_csv.write_text(
        "Order ID,Order Date,Region,Category,Sub-Category,Sales,Quantity,Discount,Profit\n"
        "CA-2024-01,2024-01-10,West,Furniture,Tables,1000.0,2,0.30,-200.0\n"
        "CA-2024-02,2024-02-10,West,Furniture,Tables,700.0,1,0.35,-180.0\n",
        encoding="utf-8",
    )

    bad_csv = inbox_dir / "broken_sales.csv"
    bad_csv.write_text(
        "Order ID,Order Date,Region\n"
        "BAD-1,2024-01-01,East\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "watch_inbox.py"),
            "--once",
            "--inbox",
            str(inbox_dir),
            "--targets",
            "",
            "--outputs",
            str(out_dir),
            "--wait",
            "0.05",
            "--offline",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert not valid_csv.exists()
    assert not bad_csv.exists()

    processed_files = list((inbox_dir / "processed").glob("*_valid_sales.csv"))
    assert len(processed_files) == 1

    failed_files = list((inbox_dir / "failed").glob("*_broken_sales.csv"))
    error_logs = list((inbox_dir / "failed").glob("*_error.txt"))
    assert len(failed_files) == 1
    assert len(error_logs) == 1
    assert "MissingRequiredColumnsError" in error_logs[0].read_text(encoding="utf-8")

    pdf_out = out_dir / "executive_sales_report.pdf"
    assert pdf_out.exists()
    assert pdf_out.stat().st_size >= 1024


def test_app_load_pipeline_status_helper(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_status.json"
    assert load_pipeline_status(missing_path) is None

    corrupt_path = tmp_path / "corrupt_status.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert load_pipeline_status(corrupt_path) is None

    valid_path = tmp_path / "pipeline_status.json"
    payload = {
        "last_run_at": "2026-12-09T05:00:00+00:00",
        "source_file": "Sample - Superstore.csv",
        "elapsed_sec": 1.23,
        "status": "success",
    }
    valid_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_pipeline_status(valid_path)
    assert loaded == payload


def test_resolve_csv_path_handles_case_mismatch(tmp_path: Path) -> None:
    resolved_default = resolve_csv_path("data/Sample - Superstore.csv")
    assert resolved_default.exists()

    sub_dir = tmp_path / "MixedCaseDir"
    sub_dir.mkdir()
    csv_file = sub_dir / "SalesFile.csv"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")

    resolved_tmp = resolve_csv_path(tmp_path / "mixedcasedir" / "salesfile.csv")
    assert resolved_tmp.exists()

    missing = tmp_path / "does_not_exist" / "missing.csv"
    assert resolve_csv_path(missing) == missing


def test_auto_generated_targets_when_targets_missing_or_mismatched() -> None:
    import pandas as pd

    sales_df, _ = load_and_validate_sales(REAL_SALES_PATH)
    summary_no_targets = analyze_sales(sales_df, targets_df=None)
    ach_rate = summary_no_targets["overall_kpi"]["overall_achievement_rate_pct"]
    assert ach_rate is not None and isinstance(ach_rate, float) and ach_rate > 0
    assert summary_no_targets["metadata"]["targets_auto_generated"] is True
    assert summary_no_targets["underperforming_segments"]["summary_counts"]["target_miss_count"] > 0

    # Mismatched year-months (e.g. 2099-01) should also trigger auto target generation
    mismatched_targets = pd.DataFrame(
        [
            {
                "Year-Month": "2099-01",
                "Region": "West",
                "Category": "Furniture",
                "Target_Sales": 5000.0,
            }
        ]
    )
    summary_mismatched = analyze_sales(sales_df, targets_df=mismatched_targets)
    assert summary_mismatched["overall_kpi"]["overall_achievement_rate_pct"] is not None
    assert summary_mismatched["metadata"]["targets_auto_generated"] is True


def test_format_kst_timestamp_converts_utc_to_kst() -> None:
    assert (
        format_kst_timestamp("2026-12-09T06:05:28.123456+00:00")
        == "2026-12-09 15:05:28 (KST)"
    )
    assert format_kst_timestamp(None) == "기록 없음"


def test_korean_pdf_font_cid_fallback_packages_txt_and_kpi_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    packages_file = PROJECT_ROOT / "packages.txt"
    assert packages_file.exists()
    assert "fonts-nanum" in packages_file.read_text(encoding="utf-8")

    summary_path = PROJECT_ROOT / "outputs" / "analysis_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    html_text = generate_executive_report(
        summary=summary_data,
        strategy_plan=PROJECT_ROOT / "outputs" / "strategy_plan.json",
        output_path=None,
    )

    parser = _ReportHTMLParser()
    parser.feed(html_text)
    parser.close()
    kpi_blocks = [b for b in parser.blocks if b["type"] == "kpi_summary"]
    assert len(kpi_blocks) >= 1
    assert len(kpi_blocks[0]["items"]) >= 4

    # Simulate Linux container with zero TTF/TTC files on disk -> must use Korean CID fallback, NOT Helvetica
    monkeypatch.setattr(Path, "exists", lambda self: False)
    reg_font, bold_font = _register_reportlab_fonts()
    assert reg_font == "HYSMyeongJo-Medium"
    assert bold_font == "HYSMyeongJo-Medium"

    cid_pdf = tmp_path / "cid_korean_report.pdf"
    _render_html_to_pdf_reportlab(
        html_text=html_text,
        pdf_file=cid_pdf,
        summary=summary_data,
    )
    assert cid_pdf.stat().st_size > 1024
    assert cid_pdf.read_bytes()[:4] == b"%PDF"
