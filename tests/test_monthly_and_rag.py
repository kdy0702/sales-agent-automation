"""Regression and feature tests for monthly multi/incremental upload, closing-month dual view, and culture RAG."""

from __future__ import annotations

from pathlib import Path

from src.agent import generate_strategy_plan
from src.analytics import analyze_sales, compute_monthly_closing_view
from src.app import load_and_merge_uploaded_sales
from src.ingestion import (
    load_and_validate_sales,
    merge_and_deduplicate_sales,
    resolve_csv_path,
)
from src.report_generator import generate_executive_report, generate_pdf_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONTHLY_ERP_DIR = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_erp")
KB_DIR = PROJECT_ROOT / "knowledge_base"
DEMO_GUIDELINE_PATH = PROJECT_ROOT / "demo_files" / "q4_profit_guideline.md"


def test_monthly_erp_split_files_exist_and_sum_to_2017() -> None:
    assert MONTHLY_ERP_DIR.exists()
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    assert len(files) == 12

    total_rows = 0
    for idx, fpath in enumerate(files, start=1):
        assert fpath.name == f"sales_2017_{idx:02d}.csv"
        df, rep = load_and_validate_sales(fpath)
        assert not df.empty
        assert rep["valid_rows"] == len(df)
        assert set(df["Year-Month"].unique()) == {f"2017-{idx:02d}"}
        total_rows += len(df)

    assert total_rows == 3312


def test_merge_and_deduplicate_sales_batch_and_incremental() -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    batch_11 = [(f.name, f.read_bytes()) for f in files[:11]]

    merged_11, rep_11, names_11, errs_11 = load_and_merge_uploaded_sales(batch_11)
    assert errs_11 == []
    assert len(names_11) == 11
    assert merged_11 is not None
    assert rep_11["duplicates_removed"] == 0
    months_11 = sorted(merged_11["Year-Month"].unique().tolist())
    assert months_11 == [f"2017-{m:02d}" for m in range(1, 12)]

    # Incremental append: re-upload month 11 (duplicate) + month 12 (new)
    append_payload = [
        (files[10].name, files[10].read_bytes()),
        (files[11].name, files[11].read_bytes()),
    ]
    merged_12, rep_12, names_12, errs_12 = load_and_merge_uploaded_sales(
        append_payload, existing_df=merged_11
    )
    assert errs_12 == []
    assert len(names_12) == 2
    assert merged_12 is not None
    assert rep_12["duplicates_removed"] == len(
        load_and_validate_sales(files[10])[0]
    )
    assert len(merged_12) == 3312
    months_12 = sorted(merged_12["Year-Month"].unique().tolist())
    assert months_12 == [f"2017-{m:02d}" for m in range(1, 13)]
    assert merged_12["Order Date"].is_monotonic_increasing

    # Fallback deduplication using accounting-safe key when Row ID is absent
    df_jan, _ = load_and_validate_sales(files[0])
    df_no_row_id = df_jan.drop(columns=["Row ID"])
    deduped_fallback, stats_fb = merge_and_deduplicate_sales(
        [df_no_row_id, df_no_row_id.iloc[:10]]
    )
    assert stats_fb["duplicates_removed"] >= 10
    assert len(deduped_fallback) == len(
        df_no_row_id.drop_duplicates(
            subset=["Order ID", "Product ID", "Sales", "Quantity", "Discount", "Profit"],
            keep="last",
        )
    )


def test_single_month_and_multi_month_targets_never_null() -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))

    # Single-month CSV without explicit targets CSV
    df_jan, rep_jan = load_and_validate_sales(files[0])
    summary_jan = analyze_sales(df_jan, targets_df=None, validation_report=rep_jan)
    assert summary_jan["metadata"]["targets_auto_generated"] is True
    assert summary_jan["overall_kpi"]["overall_achievement_rate_pct"] is not None
    assert summary_jan["overall_kpi"]["total_target_sales"] > 0
    assert summary_jan["overall_kpi"]["monthly_avg_sales"] > 0

    # 12-month merged CSV without explicit targets CSV
    payload_12 = [(f.name, f.read_bytes()) for f in files]
    merged_12, rep_12, _, _ = load_and_merge_uploaded_sales(payload_12)
    assert merged_12 is not None
    summary_12 = analyze_sales(merged_12, targets_df=None, validation_report=rep_12)
    assert summary_12["overall_kpi"]["overall_achievement_rate_pct"] is not None
    assert summary_12["overall_kpi"]["monthly_avg_sales"] > 0
    assert len(summary_12["monthly_trend"]) == 12


def test_compute_monthly_closing_view_dual_metrics() -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    payload_12 = [(f.name, f.read_bytes()) for f in files]
    merged_12, rep_12, _, _ = load_and_merge_uploaded_sales(payload_12)
    assert merged_12 is not None
    summary_12 = analyze_sales(merged_12, targets_df=None, validation_report=rep_12)

    closing_dec = compute_monthly_closing_view(summary_12, target_month="2017-12")
    assert closing_dec["selected_month"] == "2017-12"
    assert closing_dec["prev_month"] == "2017-11"
    assert closing_dec["monthly_avg_sales"] == summary_12["overall_kpi"]["monthly_avg_sales"]
    assert closing_dec["sales"] > 0
    assert closing_dec["achievement_rate_pct"] is not None
    assert closing_dec["sales_mom_pct"] is not None
    assert closing_dec["sales_vs_avg_pct"] is not None
    assert closing_dec["profit_margin_mom_pp"] is not None
    assert closing_dec["total_alerts_count"] == (
        closing_dec["target_miss_count"]
        + closing_dec["margin_erosion_segment_count"]
        + closing_dec["mom_drop_segment_count"]
    )

    # First month has no prior month -> MoM deltas are None cleanly
    closing_jan = compute_monthly_closing_view(summary_12, target_month="2017-01")
    assert closing_jan["selected_month"] == "2017-01"
    assert closing_jan["sales_mom_pct"] is None
    assert closing_jan["profit_margin_mom_pp"] is None


def test_culture_and_q4_guideline_rag_citations_in_strategy_and_report(
    tmp_path: Path,
) -> None:
    assert (KB_DIR / "company_culture.md").exists()
    assert DEMO_GUIDELINE_PATH.exists()

    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    payload_12 = [(f.name, f.read_bytes()) for f in files]
    merged_12, rep_12, _, _ = load_and_merge_uploaded_sales(payload_12)
    assert merged_12 is not None
    summary_12 = analyze_sales(merged_12, targets_df=None, validation_report=rep_12)

    q4_text = DEMO_GUIDELINE_PATH.read_text(encoding="utf-8")
    plan = generate_strategy_plan(
        summary=summary_12,
        output_path=tmp_path / "strategy_q4.json",
        offline=True,
        extra_policy_docs=[("q4_profit_guideline.md", q4_text)],
    )
    assert plan.overall_grounding_verified is True

    all_refs = " | ".join(
        ref for item in plan.strategies for ref in item.policy_references
    )
    assert "company_culture.md" in all_refs
    assert "q4_profit_guideline.md" in all_refs

    html_path = tmp_path / "report_q4.html"
    pdf_path = tmp_path / "report_q4.pdf"
    html_text = generate_executive_report(
        summary=summary_12,
        strategy_plan=plan,
        output_path=html_path,
    )
    assert "조직문화·정책 반영 근거:" in html_text
    assert "company_culture.md" in html_text
    assert "q4_profit_guideline.md" in html_text

    out_pdf = generate_pdf_report(html_path=html_path, pdf_path=pdf_path)
    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 1024
    assert out_pdf.read_bytes()[:4] == b"%PDF"
