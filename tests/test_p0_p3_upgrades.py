"""Unit tests for P0-P3 engineering and product upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.agent import (
    _normalize_llm_plan_payload,
    compute_policy_strategy_diff,
    generate_strategy_plan,
)
from src.analytics import (
    analyze_sales,
    build_loss_drilldown,
    compute_monthly_closing_view,
    simulate_discount_cap_impact,
)
from src.ingestion import (
    load_and_validate_sales,
    merge_and_deduplicate_sales,
    resolve_csv_path,
)
from src.localization import normalize_entity_to_english
from src.rag import extract_policy_discount_overrides, retrieve_policies_batch
from src.report_generator import generate_executive_report, generate_pdf_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"
MONTHLY_ERP_DIR = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_erp")
DEMO_GUIDELINE_PATH = PROJECT_ROOT / "demo_files" / "q4_profit_guideline.md"


def _load_real_summary() -> dict:
    return json.loads(REAL_SUMMARY_PATH.read_text(encoding="utf-8"))


# 1. P0-1: Korean cited_metrics identifiers and policy threshold constants pass verify_grounding
def test_korean_cited_metrics_and_policy_constants_pass_grounding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _load_real_summary()
    tables_rec = next(
        s for s in summary["by_sub_category"] if s["sub_category"] == "Tables"
    )
    mock_payload = {
        "executive_diagnosis": (
            f"가구 > 테이블 매출액 ${tables_rec['sales']:,.2f}, "
            f"영업이익 -${abs(tables_rec['profit']):,.2f} 점검이 필요합니다."
        ),
        "strategies": [
            {
                "priority": 1,
                "target_segment": "가구 > 테이블 (전체 기간 세부 품목)",
                "issue_type": "Margin Erosion",
                "root_cause": (
                    f"가구 > 테이블 매출액 ${tables_rec['sales']:,.2f}, 평균 할인율 "
                    f"{tables_rec['avg_discount_pct']}%로 영업이익 -${abs(tables_rec['profit']):,.2f} 발생 "
                    "(사내 IT 기기 기준 18% 및 가구 상한 15% 초과 수준)"
                ),
                "action_plan": {
                    "actions": ["할인 상한 10% 적용"],
                    "recommended_discount_cap_pct": "10%",
                    "owner": "가구 상품기획팀",
                    "expected_sales_recovery": 10000.0,
                    "expected_profit_recovery": 20000.0,
                    "expected_impact_summary": "적자 해소 기대",
                },
                "cited_metrics": {
                    "sales": tables_rec["sales"],
                    "profit": tables_rec["profit"],
                    "profit_margin_pct": tables_rec["profit_margin_pct"],
                    "avg_discount_pct": tables_rec["avg_discount_pct"],
                    "target_sales": 0.0,  # null artifact in sub_category
                    "category": "가구",  # Korean label returned by LLM
                    "sub_category": "테이블",  # Korean label returned by LLM
                },
            }
        ],
    }

    assert normalize_entity_to_english("가구") == "Furniture"
    assert normalize_entity_to_english("테이블") == "Tables"
    assert normalize_entity_to_english("중부") == "Central"

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-grounding")
    monkeypatch.setattr(
        "src.agent._call_nvidia_nim_api",
        lambda prompt, api_key: (mock_payload, "nvidia/nemotron-3.5-lightning-30b-a3b"),
    )

    plan = generate_strategy_plan(
        summary=summary,
        output_path=tmp_path / "korean_cited_plan.json",
        offline=False,
    )
    assert plan.overall_grounding_verified is True
    assert plan.verified_count == 1
    assert plan.strategies[0].cited_metrics.category == "Furniture"
    assert plan.strategies[0].cited_metrics.sub_category == "Tables"


# 2. P1-1 & P1-2: Batch RAG, Q4 guideline discount cap override, and policy diff
def test_batch_rag_policy_override_and_diff(tmp_path: Path) -> None:
    q4_text = DEMO_GUIDELINE_PATH.read_text(encoding="utf-8")
    overrides = extract_policy_discount_overrides([("q4_profit_guideline.md", q4_text)])
    assert "Furniture" in overrides
    assert overrides["Furniture"][0] == 10.0

    batch = retrieve_policies_batch(
        ["가구 테이블 할인 상한", "중부 권역 적자 대응"],
        extra_docs=[("q4_profit_guideline.md", q4_text)],
        top_k=3,
        offline=True,
    )
    assert len(batch) == 2
    assert all(len(res) >= 1 for res in batch)

    summary = _load_real_summary()
    base_plan = generate_strategy_plan(
        summary=summary, output_path=tmp_path / "base.json", offline=True
    )
    q4_plan = generate_strategy_plan(
        summary=summary,
        output_path=tmp_path / "q4.json",
        offline=True,
        extra_policy_docs=[("q4_profit_guideline.md", q4_text)],
    )
    # Bookcases offline cap drops from 12.0% to <= 10.0% when Q4 guideline is loaded
    bookcase_q4 = next(
        s for s in q4_plan.strategies if s.cited_metrics.sub_category == "Bookcases"
    )
    assert bookcase_q4.action_plan.recommended_discount_cap_pct == 10.0
    diff_notes = compute_policy_strategy_diff(
        base_plan, q4_plan, extra_doc_names=["q4_profit_guideline.md"]
    )
    assert len(diff_notes) >= 1


# 3. P2-1 & P2-2: Revenue-weighted discount and single-month provisional target metadata
def test_weighted_discount_and_provisional_target_flag() -> None:
    jan_file = MONTHLY_ERP_DIR / "sales_2017_01.csv"
    df_jan, rep_jan = load_and_validate_sales(jan_file)
    summary = analyze_sales(df_jan, targets_df=None, validation_report=rep_jan)
    assert summary["metadata"]["single_month_provisional_target"] is True
    assert "weighted_avg_discount_pct" in summary["overall_kpi"]
    assert summary["overall_kpi"]["weighted_avg_discount_pct"] >= 0.0
    assert "weighted_avg_discount_pct" in summary["monthly_trend"][0]


# 4. P2-3: Accounting-safe deduplication keeps split order lines with distinct discount/sales
def test_accounting_safe_dedup_preserves_distinct_order_lines() -> None:
    split_rows = pd.DataFrame(
        [
            {
                "Order ID": "CA-2017-999",
                "Order Date": "2017-12-01",
                "Region": "Central",
                "Category": "Furniture",
                "Sub-Category": "Chairs",
                "Product ID": "FUR-CH-1",
                "Sales": 500.0,
                "Quantity": 2,
                "Discount": 0.0,
                "Profit": 120.0,
            },
            {
                "Order ID": "CA-2017-999",
                "Order Date": "2017-12-01",
                "Region": "Central",
                "Category": "Furniture",
                "Sub-Category": "Chairs",
                "Product ID": "FUR-CH-1",
                "Sales": 200.0,
                "Quantity": 1,
                "Discount": 0.3,
                "Profit": -40.0,
            },
        ]
    )
    merged, stats = merge_and_deduplicate_sales([split_rows, split_rows.iloc[[1]]])
    assert len(merged) == 2
    assert stats["duplicates_removed"] == 1


# 5. P2-4 & P3-1: Loss drilldown and Discount-Cap What-If simulator
def test_loss_drilldown_and_what_if_simulator() -> None:
    dec_df, _ = load_and_validate_sales(MONTHLY_ERP_DIR / "sales_2017_12.csv")
    drill = build_loss_drilldown(dec_df, top_n=5)
    assert len(drill["top_loss_orders"]) > 0
    assert drill["top_loss_orders"][0]["profit"] < 0
    assert len(drill["by_state_loss"]) > 0
    assert len(drill["by_segment"]) > 0

    sim = simulate_discount_cap_impact(
        dec_df,
        category_caps_pct={"Furniture": 10.0, "Office Supplies": 15.0, "Technology": 15.0},
        demand_retention=0.85,
    )
    assert sim["affected_rows"] > 0
    assert sim["estimated_profit_gain"] > 0


# 6. P0-3 & P3-2: Closing-month executive report embeds SVG chart and ReportLab vector PDF
def test_closing_month_report_svg_and_vector_pdf(tmp_path: Path) -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    frames = [load_and_validate_sales(f)[0] for f in files]
    merged_df, _ = merge_and_deduplicate_sales(frames)
    summary = analyze_sales(merged_df, targets_df=None)
    closing = compute_monthly_closing_view(summary, target_month="2017-12")
    plan = generate_strategy_plan(summary=summary, output_path=None, offline=True)

    html_path = tmp_path / "closing_report.html"
    pdf_path = tmp_path / "closing_report.pdf"
    html_text = generate_executive_report(
        summary=summary,
        strategy_plan=plan,
        output_path=html_path,
        closing_view=closing,
    )
    assert "<svg" in html_text
    assert "2017-12 월간 마감" in html_text
    assert "당월 마감 매출 (2017-12)" in html_text

    out_pdf = generate_pdf_report(
        html_path=html_path,
        pdf_path=pdf_path,
        summary=summary,
        highlight_month="2017-12",
    )
    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 2048
    assert out_pdf.read_bytes()[:4] == b"%PDF"


def test_report_layout_prevents_horizontal_overflow_and_cleans_tokens(
    tmp_path: Path,
) -> None:
    from src.localization import localize_segment_text

    cleaned = localize_segment_text(
        "중부(Central) avg_discount_pct 26.13% MoM_drop 의자(Chairs)"
    )
    assert cleaned == "중부 평균 할인율 26.13% 전월 대비 급락 의자"

    summary = _load_real_summary()
    plan = generate_strategy_plan(summary=summary, output_path=None, offline=True)
    html_text = generate_executive_report(
        summary=summary,
        strategy_plan=plan,
        output_path=tmp_path / "layout_report.html",
    )
    assert "table-layout: fixed;" in html_text
    assert "<colgroup>" in html_text
    assert "td.impact-cell" in html_text
