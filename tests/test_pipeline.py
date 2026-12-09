"""Automated test suite for M1 (ingestion), target generation, and M2 (analytics)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_targets import generate_monthly_targets
from src.analytics import (
    analyze_sales,
    is_margin_erosion,
    is_mom_drop,
    is_target_miss,
    run_analysis_pipeline,
    safe_achievement_rate,
    save_analysis_summary,
)
from src.ingestion import (
    MissingRequiredColumnsError,
    ingest_data,
    load_and_validate_sales,
    load_and_validate_targets,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SALES_PATH = PROJECT_ROOT / "data" / "Sample - Superstore.csv"
REAL_TARGETS_PATH = PROJECT_ROOT / "data" / "monthly_targets.csv"


def _make_sales_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal valid sales DataFrame for unit tests."""
    defaults = {
        "Order ID": "CA-2024-0001",
        "Order Date": "2024-01-15",
        "Region": "West",
        "Category": "Furniture",
        "Sub-Category": "Chairs",
        "Sales": 100.0,
        "Quantity": 2,
        "Discount": 0.0,
        "Profit": 20.0,
    }
    if not rows:
        df = pd.DataFrame(columns=[*defaults.keys(), "Year-Month"])
        df["Order Date"] = pd.to_datetime(df["Order Date"])
        return df
    normalized = [{**defaults, **row} for row in rows]
    df = pd.DataFrame(normalized)
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Year-Month"] = df["Order Date"].dt.to_period("M").astype(str)
    return df


def _make_targets_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal valid targets DataFrame for unit tests."""
    defaults = {
        "Year-Month": "2024-01",
        "Region": "West",
        "Category": "Furniture",
        "Target_Sales": 100.0,
    }
    normalized = [{**defaults, **row} for row in rows]
    return pd.DataFrame(normalized)


# 1. Normal load & encoding fallback on real Superstore dataset + targets
def test_normal_load_superstore_and_targets() -> None:
    sales_df, targets_df, report = ingest_data(REAL_SALES_PATH, REAL_TARGETS_PATH)

    assert len(sales_df) == 9994
    assert report["total_rows"] == 9994
    assert report["valid_rows"] == 9994
    assert report["dropped_rows"] == 0
    assert report["sales_report"]["encoding_used"] in ("cp1252", "latin1")
    assert any("fallback encoding" in w for w in report["warnings"])

    assert targets_df is not None
    assert len(targets_df) == 576
    assert list(targets_df.columns) == [
        "Year-Month",
        "Region",
        "Category",
        "Target_Sales",
    ]


# 2. Encoding fallback test with non-UTF-8 (cp1252 / latin1) bytes
@pytest.mark.parametrize("encoding", ["cp1252", "latin1"])
def test_encoding_fallback_non_utf8_csv(tmp_path: Path, encoding: str) -> None:
    csv_path = tmp_path / f"sales_{encoding}.csv"
    content = (
        "Order ID,Order Date,Region,Category,Sub-Category,Product Name,Sales,Quantity,Discount,Profit\n"
        "CA-2024-1001,01/15/2024,East,Technology,Phones,Café\u00a0Stand,250.0,2,0.1,50.0\n"
    )
    csv_path.write_bytes(content.encode(encoding))

    df, report = load_and_validate_sales(csv_path)

    assert len(df) == 1
    assert report["encoding_used"] == "cp1252"
    assert report["dropped_rows"] == 0
    assert any("fallback encoding" in w for w in report["warnings"])


# 3. Missing required columns raises MissingRequiredColumnsError (sales CSV)
def test_missing_required_columns_sales_raises_clear_error(tmp_path: Path) -> None:
    bad_csv = tmp_path / "missing_cols.csv"
    bad_csv.write_text(
        "Order ID,Order Date,Region,Category,Sub-Category,Quantity,Discount\n"
        "CA-1,2024-01-01,West,Furniture,Chairs,2,0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(MissingRequiredColumnsError) as exc_info:
        load_and_validate_sales(bad_csv)

    assert set(exc_info.value.missing_columns) == {"Sales", "Profit"}
    assert "Sales" in str(exc_info.value)
    assert "Profit" in str(exc_info.value)


# 4. Missing required columns raises MissingRequiredColumnsError (targets CSV)
def test_missing_required_columns_targets_raises_error(tmp_path: Path) -> None:
    bad_targets = tmp_path / "missing_target_col.csv"
    bad_targets.write_text(
        "Year-Month,Region,Category\n2024-01,West,Furniture\n",
        encoding="utf-8",
    )

    with pytest.raises(MissingRequiredColumnsError) as exc_info:
        load_and_validate_targets(bad_targets)

    assert exc_info.value.missing_columns == ["Target_Sales"]


# 5. Dirty data cleaning (invalid date, NaN, negative qty, invalid discount)
def test_dirty_data_cleaning_drops_bad_rows_without_crash(tmp_path: Path) -> None:
    dirty_csv = tmp_path / "dirty_sales.csv"
    dirty_csv.write_text(
        "Order ID,Order Date,Region,Category,Sub-Category,Sales,Quantity,Discount,Profit\n"
        "ORD-1,2024-01-10,West,Furniture,Chairs,200.0,2,0.1,30.0\n"
        "ORD-2,not-a-date,West,Furniture,Chairs,150.0,1,0.0,20.0\n"
        "ORD-3,2024-01-12,East,Technology,Phones,,3,0.0,10.0\n"
        "ORD-4,2024-01-13,South,Office Supplies,Paper,50.0,0,0.0,5.0\n"
        "ORD-5,2024-01-14,Central,Furniture,Tables,300.0,-2,0.2,-20.0\n"
        "ORD-6,2024-01-15,West,Technology,Machines,400.0,1,1.5,-50.0\n"
        "ORD-7,2024-01-16,West,Technology,Accessories,120.0,1,-0.1,15.0\n",
        encoding="utf-8",
    )

    clean_df, report = load_and_validate_sales(dirty_csv)

    assert report["total_rows"] == 7
    assert report["valid_rows"] == 1
    assert report["dropped_rows"] == 6
    assert report["drop_reasons"] == {
        "invalid_order_date": 1,
        "missing_values": 1,
        "non_positive_quantity": 2,
        "invalid_discount": 2,
    }
    assert clean_df["Order ID"].tolist() == ["ORD-1"]
    assert len(report["warnings"]) >= 4


# 6. Zero Target_Sales boundary test (ZeroDivisionError guard)
def test_target_sales_zero_no_zero_division_error(tmp_path: Path) -> None:
    sales_df = _make_sales_df([{"Sales": 500.0, "Profit": 100.0}])
    targets_df = _make_targets_df([{"Target_Sales": 0.0}])

    assert safe_achievement_rate(500.0, 0.0) is None
    assert is_target_miss(500.0, 0.0) is False

    summary = analyze_sales(sales_df, targets_df)
    assert summary["overall_kpi"]["overall_achievement_rate_pct"] is None
    assert summary["monthly_trend"][0]["achievement_rate_pct"] is None
    assert summary["monthly_trend"][0]["is_target_miss"] is False
    assert (
        summary["underperforming_segments"]["summary_counts"][
            "zero_target_skipped_count"
        ]
        == 1
    )

    out_path = save_analysis_summary(summary, tmp_path / "zero_target.json")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["overall_kpi"]["overall_achievement_rate_pct"] is None


# 7. Target achievement rate boundary: 79.9% (Target Miss) vs 80.0% (Normal)
def test_achievement_rate_boundary_79_9_vs_80_0() -> None:
    assert is_target_miss(79.9, 100.0) is True
    assert is_target_miss(80.0, 100.0) is False

    sales_df = _make_sales_df(
        [
            {"Order ID": "O1", "Order Date": "2024-01-10", "Region": "East", "Sales": 79.9},
            {"Order ID": "O2", "Order Date": "2024-01-10", "Region": "West", "Sales": 80.0},
        ]
    )
    targets_df = _make_targets_df(
        [
            {"Year-Month": "2024-01", "Region": "East", "Category": "Furniture", "Target_Sales": 100.0},
            {"Year-Month": "2024-01", "Region": "West", "Category": "Furniture", "Target_Sales": 100.0},
        ]
    )

    summary = analyze_sales(sales_df, targets_df)
    miss_regions = [item["region"] for item in summary["underperforming_segments"]["target_miss"]]
    assert miss_regions == ["East"]
    assert summary["underperforming_segments"]["target_miss"][0]["achievement_rate_pct"] == 79.9


# 8. Margin Erosion detection with >= 20% discount + loss
def test_margin_erosion_high_discount_and_loss() -> None:
    sales_df = _make_sales_df(
        [
            {
                "Order ID": "O1",
                "Region": "Central",
                "Category": "Furniture",
                "Sub-Category": "Tables",
                "Sales": 500.0,
                "Discount": 0.30,
                "Profit": -120.0,
            },
            {
                "Order ID": "O2",
                "Region": "West",
                "Category": "Technology",
                "Sub-Category": "Phones",
                "Sales": 500.0,
                "Discount": 0.10,
                "Profit": 100.0,
            },
        ]
    )

    summary = analyze_sales(sales_df)
    subcat_erosion = summary["underperforming_segments"]["margin_erosion"]["by_sub_category"]
    seg_erosion = summary["underperforming_segments"]["margin_erosion"]["by_region_category_month"]

    assert len(subcat_erosion) == 1
    assert subcat_erosion[0]["sub_category"] == "Tables"
    assert subcat_erosion[0]["profit"] == -120.0
    assert subcat_erosion[0]["avg_discount_pct"] == 30.0

    assert len(seg_erosion) == 1
    assert seg_erosion[0]["region"] == "Central"
    assert "margin_erosion" in seg_erosion[0]["flags"]


# 9. Margin Erosion exact boundary conditions
def test_margin_erosion_exact_boundary_conditions() -> None:
    # Margin 4.9% + Discount 20.0% -> Margin Erosion
    assert is_margin_erosion(sales=100.0, profit=4.9, avg_discount=0.20) is True
    # Margin 5.0% + Discount 20.0% -> Normal
    assert is_margin_erosion(sales=100.0, profit=5.0, avg_discount=0.20) is False
    # Margin 4.0% + Discount 19.0% (positive profit) -> Normal
    assert is_margin_erosion(sales=100.0, profit=4.0, avg_discount=0.19) is False
    # Profit < 0 regardless of discount -> Margin Erosion
    assert is_margin_erosion(sales=100.0, profit=-0.01, avg_discount=0.0) is True


# 10. MoM Drop boundary: -15.0% (Flagged) vs -14.9% (Normal)
def test_mom_drop_boundary_minus_15_vs_minus_14_9() -> None:
    assert is_mom_drop(85.0, 100.0) is True
    assert is_mom_drop(85.1, 100.0) is False
    assert is_mom_drop(50.0, 0.0) is False

    sales_df = _make_sales_df(
        [
            {"Order ID": "O1", "Order Date": "2024-01-15", "Sales": 1000.0},
            {"Order ID": "O2", "Order Date": "2024-02-15", "Sales": 850.0},   # -15.0%
            {"Order ID": "O3", "Order Date": "2024-03-15", "Sales": 723.35},  # -14.9%
        ]
    )
    summary = analyze_sales(sales_df)
    mom_months = [m["year_month"] for m in summary["underperforming_segments"]["mom_drop"]["monthly_overall"]]
    assert mom_months == ["2024-02"]


# 11. Multi-flag critical segment detection (all 3 flags triggered)
def test_multi_flag_critical_segment_detection() -> None:
    sales_df = _make_sales_df(
        [
            {
                "Order ID": "O1",
                "Order Date": "2024-01-10",
                "Region": "South",
                "Category": "Furniture",
                "Sales": 1000.0,
                "Discount": 0.0,
                "Profit": 200.0,
            },
            {
                "Order ID": "O2",
                "Order Date": "2024-02-10",
                "Region": "South",
                "Category": "Furniture",
                "Sales": 500.0,    # 50% of 1000 target (<80%) & -50% MoM (<=-15%)
                "Discount": 0.30,  # >=20% discount & negative profit
                "Profit": -80.0,
            },
        ]
    )
    targets_df = _make_targets_df(
        [
            {"Year-Month": "2024-01", "Region": "South", "Category": "Furniture", "Target_Sales": 900.0},
            {"Year-Month": "2024-02", "Region": "South", "Category": "Furniture", "Target_Sales": 1000.0},
        ]
    )

    summary = analyze_sales(sales_df, targets_df)
    critical = summary["underperforming_segments"]["multi_flag_critical"]
    assert len(critical) == 1
    assert critical[0]["year_month"] == "2024-02"
    assert critical[0]["flag_count"] == 3
    assert set(critical[0]["flags"]) == {"target_miss", "margin_erosion", "mom_drop"}


# 12. Target generation rule verification (first 3 months avg*1.05, month 4+ prev3*1.08)
def test_generate_targets_moving_average_and_initial_3_months(tmp_path: Path) -> None:
    raw_csv = tmp_path / "synthetic_sales.csv"
    raw_csv.write_text(
        "Order ID,Order Date,Region,Category,Sub-Category,Sales,Quantity,Discount,Profit\n"
        "O1,2024-01-10,West,Furniture,Chairs,100.0,1,0.0,10.0\n"
        "O2,2024-02-10,West,Furniture,Chairs,200.0,1,0.0,20.0\n"
        "O3,2024-03-10,West,Furniture,Chairs,300.0,1,0.0,30.0\n"
        "O4,2024-04-10,West,Furniture,Chairs,400.0,1,0.0,40.0\n"
        "O5,2024-05-10,West,Furniture,Chairs,500.0,1,0.0,50.0\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "targets.csv"
    targets_df = generate_monthly_targets(raw_csv, out_csv)

    assert out_csv.exists()
    assert len(targets_df) == 5
    # Overall monthly avg = (100+200+300+400+500)/5 = 300.0 -> initial 3 months = 300*1.05 = 315.0
    # Month 4 = mean(100,200,300)*1.08 = 200*1.08 = 216.0
    # Month 5 = mean(200,300,400)*1.08 = 300*1.08 = 324.0
    expected = [315.0, 315.0, 315.0, 216.0, 324.0]
    assert targets_df["Target_Sales"].tolist() == expected


# 13. Empty DataFrame safe handling (including all-dirty CSV)
def test_empty_dataframe_safe_handling(tmp_path: Path) -> None:
    empty_sales = _make_sales_df([])
    summary = analyze_sales(empty_sales)

    assert summary["overall_kpi"]["total_sales"] == 0.0
    assert summary["overall_kpi"]["overall_profit_margin_pct"] is None
    assert summary["monthly_trend"] == []
    assert summary["underperforming_segments"]["summary_counts"]["target_miss_count"] == 0

    all_dirty_csv = tmp_path / "all_dirty.csv"
    all_dirty_csv.write_text(
        "Order ID,Order Date,Region,Category,Sub-Category,Sales,Quantity,Discount,Profit\n"
        "ORD-1,bad-date,West,Furniture,Chairs,100.0,1,0.0,10.0\n",
        encoding="utf-8",
    )
    clean_df, report = load_and_validate_sales(all_dirty_csv)
    dirty_summary = analyze_sales(clean_df, validation_report=report)
    assert dirty_summary["validation_report"]["dropped_rows"] == 1
    assert dirty_summary["overall_kpi"]["total_orders"] == 0


# 14. Full end-to-end M1 -> M2 pipeline and strict JSON export
def test_end_to_end_pipeline_and_json_export(tmp_path: Path) -> None:
    output_json = tmp_path / "analysis_summary.json"
    summary = run_analysis_pipeline(
        sales_path=REAL_SALES_PATH,
        targets_path=REAL_TARGETS_PATH,
        output_path=output_json,
    )

    assert output_json.exists()
    loaded = json.loads(output_json.read_text(encoding="utf-8"))

    assert loaded["overall_kpi"]["total_orders"] == summary["overall_kpi"]["total_orders"]
    assert loaded["overall_kpi"]["date_range"]["months_count"] == 48
    assert len(loaded["by_region"]) == 4
    assert len(loaded["by_category"]) == 3
    assert len(loaded["by_sub_category"]) == 17
    assert loaded["underperforming_segments"]["summary_counts"]["zero_target_skipped_count"] == 0
