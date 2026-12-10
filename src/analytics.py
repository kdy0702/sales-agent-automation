"""M2: Core sales analytics, KPI aggregation, and 3-tier underperformance detection."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion import ensure_targets_for_sales, ingest_data

TARGET_ACHIEVEMENT_THRESHOLD_PCT: float = 80.0
PROFIT_MARGIN_THRESHOLD_PCT: float = 5.0
DISCOUNT_THRESHOLD_PCT: float = 20.0
MOM_DROP_THRESHOLD_PCT: float = -15.0
EPS: float = 1e-9


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a non-bool finite real number."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _round_or_none(value: float | None, digits: int = 2) -> float | None:
    """Round finite numbers cleanly, returning None for non-finite values."""
    if not _is_finite_number(value):
        return None
    return round(float(value), digits)


def safe_achievement_rate(
    sales: float, target_sales: float | None
) -> float | None:
    """Compute target achievement percentage safely without ZeroDivisionError."""
    if not _is_finite_number(sales) or not _is_finite_number(target_sales):
        return None
    target_val = float(target_sales)
    if target_val <= 0.0:
        return None
    return (float(sales) / target_val) * 100.0


def safe_profit_margin(profit: float, sales: float) -> float | None:
    """Compute profit margin percentage safely without ZeroDivisionError."""
    if not _is_finite_number(profit) or not _is_finite_number(sales):
        return None
    sales_val = float(sales)
    if sales_val <= 0.0:
        return None
    return (float(profit) / sales_val) * 100.0


def safe_mom_growth(
    current_sales: float, prev_sales: float | None
) -> float | None:
    """Compute month-over-month sales growth percentage safely."""
    if not _is_finite_number(current_sales) or not _is_finite_number(prev_sales):
        return None
    prev_val = float(prev_sales)
    if prev_val <= 0.0:
        return None
    return ((float(current_sales) - prev_val) / prev_val) * 100.0


def is_target_miss(sales: float, target_sales: float | None) -> bool:
    """Flag True when target > 0 and achievement rate < 80.0%."""
    rate = safe_achievement_rate(sales, target_sales)
    if rate is None:
        return False
    return rate < (TARGET_ACHIEVEMENT_THRESHOLD_PCT - EPS)


def is_margin_erosion(
    sales: float, profit: float, avg_discount: float
) -> bool:
    """Flag True when profit < 0, OR (margin < 5.0% AND avg_discount >= 20.0%).

    Note: avg_discount is expected in [0.0, 1.0] scale.
    """
    if not _is_finite_number(profit):
        return False
    profit_val = float(profit)
    if profit_val < -EPS:
        return True

    if not _is_finite_number(sales) or not _is_finite_number(avg_discount):
        return False
    sales_val = float(sales)
    if sales_val <= EPS:
        return False

    margin_pct = (profit_val / sales_val) * 100.0
    discount_pct = float(avg_discount) * 100.0
    return (
        margin_pct < (PROFIT_MARGIN_THRESHOLD_PCT - EPS)
        and discount_pct >= (DISCOUNT_THRESHOLD_PCT - EPS)
    )


def is_mom_drop(current_sales: float, prev_sales: float | None) -> bool:
    """Flag True when prev_sales > 0 and MoM growth <= -15.0%."""
    growth = safe_mom_growth(current_sales, prev_sales)
    if growth is None:
        return False
    return growth <= (MOM_DROP_THRESHOLD_PCT + EPS)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types to native Python types and NaN/Inf to None."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is pd.NA:
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _prepare_sales_frame(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of sales_df with Year-Month ensured."""
    work = sales_df.copy()
    if work.empty:
        if "Year-Month" not in work.columns:
            work["Year-Month"] = pd.Series(dtype="object")
        return work

    if "Year-Month" not in work.columns:
        parsed_dates = pd.to_datetime(work["Order Date"], errors="coerce")
        work["Year-Month"] = parsed_dates.dt.to_period("M").astype(str)
    else:
        work["Year-Month"] = work["Year-Month"].astype(str)

    return work


def _aggregate_targets_map(
    targets_df: pd.DataFrame | None, group_cols: list[str]
) -> dict[Any, float]:
    """Sum Target_Sales by group_cols into a lookup dict."""
    if targets_df is None or targets_df.empty:
        return {}
    grouped = targets_df.groupby(group_cols, as_index=False)["Target_Sales"].sum()
    if len(group_cols) == 1:
        col = group_cols[0]
        return {
            str(row[col]): float(row["Target_Sales"])
            for _, row in grouped.iterrows()
        }
    return {
        tuple(str(row[c]) for c in group_cols): float(row["Target_Sales"])
        for _, row in grouped.iterrows()
    }


def _safe_weighted_discount_pct(df: pd.DataFrame) -> float:
    """Compute revenue-weighted average discount percentage safely."""
    if df.empty or "Sales" not in df.columns or "Discount" not in df.columns:
        return 0.0
    total_sales = float(df["Sales"].sum())
    if total_sales > EPS:
        weighted = float((df["Sales"] * df["Discount"]).sum()) / total_sales
        return round(weighted * 100.0, 2)
    return round(float(df["Discount"].mean()) * 100.0, 2)


def analyze_sales(
    sales_df: pd.DataFrame,
    targets_df: pd.DataFrame | None = None,
    validation_report: dict[str, Any] | None = None,
    auto_generate_targets: bool = True,
) -> dict[str, Any]:
    """Run M2 analytics on validated sales and optional targets DataFrames."""
    work = _prepare_sales_frame(sales_df)
    targets_auto_generated = False
    if not work.empty and auto_generate_targets:
        targets_df, targets_auto_generated = ensure_targets_for_sales(work, targets_df)
    has_targets = targets_df is not None and not targets_df.empty

    months_count = int(work["Year-Month"].nunique()) if not work.empty else 0
    metadata: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "currency": "USD",
        "targets_auto_generated": targets_auto_generated,
        "single_month_provisional_target": bool(
            targets_auto_generated and months_count == 1
        ),
        "thresholds": {
            "target_achievement_min_pct": TARGET_ACHIEVEMENT_THRESHOLD_PCT,
            "margin_erosion_profit_lt": 0.0,
            "margin_erosion_margin_lt_pct": PROFIT_MARGIN_THRESHOLD_PCT,
            "margin_erosion_discount_gte_pct": DISCOUNT_THRESHOLD_PCT,
            "mom_drop_lte_pct": MOM_DROP_THRESHOLD_PCT,
        },
    }

    report_block = (
        validation_report
        if validation_report is not None
        else {
            "total_rows": int(len(work)),
            "valid_rows": int(len(work)),
            "dropped_rows": 0,
            "warnings": [],
        }
    )

    if work.empty:
        empty_summary: dict[str, Any] = {
            "metadata": metadata,
            "validation_report": report_block,
            "overall_kpi": {
                "total_sales": 0.0,
                "total_profit": 0.0,
                "overall_profit_margin_pct": None,
                "avg_discount_pct": 0.0,
                "weighted_avg_discount_pct": 0.0,
                "total_orders": 0,
                "total_quantity": 0,
                "total_target_sales": (
                    round(float(targets_df["Target_Sales"].sum()), 2)
                    if has_targets
                    else None
                ),
                "overall_achievement_rate_pct": None,
                "monthly_avg_sales": 0.0,
                "monthly_avg_profit": 0.0,
                "date_range": {"start": None, "end": None, "months_count": 0},
            },
            "monthly_trend": [],
            "by_region": [],
            "by_category": [],
            "by_region_category": [],
            "by_sub_category": [],
            "underperforming_segments": {
                "target_miss": [],
                "margin_erosion": {
                    "by_sub_category": [],
                    "by_region_category_month": [],
                },
                "mom_drop": {
                    "monthly_overall": [],
                    "by_region_category_month": [],
                },
                "multi_flag_critical": [],
                "summary_counts": {
                    "target_miss_count": 0,
                    "margin_erosion_sub_category_count": 0,
                    "margin_erosion_segment_count": 0,
                    "mom_drop_monthly_count": 0,
                    "mom_drop_segment_count": 0,
                    "multi_flag_critical_count": 0,
                    "zero_target_skipped_count": 0,
                },
            },
        }
        return _sanitize_for_json(empty_summary)

    # 1. Overall KPI
    total_sales = float(work["Sales"].sum())
    total_profit = float(work["Profit"].sum())
    avg_discount_raw = float(work["Discount"].mean())
    total_orders = int(work["Order ID"].nunique())
    total_quantity = int(work["Quantity"].sum())
    total_target_sales = (
        float(targets_df["Target_Sales"].sum()) if has_targets else None
    )

    if "Order Date" in work.columns:
        parsed_dates = pd.to_datetime(work["Order Date"], errors="coerce").dropna()
        start_date = (
            parsed_dates.min().strftime("%Y-%m-%d") if not parsed_dates.empty else None
        )
        end_date = (
            parsed_dates.max().strftime("%Y-%m-%d") if not parsed_dates.empty else None
        )
    else:
        start_date = None
        end_date = None

    overall_kpi: dict[str, Any] = {
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "overall_profit_margin_pct": _round_or_none(
            safe_profit_margin(total_profit, total_sales), 2
        ),
        "avg_discount_pct": round(avg_discount_raw * 100.0, 2),
        "weighted_avg_discount_pct": _safe_weighted_discount_pct(work),
        "total_orders": total_orders,
        "total_quantity": total_quantity,
        "total_target_sales": (
            round(total_target_sales, 2) if total_target_sales is not None else None
        ),
        "overall_achievement_rate_pct": _round_or_none(
            safe_achievement_rate(total_sales, total_target_sales), 2
        ),
        "date_range": {
            "start": start_date,
            "end": end_date,
            "months_count": int(work["Year-Month"].nunique()),
        },
    }

    # 2. Monthly trend
    monthly_target_map = _aggregate_targets_map(targets_df, ["Year-Month"])
    monthly_agg = (
        work.groupby("Year-Month", as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
            quantity=("Quantity", "sum"),
        )
        .sort_values("Year-Month")
        .reset_index(drop=True)
    )

    if has_targets:
        all_months = sorted(
            set(monthly_agg["Year-Month"].astype(str)).union(
                set(targets_df["Year-Month"].astype(str))
            )
        )
        monthly_agg = (
            monthly_agg.set_index("Year-Month")
            .reindex(all_months, fill_value=0.0)
            .reset_index()
            .sort_values("Year-Month")
            .reset_index(drop=True)
        )

    monthly_trend: list[dict[str, Any]] = []
    mom_drop_monthly: list[dict[str, Any]] = []
    prev_month_sales: float | None = None

    monthly_weighted_disc = {
        str(ym): _safe_weighted_discount_pct(grp)
        for ym, grp in work.groupby("Year-Month", sort=False)
    }

    for _, row in monthly_agg.iterrows():
        ym = str(row["Year-Month"])
        m_sales = float(row["sales"])
        m_profit = float(row["profit"])
        m_discount = float(row["avg_discount"])
        m_target = monthly_target_map.get(ym) if has_targets else None

        ach_rate = safe_achievement_rate(m_sales, m_target)
        margin_pct = safe_profit_margin(m_profit, m_sales)
        mom_pct = safe_mom_growth(m_sales, prev_month_sales)

        target_miss_flag = is_target_miss(m_sales, m_target)
        margin_erosion_flag = is_margin_erosion(m_sales, m_profit, m_discount)
        mom_drop_flag = is_mom_drop(m_sales, prev_month_sales)

        entry = {
            "year_month": ym,
            "sales": round(m_sales, 2),
            "profit": round(m_profit, 2),
            "profit_margin_pct": _round_or_none(margin_pct, 2),
            "avg_discount_pct": round(m_discount * 100.0, 2),
            "weighted_avg_discount_pct": monthly_weighted_disc.get(
                ym, round(m_discount * 100.0, 2)
            ),
            "target_sales": round(m_target, 2) if m_target is not None else None,
            "achievement_rate_pct": _round_or_none(ach_rate, 2),
            "mom_growth_pct": _round_or_none(mom_pct, 2),
            "order_count": int(row["order_count"]),
            "quantity": int(row["quantity"]),
            "is_target_miss": target_miss_flag,
            "is_margin_erosion": margin_erosion_flag,
            "is_mom_drop": mom_drop_flag,
        }
        monthly_trend.append(entry)
        if mom_drop_flag:
            mom_drop_monthly.append(
                {
                    "year_month": ym,
                    "sales": entry["sales"],
                    "prev_sales": (
                        round(prev_month_sales, 2)
                        if prev_month_sales is not None
                        else None
                    ),
                    "mom_growth_pct": entry["mom_growth_pct"],
                    "profit": entry["profit"],
                }
            )
        prev_month_sales = m_sales

    mom_drop_monthly.sort(
        key=lambda item: (
            item["mom_growth_pct"] if item["mom_growth_pct"] is not None else 0.0
        )
    )

    if monthly_trend:
        overall_kpi["monthly_avg_sales"] = round(
            sum(float(m["sales"]) for m in monthly_trend) / len(monthly_trend), 2
        )
        overall_kpi["monthly_avg_profit"] = round(
            sum(float(m["profit"]) for m in monthly_trend) / len(monthly_trend), 2
        )
    else:
        overall_kpi["monthly_avg_sales"] = 0.0
        overall_kpi["monthly_avg_profit"] = 0.0

    # 3. Region aggregation
    region_target_map = _aggregate_targets_map(targets_df, ["Region"])
    region_agg = (
        work.groupby("Region", as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
            quantity=("Quantity", "sum"),
        )
        .sort_values("sales", ascending=False)
        .reset_index(drop=True)
    )
    by_region: list[dict[str, Any]] = []
    for _, row in region_agg.iterrows():
        reg = str(row["Region"])
        r_sales = float(row["sales"])
        r_profit = float(row["profit"])
        r_discount = float(row["avg_discount"])
        r_target = region_target_map.get(reg) if has_targets else None
        by_region.append(
            {
                "region": reg,
                "sales": round(r_sales, 2),
                "profit": round(r_profit, 2),
                "profit_margin_pct": _round_or_none(
                    safe_profit_margin(r_profit, r_sales), 2
                ),
                "avg_discount_pct": round(r_discount * 100.0, 2),
                "order_count": int(row["order_count"]),
                "quantity": int(row["quantity"]),
                "sales_share_pct": _round_or_none(
                    (r_sales / total_sales * 100.0) if total_sales > 0 else None, 2
                ),
                "target_sales": round(r_target, 2) if r_target is not None else None,
                "achievement_rate_pct": _round_or_none(
                    safe_achievement_rate(r_sales, r_target), 2
                ),
                "is_target_miss": is_target_miss(r_sales, r_target),
                "is_margin_erosion": is_margin_erosion(r_sales, r_profit, r_discount),
            }
        )

    # 4. Category aggregation
    category_target_map = _aggregate_targets_map(targets_df, ["Category"])
    category_agg = (
        work.groupby("Category", as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
            quantity=("Quantity", "sum"),
        )
        .sort_values("sales", ascending=False)
        .reset_index(drop=True)
    )
    by_category: list[dict[str, Any]] = []
    for _, row in category_agg.iterrows():
        cat = str(row["Category"])
        c_sales = float(row["sales"])
        c_profit = float(row["profit"])
        c_discount = float(row["avg_discount"])
        c_target = category_target_map.get(cat) if has_targets else None
        by_category.append(
            {
                "category": cat,
                "sales": round(c_sales, 2),
                "profit": round(c_profit, 2),
                "profit_margin_pct": _round_or_none(
                    safe_profit_margin(c_profit, c_sales), 2
                ),
                "avg_discount_pct": round(c_discount * 100.0, 2),
                "order_count": int(row["order_count"]),
                "quantity": int(row["quantity"]),
                "sales_share_pct": _round_or_none(
                    (c_sales / total_sales * 100.0) if total_sales > 0 else None, 2
                ),
                "target_sales": round(c_target, 2) if c_target is not None else None,
                "achievement_rate_pct": _round_or_none(
                    safe_achievement_rate(c_sales, c_target), 2
                ),
                "is_target_miss": is_target_miss(c_sales, c_target),
                "is_margin_erosion": is_margin_erosion(c_sales, c_profit, c_discount),
            }
        )

    # 4b. Region x Category matrix aggregation
    reg_cat_target_map = _aggregate_targets_map(targets_df, ["Region", "Category"])
    reg_cat_agg = (
        work.groupby(["Region", "Category"], as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
            quantity=("Quantity", "sum"),
        )
        .sort_values(["Region", "Category"])
        .reset_index(drop=True)
    )
    by_region_category: list[dict[str, Any]] = []
    for _, row in reg_cat_agg.iterrows():
        reg = str(row["Region"])
        cat = str(row["Category"])
        rc_sales = float(row["sales"])
        rc_profit = float(row["profit"])
        rc_discount = float(row["avg_discount"])
        rc_target = reg_cat_target_map.get((reg, cat)) if has_targets else None
        by_region_category.append(
            {
                "region": reg,
                "category": cat,
                "sales": round(rc_sales, 2),
                "profit": round(rc_profit, 2),
                "profit_margin_pct": _round_or_none(
                    safe_profit_margin(rc_profit, rc_sales), 2
                ),
                "avg_discount_pct": round(rc_discount * 100.0, 2),
                "order_count": int(row["order_count"]),
                "quantity": int(row["quantity"]),
                "sales_share_pct": _round_or_none(
                    (rc_sales / total_sales * 100.0) if total_sales > 0 else None, 2
                ),
                "target_sales": round(rc_target, 2) if rc_target is not None else None,
                "achievement_rate_pct": _round_or_none(
                    safe_achievement_rate(rc_sales, rc_target), 2
                ),
                "is_target_miss": is_target_miss(rc_sales, rc_target),
                "is_margin_erosion": is_margin_erosion(
                    rc_sales, rc_profit, rc_discount
                ),
            }
        )

    # 5. Sub-Category aggregation
    subcat_agg = (
        work.groupby(["Category", "Sub-Category"], as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
            quantity=("Quantity", "sum"),
        )
        .sort_values("profit", ascending=True)
        .reset_index(drop=True)
    )
    by_sub_category: list[dict[str, Any]] = []
    margin_erosion_subcat: list[dict[str, Any]] = []

    for _, row in subcat_agg.iterrows():
        s_sales = float(row["sales"])
        s_profit = float(row["profit"])
        s_discount = float(row["avg_discount"])
        erosion_flag = is_margin_erosion(s_sales, s_profit, s_discount)
        item = {
            "category": str(row["Category"]),
            "sub_category": str(row["Sub-Category"]),
            "sales": round(s_sales, 2),
            "profit": round(s_profit, 2),
            "profit_margin_pct": _round_or_none(
                safe_profit_margin(s_profit, s_sales), 2
            ),
            "avg_discount_pct": round(s_discount * 100.0, 2),
            "order_count": int(row["order_count"]),
            "quantity": int(row["quantity"]),
            "sales_share_pct": _round_or_none(
                (s_sales / total_sales * 100.0) if total_sales > 0 else None, 2
            ),
            "is_margin_erosion": erosion_flag,
        }
        by_sub_category.append(item)
        if erosion_flag:
            margin_erosion_subcat.append(item)

    # 6. Segment grain (Year-Month, Region, Category) for 3-tier underperformance detection
    grain_cols = ["Year-Month", "Region", "Category"]
    seg_agg = work.groupby(grain_cols, as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        avg_discount=("Discount", "mean"),
        order_count=("Order ID", "nunique"),
        quantity=("Quantity", "sum"),
    )

    if has_targets:
        targets_grouped = targets_df.groupby(grain_cols, as_index=False)[
            "Target_Sales"
        ].sum()
        seg_merged = pd.merge(
            seg_agg,
            targets_grouped,
            on=grain_cols,
            how="outer",
        )
    else:
        seg_merged = seg_agg.copy()
        seg_merged["Target_Sales"] = np.nan

    for num_col in ("sales", "profit", "avg_discount", "order_count", "quantity"):
        seg_merged[num_col] = seg_merged[num_col].fillna(0.0)

    seg_merged = seg_merged.sort_values(
        ["Region", "Category", "Year-Month"]
    ).reset_index(drop=True)

    target_miss_segments: list[dict[str, Any]] = []
    margin_erosion_segments: list[dict[str, Any]] = []
    mom_drop_segments: list[dict[str, Any]] = []
    multi_flag_critical: list[dict[str, Any]] = []
    zero_target_skipped_count = 0

    for (_, _), grp in seg_merged.groupby(["Region", "Category"], sort=False):
        ordered_grp = grp.sort_values("Year-Month")
        prev_seg_sales: float | None = None

        for _, row in ordered_grp.iterrows():
            ym = str(row["Year-Month"])
            reg = str(row["Region"])
            cat = str(row["Category"])
            s_sales = float(row["sales"])
            s_profit = float(row["profit"])
            s_discount = float(row["avg_discount"])
            raw_target = row["Target_Sales"]
            s_target: float | None = (
                float(raw_target) if _is_finite_number(raw_target) else None
            )

            if s_target is not None and s_target <= 0.0:
                zero_target_skipped_count += 1

            ach_rate = safe_achievement_rate(s_sales, s_target)
            margin_pct = safe_profit_margin(s_profit, s_sales)
            mom_pct = safe_mom_growth(s_sales, prev_seg_sales)

            f_target = is_target_miss(s_sales, s_target)
            f_margin = is_margin_erosion(s_sales, s_profit, s_discount)
            f_mom = is_mom_drop(s_sales, prev_seg_sales)

            active_flags: list[str] = []
            if f_target:
                active_flags.append("target_miss")
            if f_margin:
                active_flags.append("margin_erosion")
            if f_mom:
                active_flags.append("mom_drop")

            record = {
                "year_month": ym,
                "region": reg,
                "category": cat,
                "sales": round(s_sales, 2),
                "target_sales": round(s_target, 2) if s_target is not None else None,
                "achievement_rate_pct": _round_or_none(ach_rate, 2),
                "profit": round(s_profit, 2),
                "profit_margin_pct": _round_or_none(margin_pct, 2),
                "avg_discount_pct": round(s_discount * 100.0, 2),
                "prev_sales": (
                    round(prev_seg_sales, 2) if prev_seg_sales is not None else None
                ),
                "mom_growth_pct": _round_or_none(mom_pct, 2),
                "order_count": int(row["order_count"]),
                "quantity": int(row["quantity"]),
                "flags": active_flags,
                "flag_count": len(active_flags),
            }

            if f_target:
                target_miss_segments.append(record)
            if f_margin:
                margin_erosion_segments.append(record)
            if f_mom:
                mom_drop_segments.append(record)
            if len(active_flags) >= 2:
                multi_flag_critical.append(record)

            prev_seg_sales = s_sales

    target_miss_segments.sort(
        key=lambda r: (
            r["achievement_rate_pct"]
            if r["achievement_rate_pct"] is not None
            else float("inf")
        )
    )
    margin_erosion_segments.sort(key=lambda r: r["profit"])
    mom_drop_segments.sort(
        key=lambda r: (
            r["mom_growth_pct"] if r["mom_growth_pct"] is not None else float("inf")
        )
    )
    multi_flag_critical.sort(key=lambda r: (-r["flag_count"], r["profit"]))

    summary: dict[str, Any] = {
        "metadata": metadata,
        "validation_report": report_block,
        "overall_kpi": overall_kpi,
        "monthly_trend": monthly_trend,
        "by_region": by_region,
        "by_category": by_category,
        "by_region_category": by_region_category,
        "by_sub_category": by_sub_category,
        "underperforming_segments": {
            "target_miss": target_miss_segments,
            "margin_erosion": {
                "by_sub_category": margin_erosion_subcat,
                "by_region_category_month": margin_erosion_segments,
            },
            "mom_drop": {
                "monthly_overall": mom_drop_monthly,
                "by_region_category_month": mom_drop_segments,
            },
            "multi_flag_critical": multi_flag_critical,
            "summary_counts": {
                "target_miss_count": len(target_miss_segments),
                "margin_erosion_sub_category_count": len(margin_erosion_subcat),
                "margin_erosion_segment_count": len(margin_erosion_segments),
                "mom_drop_monthly_count": len(mom_drop_monthly),
                "mom_drop_segment_count": len(mom_drop_segments),
                "multi_flag_critical_count": len(multi_flag_critical),
                "zero_target_skipped_count": zero_target_skipped_count,
            },
        },
    }
    return _sanitize_for_json(summary)


def compute_monthly_closing_view(
    summary: dict[str, Any], target_month: str | None = None
) -> dict[str, Any]:
    """Extract closing-month KPIs, MoM deltas, vs-average comparisons, and month alerts."""
    monthly_trend = summary.get("monthly_trend", [])
    available_months = [str(m["year_month"]) for m in monthly_trend]
    if not available_months:
        return {
            "selected_month": None,
            "available_months": [],
            "monthly_avg_sales": 0.0,
            "monthly_avg_profit": 0.0,
            "sales": 0.0,
            "target_sales": None,
            "achievement_rate_pct": None,
            "sales_mom_pct": None,
            "sales_vs_avg_pct": None,
            "profit": 0.0,
            "profit_margin_pct": None,
            "profit_mom_pct": None,
            "profit_margin_mom_pp": None,
            "avg_discount_pct": 0.0,
            "order_count": 0,
            "target_miss_count": 0,
            "margin_erosion_segment_count": 0,
            "mom_drop_segment_count": 0,
            "multi_flag_critical_count": 0,
            "total_alerts_count": 0,
        }

    selected = target_month if (target_month in available_months) else available_months[-1]
    idx = available_months.index(selected)
    cur = monthly_trend[idx]
    prev = monthly_trend[idx - 1] if idx > 0 else None

    monthly_avg_sales = round(
        sum(float(m["sales"]) for m in monthly_trend) / len(monthly_trend), 2
    )
    monthly_avg_profit = round(
        sum(float(m["profit"]) for m in monthly_trend) / len(monthly_trend), 2
    )

    sales = float(cur["sales"])
    profit = float(cur["profit"])
    profit_margin_pct = cur.get("profit_margin_pct")
    sales_vs_avg_pct = (
        _round_or_none(((sales - monthly_avg_sales) / monthly_avg_sales) * 100.0, 2)
        if monthly_avg_sales > 0
        else None
    )

    prev_profit = float(prev["profit"]) if prev is not None else None
    profit_mom_pct = (
        _round_or_none(((profit - prev_profit) / abs(prev_profit)) * 100.0, 2)
        if (prev_profit is not None and abs(prev_profit) > EPS)
        else None
    )
    prev_margin = prev.get("profit_margin_pct") if prev is not None else None
    profit_margin_mom_pp = (
        _round_or_none(float(profit_margin_pct) - float(prev_margin), 2)
        if (profit_margin_pct is not None and prev_margin is not None)
        else None
    )

    under = summary.get("underperforming_segments", {})
    target_miss_list = [
        r for r in under.get("target_miss", []) if str(r.get("year_month")) == selected
    ]
    margin_erosion_list = [
        r
        for r in under.get("margin_erosion", {}).get("by_region_category_month", [])
        if str(r.get("year_month")) == selected
    ]
    mom_drop_list = [
        r
        for r in under.get("mom_drop", {}).get("by_region_category_month", [])
        if str(r.get("year_month")) == selected
    ]
    multi_flag_list = [
        r
        for r in under.get("multi_flag_critical", [])
        if str(r.get("year_month")) == selected
    ]

    tm_cnt = len(target_miss_list)
    me_cnt = len(margin_erosion_list)
    md_cnt = len(mom_drop_list)
    mf_cnt = len(multi_flag_list)

    return _sanitize_for_json(
        {
            "selected_month": selected,
            "prev_month": str(prev["year_month"]) if prev is not None else None,
            "available_months": available_months,
            "monthly_avg_sales": monthly_avg_sales,
            "monthly_avg_profit": monthly_avg_profit,
            "sales": round(sales, 2),
            "target_sales": cur.get("target_sales"),
            "achievement_rate_pct": cur.get("achievement_rate_pct"),
            "sales_mom_pct": cur.get("mom_growth_pct"),
            "sales_vs_avg_pct": sales_vs_avg_pct,
            "profit": round(profit, 2),
            "profit_margin_pct": profit_margin_pct,
            "profit_mom_pct": profit_mom_pct,
            "profit_margin_mom_pp": profit_margin_mom_pp,
            "avg_discount_pct": float(cur.get("avg_discount_pct") or 0.0),
            "order_count": int(cur.get("order_count") or 0),
            "target_miss_count": tm_cnt,
            "margin_erosion_segment_count": me_cnt,
            "mom_drop_segment_count": md_cnt,
            "multi_flag_critical_count": mf_cnt,
            "total_alerts_count": tm_cnt + me_cnt + md_cnt,
        }
    )


def build_loss_drilldown(
    sales_df: pd.DataFrame, top_n: int = 10
) -> dict[str, Any]:
    """Drill down into loss-making orders, States, and customer Segments."""
    if sales_df.empty:
        return {"top_loss_orders": [], "by_state_loss": [], "by_segment": []}

    work = _prepare_sales_frame(sales_df)
    loss_df = work.loc[work["Profit"] < 0].sort_values("Profit", ascending=True).head(top_n)

    top_loss_orders: list[dict[str, Any]] = []
    for _, row in loss_df.iterrows():
        od = row.get("Order Date")
        od_str = od.strftime("%Y-%m-%d") if isinstance(od, pd.Timestamp) else str(od or "")
        top_loss_orders.append(
            {
                "order_id": str(row.get("Order ID", "")),
                "order_date": od_str,
                "year_month": str(row.get("Year-Month", "")),
                "region": str(row.get("Region", "")),
                "state": str(row.get("State", "")) if "State" in work.columns else "",
                "city": str(row.get("City", "")) if "City" in work.columns else "",
                "segment": str(row.get("Segment", "")) if "Segment" in work.columns else "",
                "customer_name": (
                    str(row.get("Customer Name", ""))
                    if "Customer Name" in work.columns
                    else ""
                ),
                "category": str(row.get("Category", "")),
                "sub_category": str(row.get("Sub-Category", "")),
                "sales": round(float(row["Sales"]), 2),
                "discount_pct": round(float(row["Discount"]) * 100.0, 1),
                "profit": round(float(row["Profit"]), 2),
            }
        )

    by_state_loss: list[dict[str, Any]] = []
    if "State" in work.columns:
        state_agg = (
            work.groupby(["Region", "State"], as_index=False)
            .agg(
                sales=("Sales", "sum"),
                profit=("Profit", "sum"),
                avg_discount=("Discount", "mean"),
                order_count=("Order ID", "nunique"),
            )
            .sort_values("profit", ascending=True)
        )
        for _, row in state_agg.head(top_n).iterrows():
            s_sales = float(row["sales"])
            s_profit = float(row["profit"])
            by_state_loss.append(
                {
                    "region": str(row["Region"]),
                    "state": str(row["State"]),
                    "sales": round(s_sales, 2),
                    "profit": round(s_profit, 2),
                    "profit_margin_pct": _round_or_none(
                        safe_profit_margin(s_profit, s_sales), 2
                    ),
                    "avg_discount_pct": round(float(row["avg_discount"]) * 100.0, 2),
                    "order_count": int(row["order_count"]),
                }
            )

    by_segment: list[dict[str, Any]] = []
    if "Segment" in work.columns:
        seg_agg = (
            work.groupby("Segment", as_index=False)
            .agg(
                sales=("Sales", "sum"),
                profit=("Profit", "sum"),
                avg_discount=("Discount", "mean"),
                order_count=("Order ID", "nunique"),
            )
            .sort_values("sales", ascending=False)
        )
        for _, row in seg_agg.iterrows():
            c_sales = float(row["sales"])
            c_profit = float(row["profit"])
            by_segment.append(
                {
                    "segment": str(row["Segment"]),
                    "sales": round(c_sales, 2),
                    "profit": round(c_profit, 2),
                    "profit_margin_pct": _round_or_none(
                        safe_profit_margin(c_profit, c_sales), 2
                    ),
                    "avg_discount_pct": round(float(row["avg_discount"]) * 100.0, 2),
                    "order_count": int(row["order_count"]),
                }
            )

    return _sanitize_for_json(
        {
            "top_loss_orders": top_loss_orders,
            "by_state_loss": by_state_loss,
            "by_segment": by_segment,
        }
    )


def simulate_discount_cap_impact(
    sales_df: pd.DataFrame,
    category_caps_pct: dict[str, float],
    demand_retention: float = 0.85,
) -> dict[str, Any]:
    """Simulate revenue/profit impact if discounts exceeding category caps are capped."""
    if sales_df.empty:
        return {
            "affected_orders": 0,
            "affected_rows": 0,
            "current_sales": 0.0,
            "current_profit": 0.0,
            "projected_sales": 0.0,
            "projected_profit": 0.0,
            "estimated_profit_gain": 0.0,
            "current_margin_pct": None,
            "projected_margin_pct": None,
            "demand_retention_pct": round(demand_retention * 100.0, 1),
            "by_category": [],
        }

    retention = max(0.3, min(1.0, float(demand_retention)))
    caps_frac = {
        cat: max(0.0, min(0.5, float(pct) / 100.0))
        for cat, pct in category_caps_pct.items()
    }
    work = sales_df.copy()
    cap_series = work["Category"].map(caps_frac).fillna(0.20)
    excess_mask = (work["Discount"] > cap_series + EPS) & (work["Discount"] < 0.99)

    gross_price = np.where(
        excess_mask,
        work["Sales"] / np.maximum(1.0 - work["Discount"], 0.01),
        work["Sales"],
    )
    cogs = work["Sales"] - work["Profit"]

    work["_sim_sales"] = np.where(
        excess_mask,
        gross_price * (1.0 - cap_series) * retention,
        work["Sales"],
    )
    work["_sim_cogs"] = np.where(excess_mask, cogs * retention, cogs)
    work["_sim_profit"] = work["_sim_sales"] - work["_sim_cogs"]

    cur_sales = float(work["Sales"].sum())
    cur_profit = float(work["Profit"].sum())
    proj_sales = float(work["_sim_sales"].sum())
    proj_profit = float(work["_sim_profit"].sum())

    affected_rows = int(excess_mask.sum())
    affected_orders = (
        int(work.loc[excess_mask, "Order ID"].nunique()) if affected_rows > 0 else 0
    )

    by_category: list[dict[str, Any]] = []
    for cat, grp in work.groupby("Category", sort=True):
        c_cur_s = float(grp["Sales"].sum())
        c_cur_p = float(grp["Profit"].sum())
        c_proj_s = float(grp["_sim_sales"].sum())
        c_proj_p = float(grp["_sim_profit"].sum())
        by_category.append(
            {
                "category": str(cat),
                "cap_pct": round(caps_frac.get(str(cat), 0.20) * 100.0, 1),
                "affected_rows": int(excess_mask.loc[grp.index].sum()),
                "current_profit": round(c_cur_p, 2),
                "projected_profit": round(c_proj_p, 2),
                "profit_gain": round(c_proj_p - c_cur_p, 2),
                "current_margin_pct": _round_or_none(
                    safe_profit_margin(c_cur_p, c_cur_s), 2
                ),
                "projected_margin_pct": _round_or_none(
                    safe_profit_margin(c_proj_p, c_proj_s), 2
                ),
            }
        )

    return _sanitize_for_json(
        {
            "affected_orders": affected_orders,
            "affected_rows": affected_rows,
            "current_sales": round(cur_sales, 2),
            "current_profit": round(cur_profit, 2),
            "projected_sales": round(proj_sales, 2),
            "projected_profit": round(proj_profit, 2),
            "estimated_profit_gain": round(proj_profit - cur_profit, 2),
            "current_margin_pct": _round_or_none(
                safe_profit_margin(cur_profit, cur_sales), 2
            ),
            "projected_margin_pct": _round_or_none(
                safe_profit_margin(proj_profit, proj_sales), 2
            ),
            "demand_retention_pct": round(retention * 100.0, 1),
            "by_category": by_category,
        }
    )


def save_analysis_summary(
    summary: dict[str, Any],
    output_path: str | Path = "outputs/analysis_summary.json",
) -> Path:
    """Persist sanitized analysis summary JSON with strict NaN rejection."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _sanitize_for_json(summary)
    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(clean_payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
    return out_file


def run_analysis_pipeline(
    sales_path: str | Path = "data/Sample - Superstore.csv",
    targets_path: str | Path | None = "data/monthly_targets.csv",
    output_path: str | Path = "outputs/analysis_summary.json",
) -> dict[str, Any]:
    """Execute full M1 -> M2 pipeline and save outputs/analysis_summary.json."""
    sales_df, targets_df, validation_report = ingest_data(
        sales_path=sales_path, targets_path=targets_path
    )
    summary = analyze_sales(
        sales_df=sales_df,
        targets_df=targets_df,
        validation_report=validation_report,
    )
    save_analysis_summary(summary, output_path=output_path)
    return summary


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M2: Run Superstore sales analytics and export summary JSON."
    )
    parser.add_argument(
        "--sales",
        default="data/Sample - Superstore.csv",
        help="Path to raw sales CSV.",
    )
    parser.add_argument(
        "--targets",
        default="data/monthly_targets.csv",
        help="Path to monthly targets CSV (pass empty string to skip).",
    )
    parser.add_argument(
        "--output",
        default="outputs/analysis_summary.json",
        help="Path to output JSON file.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    targets_arg: str | None = args.targets if args.targets else None
    summary_data = run_analysis_pipeline(
        sales_path=args.sales,
        targets_path=targets_arg,
        output_path=args.output,
    )
    kpi = summary_data["overall_kpi"]
    counts = summary_data["underperforming_segments"]["summary_counts"]
    print(
        f"Saved analysis summary -> {args.output}\n"
        f"Sales: ${kpi['total_sales']:,.2f} | Profit: ${kpi['total_profit']:,.2f} | "
        f"Margin: {kpi['overall_profit_margin_pct']}% | "
        f"Achievement: {kpi['overall_achievement_rate_pct']}%\n"
        f"Underperforming counts: {json.dumps(counts, ensure_ascii=False)}"
    )
