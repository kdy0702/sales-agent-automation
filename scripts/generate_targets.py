"""Generate monthly sales targets (data/monthly_targets.csv) from Superstore data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow running directly as `python scripts/generate_targets.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import load_and_validate_sales


def generate_monthly_targets(
    input_path: str | Path = "data/Sample - Superstore.csv",
    output_path: str | Path = "data/monthly_targets.csv",
) -> pd.DataFrame:
    """Compute monthly Target_Sales per (Year-Month, Region, Category).

    Rules:
    - First 3 months of each (Region, Category) series: overall_monthly_avg * 1.05
    - Month 4 onward: trailing 3-month moving average (t-3..t-1) * 1.08
    """
    sales_df, _ = load_and_validate_sales(input_path)

    if sales_df.empty:
        empty_targets = pd.DataFrame(
            columns=["Year-Month", "Region", "Category", "Target_Sales"]
        )
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        empty_targets.to_csv(out_file, index=False, encoding="utf-8")
        return empty_targets

    monthly_actuals = (
        sales_df.groupby(["Year-Month", "Region", "Category"], as_index=False)["Sales"]
        .sum()
    )

    all_months = sorted(sales_df["Year-Month"].astype(str).unique().tolist())
    all_regions = sorted(sales_df["Region"].astype(str).unique().tolist())
    all_categories = sorted(sales_df["Category"].astype(str).unique().tolist())

    full_index = pd.MultiIndex.from_product(
        [all_months, all_regions, all_categories],
        names=["Year-Month", "Region", "Category"],
    )

    grid = (
        monthly_actuals.set_index(["Year-Month", "Region", "Category"])
        .reindex(full_index, fill_value=0.0)
        .reset_index()
        .sort_values(["Region", "Category", "Year-Month"])
        .reset_index(drop=True)
    )

    def _compute_group_targets(group: pd.DataFrame) -> pd.DataFrame:
        ordered = group.sort_values("Year-Month").copy()
        overall_monthly_avg = float(ordered["Sales"].mean())
        prev_3m_avg = ordered["Sales"].shift(1).rolling(window=3, min_periods=3).mean()
        ordered["Target_Sales"] = (
            prev_3m_avg.mul(1.08)
            .fillna(overall_monthly_avg * 1.05)
            .round(2)
        )
        return ordered

    result_frames = [
        _compute_group_targets(grp)
        for _, grp in grid.groupby(["Region", "Category"], sort=False)
    ]
    targets_df = (
        pd.concat(result_frames, ignore_index=True)[
            ["Year-Month", "Region", "Category", "Target_Sales"]
        ]
        .sort_values(["Year-Month", "Region", "Category"])
        .reset_index(drop=True)
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    targets_df.to_csv(out_file, index=False, encoding="utf-8")
    return targets_df


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate monthly target sales CSV from Superstore sales CSV."
    )
    parser.add_argument(
        "--input",
        default="data/Sample - Superstore.csv",
        help="Input Superstore CSV path.",
    )
    parser.add_argument(
        "--output",
        default="data/monthly_targets.csv",
        help="Output monthly targets CSV path.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    df = generate_monthly_targets(input_path=args.input, output_path=args.output)
    print(
        f"Generated {len(df)} monthly target rows -> {args.output} "
        f"(months: {df['Year-Month'].nunique() if not df.empty else 0}, "
        f"total Target_Sales: {df['Target_Sales'].sum():,.2f})"
    )
