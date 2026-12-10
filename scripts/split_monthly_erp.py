"""Split 2017 Superstore sales data into monthly ERP demo CSV files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import load_csv_with_fallback


def split_monthly_erp(
    source_csv: str | Path = PROJECT_ROOT / "data" / "Sample - Superstore.csv",
    output_dir: str | Path = PROJECT_ROOT / "data" / "monthly_erp",
    target_year: int = 2017,
) -> list[Path]:
    """Split a specific year's Superstore orders into 12 monthly CSV files."""
    df, encoding_used = load_csv_with_fallback(source_csv)
    parsed_dates = pd.to_datetime(df["Order Date"], errors="coerce")
    mask = parsed_dates.dt.year == target_year
    year_df = df.loc[mask].copy()
    year_dates = parsed_dates.loc[mask]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    created_files: list[Path] = []
    total_written = 0
    print(f"Source: {source_csv} (encoding={encoding_used}) | {target_year} rows={len(year_df)}")
    for month in range(1, 13):
        month_df = year_df.loc[year_dates.dt.month == month].copy()
        out_path = out_dir / f"sales_{target_year}_{month:02d}.csv"
        month_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        created_files.append(out_path)
        total_written += len(month_df)
        print(f"  - {out_path.name}: {len(month_df)} rows")

    print(f"Completed: {len(created_files)} files, {total_written} total rows -> {out_dir}")
    return created_files


if __name__ == "__main__":
    split_monthly_erp()
