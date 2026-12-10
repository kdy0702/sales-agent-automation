"""M1: Data ingestion, schema validation, and defensive cleaning module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ENCODINGS_FALLBACK: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin1")

REQUIRED_SALES_COLUMNS: tuple[str, ...] = (
    "Order ID",
    "Order Date",
    "Region",
    "Category",
    "Sub-Category",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
)

REQUIRED_TARGET_COLUMNS: tuple[str, ...] = (
    "Year-Month",
    "Region",
    "Category",
    "Target_Sales",
)

STRING_SALES_COLUMNS: tuple[str, ...] = (
    "Order ID",
    "Region",
    "Category",
    "Sub-Category",
)

NUMERIC_SALES_COLUMNS: tuple[str, ...] = (
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
)


class MissingRequiredColumnsError(ValueError):
    """Raised when an input CSV is missing one or more required columns."""

    def __init__(self, missing_columns: list[str], source_label: str = "CSV") -> None:
        self.missing_columns = list(missing_columns)
        self.source_label = source_label
        cols_str = ", ".join(self.missing_columns)
        super().__init__(
            f"{source_label} is missing required column(s): {cols_str}"
        )


def resolve_csv_path(path: str | Path) -> Path:
    """Resolve a CSV path with case-insensitive fallback for Linux/Streamlit Cloud."""
    raw = Path(path)
    if raw.exists():
        return raw

    project_root = Path(__file__).resolve().parent.parent
    search_roots = [raw] if raw.is_absolute() else [Path.cwd() / raw, project_root / raw]

    for candidate in search_roots:
        if candidate.exists():
            return candidate

        # Walk directory components case-insensitively from anchor or root
        anchor = Path(candidate.anchor) if candidate.anchor else Path("/")
        rel_parts = candidate.parts[1:] if candidate.anchor else candidate.parts
        cur = anchor
        matched = True
        for part in rel_parts:
            if not cur.is_dir():
                matched = False
                break
            exact = cur / part
            if exact.exists():
                cur = exact
                continue
            lower_target = part.lower()
            found = next(
                (entry for entry in cur.iterdir() if entry.name.lower() == lower_target),
                None,
            )
            if found is None:
                matched = False
                break
            cur = found
        if matched and cur.exists():
            return cur

    return raw


def load_csv_with_fallback(
    path: str | Path,
    encodings: Sequence[str] = ENCODINGS_FALLBACK,
) -> tuple[pd.DataFrame, str]:
    """Load a CSV file by trying candidate encodings sequentially."""
    file_path = resolve_csv_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    tried = ", ".join(encodings)
    raise UnicodeDecodeError(
        last_error.encoding if last_error else "unknown",
        last_error.object if last_error else b"",
        last_error.start if last_error else 0,
        last_error.end if last_error else 0,
        f"Failed to decode {file_path} using encodings [{tried}].",
    )


def _strip_string_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Trim whitespace in string columns and convert empty strings to pd.NA."""
    for col in columns:
        if col in df.columns:
            cleaned = df[col].astype("string").str.strip()
            df[col] = cleaned.replace("", pd.NA)
    return df


def _validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    source_label: str,
) -> None:
    """Raise MissingRequiredColumnsError if any required column is absent."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise MissingRequiredColumnsError(missing, source_label=source_label)


def load_and_validate_sales(
    sales_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and defensively clean Superstore sales CSV data."""
    df, encoding_used = load_csv_with_fallback(sales_path)
    warnings: list[str] = []

    if encoding_used != "utf-8":
        warnings.append(
            f"Sales CSV decoded using fallback encoding '{encoding_used}' instead of 'utf-8'."
        )

    _validate_required_columns(df, REQUIRED_SALES_COLUMNS, source_label="Sales CSV")

    total_rows = int(len(df))
    drop_reasons: dict[str, int] = {
        "invalid_order_date": 0,
        "missing_values": 0,
        "non_positive_quantity": 0,
        "invalid_discount": 0,
    }

    work = df.copy()
    work = _strip_string_columns(work, STRING_SALES_COLUMNS)

    # 1. Parse Order Date safely
    work["Order Date"] = pd.to_datetime(work["Order Date"], errors="coerce")
    invalid_date_mask = work["Order Date"].isna()
    invalid_date_count = int(invalid_date_mask.sum())
    if invalid_date_count > 0:
        drop_reasons["invalid_order_date"] = invalid_date_count
        warnings.append(
            f"Dropped {invalid_date_count} row(s) due to invalid or unparseable 'Order Date'."
        )
        work = work.loc[~invalid_date_mask].copy()

    # Parse optional Ship Date without dropping rows
    if "Ship Date" in work.columns:
        parsed_ship = pd.to_datetime(work["Ship Date"], errors="coerce")
        invalid_ship_count = int(parsed_ship.isna().sum())
        if invalid_ship_count > 0:
            warnings.append(
                f"Detected {invalid_ship_count} row(s) with unparseable 'Ship Date' (retained as NaT)."
            )
        work["Ship Date"] = parsed_ship

    # 2. Coerce numeric columns safely and treat +/-inf as missing
    for col in NUMERIC_SALES_COLUMNS:
        numeric_series = pd.to_numeric(work[col], errors="coerce")
        work[col] = numeric_series.replace([np.inf, -np.inf], np.nan)

    # 3. Drop rows with missing values in required columns
    missing_mask = work[list(REQUIRED_SALES_COLUMNS)].isna().any(axis=1)
    missing_count = int(missing_mask.sum())
    if missing_count > 0:
        drop_reasons["missing_values"] = missing_count
        warnings.append(
            f"Dropped {missing_count} row(s) containing missing/non-numeric required fields."
        )
        work = work.loc[~missing_mask].copy()

    # 4. Drop rows with non-positive quantity (Quantity <= 0)
    non_pos_qty_mask = work["Quantity"] <= 0
    non_pos_qty_count = int(non_pos_qty_mask.sum())
    if non_pos_qty_count > 0:
        drop_reasons["non_positive_quantity"] = non_pos_qty_count
        warnings.append(
            f"Dropped {non_pos_qty_count} row(s) with non-positive 'Quantity' (<= 0)."
        )
        work = work.loc[~non_pos_qty_mask].copy()

    # 5. Drop rows with invalid discount (< 0 or > 1)
    invalid_discount_mask = (work["Discount"] < 0) | (work["Discount"] > 1)
    invalid_discount_count = int(invalid_discount_mask.sum())
    if invalid_discount_count > 0:
        drop_reasons["invalid_discount"] = invalid_discount_count
        warnings.append(
            f"Dropped {invalid_discount_count} row(s) with out-of-range 'Discount' (< 0 or > 1)."
        )
        work = work.loc[~invalid_discount_mask].copy()

    # 6. Derive standardized analysis fields
    if len(work) > 0:
        work["Year-Month"] = work["Order Date"].dt.to_period("M").astype(str)
        work["Profit_Margin"] = np.where(
            work["Sales"] > 0,
            (work["Profit"] / work["Sales"]) * 100.0,
            np.nan,
        )
    else:
        work["Year-Month"] = pd.Series(dtype="object")
        work["Profit_Margin"] = pd.Series(dtype="float64")

    clean_df = work.reset_index(drop=True)
    valid_rows = int(len(clean_df))
    dropped_rows = int(total_rows - valid_rows)

    report: dict[str, Any] = {
        "source_file": str(sales_path),
        "encoding_used": encoding_used,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "dropped_rows": dropped_rows,
        "drop_reasons": drop_reasons,
        "warnings": warnings,
    }
    return clean_df, report


def load_and_validate_targets(
    targets_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and clean monthly target sales CSV data."""
    df, encoding_used = load_csv_with_fallback(targets_path)
    warnings: list[str] = []

    if encoding_used != "utf-8":
        warnings.append(
            f"Targets CSV decoded using fallback encoding '{encoding_used}' instead of 'utf-8'."
        )

    _validate_required_columns(df, REQUIRED_TARGET_COLUMNS, source_label="Targets CSV")

    total_rows = int(len(df))
    drop_reasons: dict[str, int] = {
        "missing_values": 0,
        "negative_target_sales": 0,
        "duplicate_keys_merged": 0,
    }

    work = df.copy()
    work = _strip_string_columns(work, ("Year-Month", "Region", "Category"))
    work["Target_Sales"] = pd.to_numeric(
        work["Target_Sales"], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    missing_mask = work[list(REQUIRED_TARGET_COLUMNS)].isna().any(axis=1)
    missing_count = int(missing_mask.sum())
    if missing_count > 0:
        drop_reasons["missing_values"] = missing_count
        warnings.append(
            f"Dropped {missing_count} target row(s) containing missing/non-numeric required fields."
        )
        work = work.loc[~missing_mask].copy()

    negative_mask = work["Target_Sales"] < 0
    negative_count = int(negative_mask.sum())
    if negative_count > 0:
        drop_reasons["negative_target_sales"] = negative_count
        warnings.append(
            f"Dropped {negative_count} target row(s) with negative 'Target_Sales' (< 0)."
        )
        work = work.loc[~negative_mask].copy()

    zero_count = int((work["Target_Sales"] == 0).sum()) if len(work) > 0 else 0
    if zero_count > 0:
        warnings.append(
            f"Detected {zero_count} target row(s) with Target_Sales == 0; achievement rate will be null for those segments."
        )

    key_cols = ["Year-Month", "Region", "Category"]
    if len(work) > 0:
        dup_count = int(work.duplicated(subset=key_cols, keep=False).sum())
        if dup_count > 0:
            before_len = len(work)
            work = work.groupby(key_cols, as_index=False)["Target_Sales"].sum()
            merged_removed = int(before_len - len(work))
            drop_reasons["duplicate_keys_merged"] = merged_removed
            warnings.append(
                f"Merged {dup_count} duplicate target row(s) by summing Target_Sales across {key_cols}."
            )
        work = work.sort_values(key_cols).reset_index(drop=True)
    else:
        work = work[list(REQUIRED_TARGET_COLUMNS)].reset_index(drop=True)

    valid_rows = int(len(work))
    dropped_rows = int(total_rows - valid_rows)

    report: dict[str, Any] = {
        "source_file": str(targets_path),
        "encoding_used": encoding_used,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "dropped_rows": dropped_rows,
        "drop_reasons": drop_reasons,
        "warnings": warnings,
    }
    return work, report


def build_dynamic_targets(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly Target_Sales dynamically from sales_df.

    Uses trailing 3-month moving average * 1.08 (initial 3 months: overall monthly avg * 1.05).
    """
    if sales_df.empty:
        return pd.DataFrame(columns=list(REQUIRED_TARGET_COLUMNS))

    work = sales_df.copy()
    if "Year-Month" not in work.columns:
        parsed_dates = pd.to_datetime(work["Order Date"], errors="coerce")
        work["Year-Month"] = parsed_dates.dt.to_period("M").astype(str)
    else:
        work["Year-Month"] = work["Year-Month"].astype(str)

    monthly_actuals = work.groupby(
        ["Year-Month", "Region", "Category"], as_index=False
    )["Sales"].sum()

    all_months = sorted(work["Year-Month"].astype(str).unique().tolist())
    all_regions = sorted(work["Region"].astype(str).unique().tolist())
    all_categories = sorted(work["Category"].astype(str).unique().tolist())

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

    result_frames: list[pd.DataFrame] = []
    for _, grp in grid.groupby(["Region", "Category"], sort=False):
        ordered = grp.sort_values("Year-Month").copy()
        overall_monthly_avg = float(ordered["Sales"].mean())
        prev_3m_avg = ordered["Sales"].shift(1).rolling(window=3, min_periods=3).mean()
        ordered["Target_Sales"] = (
            prev_3m_avg.mul(1.08).fillna(overall_monthly_avg * 1.05).round(2)
        )
        result_frames.append(ordered)

    return (
        pd.concat(result_frames, ignore_index=True)[list(REQUIRED_TARGET_COLUMNS)]
        .sort_values(["Year-Month", "Region", "Category"])
        .reset_index(drop=True)
    )


def ensure_targets_for_sales(
    sales_df: pd.DataFrame,
    targets_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, bool]:
    """Ensure every (Year-Month, Region, Category) in sales_df has a Target_Sales row.

    Preserves all existing rows in targets_df (including explicit Target_Sales == 0).
    Returns (resolved_targets_df, was_auto_generated).
    """
    if sales_df.empty:
        empty = (
            targets_df.copy()
            if targets_df is not None
            else pd.DataFrame(columns=list(REQUIRED_TARGET_COLUMNS))
        )
        return empty, False

    work = sales_df.copy()
    if "Year-Month" not in work.columns:
        parsed_dates = pd.to_datetime(work["Order Date"], errors="coerce")
        work["Year-Month"] = parsed_dates.dt.to_period("M").astype(str)
    else:
        work["Year-Month"] = work["Year-Month"].astype(str)

    if targets_df is None or targets_df.empty:
        return build_dynamic_targets(work), True

    t_work = targets_df.copy()
    for col in ("Year-Month", "Region", "Category"):
        t_work[col] = t_work[col].astype(str)

    sales_keys = set(
        zip(
            work["Year-Month"].astype(str),
            work["Region"].astype(str),
            work["Category"].astype(str),
        )
    )
    target_keys = set(
        zip(t_work["Year-Month"], t_work["Region"], t_work["Category"])
    )

    if not (sales_keys & target_keys):
        return build_dynamic_targets(work), True

    missing_keys = sales_keys - target_keys
    if not missing_keys:
        return t_work, False

    dynamic_df = build_dynamic_targets(work)
    missing_mask = [
        (ym, reg, cat) in missing_keys
        for ym, reg, cat in zip(
            dynamic_df["Year-Month"].astype(str),
            dynamic_df["Region"].astype(str),
            dynamic_df["Category"].astype(str),
        )
    ]
    missing_rows = dynamic_df.loc[missing_mask, list(REQUIRED_TARGET_COLUMNS)]
    if missing_rows.empty:
        return t_work, False

    merged = (
        pd.concat(
            [t_work[list(REQUIRED_TARGET_COLUMNS)], missing_rows],
            ignore_index=True,
        )
        .sort_values(["Year-Month", "Region", "Category"])
        .reset_index(drop=True)
    )
    return merged, True


def merge_and_deduplicate_sales(
    dfs: Sequence[pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge multiple sales DataFrames, deduplicate rows, and sort by Order Date."""
    valid_dfs = [df.copy() for df in dfs if df is not None and not df.empty]
    if not valid_dfs:
        return pd.DataFrame(), {
            "before_rows": 0,
            "after_rows": 0,
            "duplicates_removed": 0,
        }

    combined = pd.concat(valid_dfs, ignore_index=True)
    combined["Order Date"] = pd.to_datetime(combined["Order Date"], errors="coerce")
    combined = combined.loc[combined["Order Date"].notna()].copy()
    combined["Year-Month"] = combined["Order Date"].dt.to_period("M").astype(str)
    if "Profit_Margin" not in combined.columns and "Sales" in combined.columns and "Profit" in combined.columns:
        combined["Profit_Margin"] = np.where(
            combined["Sales"] > 0,
            (combined["Profit"] / combined["Sales"]) * 100.0,
            np.nan,
        )

    before_rows = int(len(combined))
    if "Row ID" in combined.columns and combined["Row ID"].notna().all():
        dedup_cols = ["Row ID"]
    elif "Order ID" in combined.columns and "Product ID" in combined.columns:
        dedup_cols = [
            c
            for c in ("Order ID", "Product ID", "Sales", "Quantity", "Discount", "Profit")
            if c in combined.columns
        ]
    else:
        dedup_cols = [c for c in REQUIRED_SALES_COLUMNS if c in combined.columns]

    deduped = combined.drop_duplicates(subset=dedup_cols, keep="last").copy()
    sort_cols = [c for c in ("Order Date", "Row ID", "Order ID") if c in deduped.columns]
    if sort_cols:
        deduped = deduped.sort_values(sort_cols).reset_index(drop=True)
    else:
        deduped = deduped.reset_index(drop=True)

    after_rows = int(len(deduped))
    return deduped, {
        "before_rows": before_rows,
        "after_rows": after_rows,
        "duplicates_removed": int(before_rows - after_rows),
    }


def ingest_data(
    sales_path: str | Path = "data/Sample - Superstore.csv",
    targets_path: str | Path | None = "data/monthly_targets.csv",
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    """Run M1 ingestion for sales data and optional monthly target data."""
    sales_df, sales_report = load_and_validate_sales(sales_path)
    targets_df: pd.DataFrame | None = None
    targets_report: dict[str, Any] | None = None

    combined_warnings = list(sales_report["warnings"])

    if targets_path is not None:
        targets_df, targets_report = load_and_validate_targets(targets_path)
        combined_warnings.extend(targets_report["warnings"])

    combined_report: dict[str, Any] = {
        "total_rows": sales_report["total_rows"],
        "valid_rows": sales_report["valid_rows"],
        "dropped_rows": sales_report["dropped_rows"],
        "warnings": combined_warnings,
        "sales_report": sales_report,
        "targets_report": targets_report,
    }
    return sales_df, targets_df, combined_report


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1: Validate and clean Superstore sales and monthly target CSVs."
    )
    parser.add_argument(
        "--sales",
        default="data/Sample - Superstore.csv",
        help="Path to the raw sales CSV file.",
    )
    parser.add_argument(
        "--targets",
        default="data/monthly_targets.csv",
        help="Path to the monthly targets CSV file (pass empty string to skip).",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    targets_arg: str | None = args.targets if args.targets else None
    if targets_arg is not None and not Path(targets_arg).exists():
        print(
            json.dumps(
                {
                    "note": f"Targets file not found at '{targets_arg}'; validating sales CSV only."
                },
                ensure_ascii=False,
            )
        )
        targets_arg = None
    _, _, report = ingest_data(sales_path=args.sales, targets_path=targets_arg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
