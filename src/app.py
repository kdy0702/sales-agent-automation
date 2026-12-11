"""M4-2: Executive Sales Performance & Strategy Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure project root is importable when launched via `streamlit run src/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import (
    StrategyPlan,
    compute_policy_strategy_diff,
    generate_strategy_plan,
    get_api_key,
)
from src.analytics import (
    analyze_sales,
    build_loss_drilldown,
    compute_monthly_closing_view,
    simulate_discount_cap_impact,
)
from src.chatbot import SALES_REP_QUICK_QUESTIONS, answer_sales_rep_question
from src.graph_rag import (
    build_plotly_knowledge_graph,
    build_sales_knowledge_graph,
    format_graph_context_for_llm,
    is_neo4j_configured,
)
from src.ingestion import (
    MissingRequiredColumnsError,
    ensure_targets_for_sales,
    ingest_data,
    load_and_validate_sales,
    load_and_validate_targets,
    merge_and_deduplicate_sales,
    resolve_csv_path,
)
from src.localization import (
    ko_category,
    ko_execution_mode,
    ko_flag,
    ko_issue_type,
    ko_region,
    ko_sub_category,
    localize_segment_text,
)
from src.rag import DEFAULT_KB_DIR, decode_policy_document, format_policy_citation
from src.report_generator import generate_executive_report, generate_pdf_report
from src.vector_store import get_active_vector_store_mode, hybrid_search_policy_and_graph

DEFAULT_SALES_PATH = resolve_csv_path(PROJECT_ROOT / "data" / "Sample - Superstore.csv")
DEFAULT_TARGETS_PATH = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_targets.csv")
DEFAULT_STRATEGY_PATH = PROJECT_ROOT / "outputs" / "strategy_plan.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "executive_sales_report.html"
DEFAULT_PDF_PATH = PROJECT_ROOT / "outputs" / "executive_sales_report.pdf"
DEFAULT_STATUS_PATH = PROJECT_ROOT / "outputs" / "pipeline_status.json"

PLOTLY_CONFIG: dict[str, Any] = {"displayModeBar": False}


def load_pipeline_status(
    status_path: str | Path = DEFAULT_STATUS_PATH,
) -> dict[str, Any] | None:
    """Safely load outputs/pipeline_status.json if available and valid."""
    path = Path(status_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def format_kst_timestamp(iso_ts: str | None) -> str:
    """Convert an ISO timestamp string to KST (UTC+9) display format."""
    if not iso_ts:
        return "기록 없음"
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        kst = dt.astimezone(timezone(timedelta(hours=9)))
        return kst.strftime("%Y-%m-%d %H:%M:%S (KST)")
    except ValueError:
        return str(iso_ts)


def _decode_policy_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp949", "latin1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def load_uploaded_csv_safely(
    file_bytes: bytes,
    file_name: str,
    kind: Literal["sales", "targets"] = "sales",
) -> tuple[pd.DataFrame | None, dict[str, Any] | None, str | None]:
    """Validate uploaded CSV bytes through M1 without crashing on malformed inputs."""
    if not file_bytes:
        return None, None, f"업로드된 파일 '{file_name}'이 비어 있습니다."

    suffix = Path(file_name).suffix or ".csv"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, delete=False
        ) as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = Path(tmp_file.name)

        if kind == "sales":
            df, report = load_and_validate_sales(tmp_path)
        else:
            df, report = load_and_validate_targets(tmp_path)
        return df, report, None
    except MissingRequiredColumnsError as exc:
        return (
            None,
            None,
            f"필수 컬럼 누락 ({file_name}): {', '.join(exc.missing_columns)}",
        )
    except (
        UnicodeDecodeError,
        ValueError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        OSError,
    ) as exc:
        return None, None, f"CSV 검증 실패 ({file_name}): {exc}"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_and_merge_uploaded_sales(
    uploaded_files: Sequence[tuple[str, bytes]],
    existing_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any], list[str], list[str]]:
    """Validate 1..N uploaded sales CSVs, optionally append to existing_df, and deduplicate."""
    valid_dfs: list[pd.DataFrame] = []
    loaded_names: list[str] = []
    error_messages: list[str] = []
    total_rows = 0
    valid_rows = 0
    dropped_rows = 0
    warnings: list[str] = []

    for fname, raw_bytes in uploaded_files:
        df, rep, err = load_uploaded_csv_safely(raw_bytes, fname, kind="sales")
        if err or df is None:
            error_messages.append(err or f"'{fname}' 파일을 검증할 수 없습니다.")
            continue
        valid_dfs.append(df)
        loaded_names.append(fname)
        if rep:
            total_rows += int(rep.get("total_rows", len(df)))
            valid_rows += int(rep.get("valid_rows", len(df)))
            dropped_rows += int(rep.get("dropped_rows", 0))
            for w in rep.get("warnings", []):
                warnings.append(f"[{fname}] {w}")

    if not valid_dfs:
        return None, {
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "dropped_rows": dropped_rows,
            "warnings": warnings,
        }, loaded_names, error_messages

    frames_to_merge = (
        [existing_df, *valid_dfs]
        if (existing_df is not None and not existing_df.empty)
        else valid_dfs
    )
    merged_df, dedup_stats = merge_and_deduplicate_sales(frames_to_merge)
    if dedup_stats["duplicates_removed"] > 0:
        warnings.append(
            f"중복 거래 {dedup_stats['duplicates_removed']:,}건을 자동 제거해 총 {dedup_stats['after_rows']:,}건으로 병합했습니다."
        )

    merged_report: dict[str, Any] = {
        "total_rows": int(
            (len(existing_df) if existing_df is not None else 0) + total_rows
        ),
        "valid_rows": int(len(merged_df)),
        "dropped_rows": dropped_rows,
        "duplicates_removed": dedup_stats["duplicates_removed"],
        "warnings": warnings,
    }
    return merged_df, merged_report, loaded_names, error_messages


def _format_loaded_period_label(sales_df: pd.DataFrame, file_names: Sequence[str]) -> str:
    """Summarize active months range (e.g. '11개월 누적: 2017-01 ~ 2017-11')."""
    if sales_df.empty or "Year-Month" not in sales_df.columns:
        return "데이터 없음"
    months = sorted(sales_df["Year-Month"].astype(str).unique().tolist())
    if len(months) == 1:
        period_str = f"단일 월: {months[0]}"
    else:
        period_str = f"{len(months)}개월 누적: {months[0]} ~ {months[-1]}"
    file_info = f"파일 {len(file_names)}개" if file_names else "기본 샘플"
    return f"{period_str} ({file_info} · {len(sales_df):,}건)"


def filter_sales_and_targets(
    sales_df: pd.DataFrame,
    targets_df: pd.DataFrame | None,
    years: list[str],
    months: list[str],
    regions: list[str],
    categories: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Filter sales and targets DataFrames by sidebar dimensions."""
    s_mask = pd.Series(True, index=sales_df.index)
    if years:
        s_mask &= sales_df["Year-Month"].str.slice(0, 4).isin(years)
    if months:
        s_mask &= sales_df["Year-Month"].str.slice(5, 7).isin(months)
    if regions:
        s_mask &= sales_df["Region"].isin(regions)
    if categories:
        s_mask &= sales_df["Category"].isin(categories)
    filtered_sales = sales_df.loc[s_mask].copy()

    filtered_targets: pd.DataFrame | None = None
    if targets_df is not None and not targets_df.empty:
        t_mask = pd.Series(True, index=targets_df.index)
        if years:
            t_mask &= targets_df["Year-Month"].str.slice(0, 4).isin(years)
        if months:
            t_mask &= targets_df["Year-Month"].str.slice(5, 7).isin(months)
        if regions:
            t_mask &= targets_df["Region"].isin(regions)
        if categories:
            t_mask &= targets_df["Category"].isin(categories)
        filtered_targets = targets_df.loc[t_mask].copy()

    return filtered_sales, filtered_targets


def _inject_custom_css() -> None:
    """Inject enterprise Korean dashboard typography, KPI cards, and pill badges."""
    import streamlit as st

    st.markdown(
        """
        <style>
          @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
          html, body, [class*="css"] {
            font-family: 'Pretendard', 'Noto Sans KR', 'Malgun Gothic', sans-serif !important;
          }
          .block-container,
          [data-testid="stMainBlockContainer"] {
            padding-top: 4.0rem !important;
            padding-bottom: 2.25rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 1560px;
          }
          .brand-lockup {
            display: flex;
            align-items: center;
            gap: 12px;
          }
          .chat-rail-header {
            background: linear-gradient(135deg, #0F2744 0%, #1E3A8A 100%);
            color: #FFFFFF;
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            box-shadow: 0 4px 12px rgba(15, 39, 68, 0.14);
          }
          .chat-rail-title {
            font-size: 0.90rem;
            font-weight: 800;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 7px;
          }
          .chat-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34D399;
            box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.22);
            display: inline-block;
            flex-shrink: 0;
          }
          .chat-rail-tag {
            font-size: 0.70rem;
            font-weight: 600;
            color: #DBEAFE;
            background: rgba(255, 255, 255, 0.14);
            padding: 2px 8px;
            border-radius: 999px;
            white-space: nowrap;
          }
          /* Compact, proportionate typography inside right-rail chatbot bubbles */
          [data-testid="stChatMessage"] {
            padding: 0.62rem 0.78rem !important;
            margin-bottom: 0.45rem !important;
            border-radius: 12px !important;
            border: 1px solid #E2E8F0 !important;
            background: #FFFFFF !important;
            gap: 0.55rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
          }
          [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background: #EFF6FF !important;
            border-color: #BFDBFE !important;
          }
          [data-testid="stChatMessageAvatarAssistant"],
          [data-testid="stChatMessageAvatarUser"] {
            width: 1.75rem !important;
            height: 1.75rem !important;
            min-width: 1.75rem !important;
            border-radius: 9px !important;
            font-size: 0.88rem !important;
          }
          [data-testid="stChatMessageContent"] p,
          [data-testid="stChatMessageContent"] li,
          [data-testid="stChatMessageContent"] span,
          [data-testid="stChatMessageContent"] div {
            font-size: 0.82rem !important;
            line-height: 1.56 !important;
            color: #1E293B;
          }
          [data-testid="stChatMessageContent"] p {
            margin: 0 0 0.36rem 0 !important;
          }
          [data-testid="stChatMessageContent"] p:last-child {
            margin-bottom: 0 !important;
          }
          [data-testid="stChatMessageContent"] h1 {
            font-size: 0.94rem !important;
            font-weight: 800 !important;
            color: #0F2744 !important;
            margin: 0.45rem 0 0.20rem 0 !important;
            line-height: 1.35 !important;
          }
          [data-testid="stChatMessageContent"] h2 {
            font-size: 0.88rem !important;
            font-weight: 800 !important;
            color: #0F2744 !important;
            margin: 0.42rem 0 0.18rem 0 !important;
            line-height: 1.35 !important;
          }
          [data-testid="stChatMessageContent"] h3,
          [data-testid="stChatMessageContent"] h4 {
            font-size: 0.84rem !important;
            font-weight: 700 !important;
            color: #1E3A8A !important;
            margin: 0.35rem 0 0.15rem 0 !important;
            line-height: 1.35 !important;
          }
          [data-testid="stChatMessageContent"] ul,
          [data-testid="stChatMessageContent"] ol {
            margin: 0.14rem 0 0.38rem 0 !important;
            padding-left: 1.15rem !important;
          }
          [data-testid="stChatMessageContent"] li {
            margin-bottom: 0.18rem !important;
          }
          [data-testid="stChatMessageContent"] strong {
            color: #0F172A;
            font-weight: 700;
          }
          [data-testid="stChatMessageContent"] code {
            font-size: 0.75rem !important;
            padding: 1px 4px;
            border-radius: 4px;
            background: #F1F5F9;
          }
          [data-testid="stChatMessageContent"] hr {
            margin: 0.42rem 0 !important;
            border-color: #E2E8F0 !important;
          }
          .chat-cite-wrap {
            margin-top: 6px;
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
          }
          .chat-cite-pill {
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 2px 7px;
            border-radius: 999px;
            background: #F1F5F9;
            color: #1E40AF;
            border: 1px solid #DBEAFE;
            font-size: 0.69rem !important;
            font-weight: 600;
            line-height: 1.3 !important;
          }
          [data-testid="stChatMessage"] [data-testid="stExpander"] summary {
            font-size: 0.74rem !important;
            padding: 3px 8px !important;
          }
          .health-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 11px;
            padding: 10px 12px;
            margin: 8px 0 10px 0;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
          }
          .health-panel-title {
            font-size: 0.78rem;
            font-weight: 800;
            color: #0F2744;
            padding-bottom: 6px;
            margin-bottom: 6px;
            border-bottom: 1px solid #F1F5F9;
          }
          .health-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            padding: 4px 0;
            font-size: 0.75rem;
            border-bottom: 1px dashed #F1F5F9;
          }
          .health-row:last-child {
            border-bottom: none;
          }
          .health-key {
            color: #475569;
            font-weight: 600;
            white-space: nowrap;
          }
          .health-badge {
            display: inline-block;
            padding: 2px 7px;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 700;
            white-space: nowrap;
            max-width: 155px;
            overflow: hidden;
            text-overflow: ellipsis;
          }
          .hb-green  { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
          .hb-purple { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
          .hb-amber  { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
          .hb-slate  { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
          .health-note {
            margin-top: 6px;
            padding-top: 6px;
            border-top: 1px solid #F1F5F9;
            font-size: 0.69rem;
            color: #64748B;
            line-height: 1.4;
            word-break: break-word;
          }
          header[data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.92);
            backdrop-filter: blur(6px);
          }
          .exec-header-wrap {
            margin-top: 4px;
          }
          .exec-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F2744;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
          }
          @media (max-width: 960px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
              padding-left: 1rem !important;
              padding-right: 1rem !important;
            }
            .kpi-value {
              font-size: 1.3rem !important;
            }
          }
          .exec-subtitle {
            font-size: 0.88rem;
            color: #64748B;
            margin-top: 4px;
          }
          .status-strip {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #1D4ED8;
            border-radius: 10px;
            padding: 9px 14px;
            font-size: 0.84rem;
            color: #334155;
            margin: 6px 0 14px 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
          }
          .status-strip.fail {
            border-left-color: #DC2626;
            background: #FEF2F2;
          }
          .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1D4ED8;
            border-radius: 12px;
            padding: 15px 18px;
            box-shadow: 0 2px 10px rgba(15, 39, 68, 0.05);
            height: 100%;
          }
          .kpi-card.kpi-normal { border-top-color: #059669; }
          .kpi-card.kpi-warn   { border-top-color: #D97706; }
          .kpi-card.kpi-danger { border-top-color: #DC2626; }
          .kpi-card.kpi-brand  { border-top-color: #1D4ED8; }
          .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            margin-bottom: 6px;
          }
          .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.2;
          }
          .kpi-sub {
            margin-top: 8px;
            font-size: 0.8rem;
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
            color: #475569;
          }
          .delta-pill {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
          }
          .delta-ok     { background: #ECFDF5; color: #047857; }
          .delta-warn   { background: #FFFBEB; color: #B45309; }
          .delta-danger { background: #FEF2F2; color: #B91C1C; }
          .pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            margin-right: 6px;
          }
          .pill-miss   { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
          .pill-erosion{ background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
          .pill-mom    { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
          .pill-ok     { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
          .pill-live   { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
          .pill-demo   { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
          .strategy-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          }
          .strategy-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid #F1F5F9;
          }
          .strategy-title {
            font-size: 1.03rem;
            font-weight: 800;
            color: #0F2744;
          }
          .strategy-cause {
            background: #F8FAFC;
            border-left: 3px solid #64748B;
            padding: 10px 13px;
            border-radius: 6px;
            font-size: 0.89rem;
            color: #1E293B;
            margin-bottom: 10px;
            line-height: 1.55;
          }
          .strategy-impact {
            background: #EFF6FF;
            border: 1px solid #DBEAFE;
            border-radius: 8px;
            padding: 9px 13px;
            margin-top: 10px;
            font-size: 0.84rem;
            color: #1E3A8A;
          }
          .sidebar-stat {
            background: #F1F5F9;
            border-radius: 8px;
            padding: 8px 12px;
            font-size: 0.82rem;
            color: #334155;
            margin-top: 6px;
            margin-bottom: 10px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(
    label: str,
    value: str,
    badge_text: str,
    badge_tone: Literal["ok", "warn", "danger"],
    sub_text: str = "",
) -> str:
    card_tone = {"ok": "kpi-normal", "warn": "kpi-warn", "danger": "kpi-danger"}[
        badge_tone
    ]
    pill_tone = {"ok": "delta-ok", "warn": "delta-warn", "danger": "delta-danger"}[
        badge_tone
    ]
    sub_html = f"<span>{html.escape(sub_text)}</span>" if sub_text else ""
    return (
        f"<div class='kpi-card {card_tone}'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(value)}</div>"
        f"<div class='kpi-sub'><span class='delta-pill {pill_tone}'>{html.escape(badge_text)}</span>{sub_html}</div>"
        "</div>"
    )


def _highlight_numbers_html(text: str) -> str:
    """Escape text and bold numeric figures (currency, percentages, counts)."""
    escaped = html.escape(text)
    return re.sub(
        r"(-?\$[\d,]+(?:\.\d+)?|-?\d+(?:,\d{3})*(?:\.\d+)?%)",
        r"<strong>\1</strong>",
        escaped,
    )


def _build_monthly_trend_chart(
    monthly_trend: list[dict[str, Any]],
    highlight_month: str | None = None,
) -> go.Figure:
    """Create Plotly dual-axis Sales vs Target + Monthly Avg Line + Profit Margin % chart."""
    df = pd.DataFrame(monthly_trend)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.update_layout(
            title="월별 매출액 대비 목표 매출 추이 (표시할 데이터 없음)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        return fig

    avg_sales = float(df["sales"].mean())
    if highlight_month and highlight_month in set(df["year_month"].astype(str)):
        bar_colors = [
            "#0F2744" if str(ym) == highlight_month else "#93C5FD"
            for ym in df["year_month"]
        ]
        bar_line_colors = [
            "#F59E0B" if str(ym) == highlight_month else "#93C5FD"
            for ym in df["year_month"]
        ]
        bar_line_widths = [
            2.2 if str(ym) == highlight_month else 0.0 for ym in df["year_month"]
        ]
    else:
        bar_colors = "#2563EB"
        bar_line_colors = "#2563EB"
        bar_line_widths = 0.0

    fig.add_trace(
        go.Bar(
            x=df["year_month"],
            y=df["sales"],
            name="실제 매출액 ($)",
            marker=dict(
                color=bar_colors,
                line=dict(color=bar_line_colors, width=bar_line_widths),
            ),
            opacity=0.88,
            hovertemplate="연월: %{x}<br>매출액: $%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    if "target_sales" in df.columns and df["target_sales"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["year_month"],
                y=df["target_sales"],
                name="목표 매출 ($)",
                mode="lines+markers",
                line=dict(color="#F59E0B", width=2.4, dash="dot"),
                marker=dict(size=5),
                hovertemplate="연월: %{x}<br>목표 매출: $%{y:,.0f}<extra></extra>",
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=df["year_month"],
            y=df["profit_margin_pct"],
            name="영업이익률 (%)",
            mode="lines+markers",
            line=dict(color="#059669", width=2.2),
            marker=dict(size=5),
            hovertemplate="연월: %{x}<br>영업이익률: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(
        y=avg_sales,
        line_dash="dash",
        line_color="#64748B",
        line_width=1.5,
        annotation_text=f"월평균 매출 ${avg_sales:,.0f}",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#475569"),
        secondary_y=False,
    )
    chart_title = (
        f"월별 매출액 · 목표 매출 및 영업이익률 추이 (기준월 강조: {highlight_month})"
        if highlight_month
        else "월별 매출액 · 목표 매출 및 영업이익률 추이"
    )
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=15)),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=16, r=16, t=60, b=20),
        height=400,
    )
    fig.update_xaxes(showgrid=False, title_text="연월")
    fig.update_yaxes(
        title_text="금액 ($)",
        tickformat="$,.0f",
        gridcolor="#F1F5F9",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="영업이익률 (%)",
        ticksuffix="%",
        showgrid=False,
        secondary_y=True,
    )
    return fig


def _build_region_category_heatmap(
    by_region_category: list[dict[str, Any]], metric: str = "profit_margin_pct"
) -> go.Figure:
    """Build Korean-labeled Region x Category performance heatmap."""
    df = pd.DataFrame(by_region_category)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(
            title="권역 × 카테고리 성과 히트맵 (데이터 없음)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        return fig

    df["권역"] = df["region"].map(ko_region)
    df["카테고리"] = df["category"].map(ko_category)

    pivot = df.pivot(index="권역", columns="카테고리", values=metric)
    label_map = {
        "profit_margin_pct": "영업이익률 (%)",
        "achievement_rate_pct": "목표 달성률 (%)",
        "avg_discount_pct": "평균 할인율 (%)",
    }
    title_label = label_map.get(metric, metric)
    colorscale = "RdYlGn_r" if metric == "avg_discount_pct" else "RdYlGn"

    fig = px.imshow(
        pivot,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=colorscale,
        labels=dict(x="카테고리", y="권역", color=title_label),
        title=f"권역 × 카테고리 {title_label}",
    )
    fig.update_traces(
        hovertemplate="권역: %{y}<br>카테고리: %{x}<br>"
        + title_label
        + ": %{z:.2f}%<extra></extra>"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=16, r=16, t=60, b=20),
        height=400,
    )
    return fig


def _build_discount_profit_scatter(sales_df: pd.DataFrame) -> go.Figure:
    """Plot Discount % vs Profit $ highlighting Hollow Revenue risk zone."""
    if sales_df.empty:
        fig = go.Figure()
        fig.update_layout(
            title="평균 할인율 대비 영업이익 산점도 (데이터 없음)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        return fig

    plot_df = sales_df.copy()
    plot_df["평균 할인율 (%)"] = (plot_df["Discount"] * 100.0).round(1)
    plot_df["영업이익 ($)"] = plot_df["Profit"].round(2)
    plot_df["매출액 ($)"] = plot_df["Sales"].round(2)
    plot_df["권역"] = plot_df["Region"].map(ko_region)
    plot_df["카테고리"] = plot_df["Category"].map(ko_category)
    plot_df["세부 품목"] = plot_df["Sub-Category"].map(ko_sub_category)
    plot_df["수익성 구간"] = plot_df.apply(
        lambda r: (
            "허수 매출 (고할인 적자)"
            if (r["평균 할인율 (%)"] >= 20.0 and r["영업이익 ($)"] < 0)
            else ("고할인 흑자 (할인 20% 이상)" if r["평균 할인율 (%)"] >= 20.0 else "정상 구간")
        ),
        axis=1,
    )

    fig = px.scatter(
        plot_df,
        x="평균 할인율 (%)",
        y="영업이익 ($)",
        color="수익성 구간",
        size="매출액 ($)",
        custom_data=["Order ID", "권역", "카테고리", "세부 품목", "매출액 ($)"],
        color_discrete_map={
            "허수 매출 (고할인 적자)": "#DC2626",
            "고할인 흑자 (할인 20% 이상)": "#F59E0B",
            "정상 구간": "#2563EB",
        },
        title="주문별 평균 할인율(%) 대비 영업이익($) 분포 — 허수 매출 구간 집중 점검",
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{customdata[1]} · %{customdata[2]} > %{customdata[3]}</b><br>"
            "주문번호: %{customdata[0]}<br>"
            "매출액: $%{customdata[4]:,.0f}<br>"
            "할인율: %{x:.1f}%<br>"
            "영업이익: $%{y:,.2f}<extra></extra>"
        )
    )
    min_profit = float(min(plot_df["영업이익 ($)"].min(), -200.0))
    max_x = float(max(85.0, plot_df["평균 할인율 (%)"].max() + 5.0))
    fig.add_shape(
        type="rect",
        x0=20,
        x1=max_x,
        y0=min_profit * 1.05,
        y1=0,
        fillcolor="rgba(220, 38, 38, 0.08)",
        line=dict(color="rgba(220, 38, 38, 0.45)", dash="dash"),
    )
    fig.add_vline(x=20, line_dash="dash", line_color="#B91C1C", line_width=1.6)
    fig.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1.4)
    fig.add_annotation(
        x=min(52.0, max_x - 10.0),
        y=min_profit * 0.85,
        text="⚠️ 허수 매출 (고할인 적자) 위험 영역 · 할인율 20% 이상 & 적자",
        showarrow=False,
        font=dict(color="#B91C1C", size=12),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=16, r=16, t=60, b=20),
        height=440,
    )
    fig.update_xaxes(ticksuffix="%", gridcolor="#F1F5F9")
    fig.update_yaxes(tickformat="$,.0f", gridcolor="#F1F5F9")
    return fig


def _localize_underperformance_df(rows: list[dict[str, Any]], mode: str) -> pd.DataFrame:
    """Format underperforming segment rows with clean Korean headers and values."""
    if not rows:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    if mode == "sub_category":
        for r in rows:
            records.append(
                {
                    "카테고리": ko_category(r.get("category")),
                    "세부 품목": ko_sub_category(r.get("sub_category")),
                    "매출액 ($)": f"${float(r.get('sales') or 0):,.2f}",
                    "영업이익 ($)": f"${float(r.get('profit') or 0):,.2f}",
                    "영업이익률 (%)": (
                        f"{r['profit_margin_pct']:.2f}%"
                        if r.get("profit_margin_pct") is not None
                        else "산출 불가"
                    ),
                    "평균 할인율 (%)": f"{float(r.get('avg_discount_pct') or 0):.2f}%",
                    "주문 건수": int(r.get("order_count") or 0),
                }
            )
    else:
        for r in rows:
            flags_ko = ", ".join(ko_flag(fl) for fl in r.get("flags", [])) or "정상"
            records.append(
                {
                    "연월": r.get("year_month"),
                    "권역": ko_region(r.get("region")),
                    "카테고리": ko_category(r.get("category")),
                    "매출액 ($)": f"${float(r.get('sales') or 0):,.2f}",
                    "목표 매출 ($)": (
                        f"${float(r['target_sales']):,.2f}"
                        if r.get("target_sales") is not None
                        else "산출 불가"
                    ),
                    "목표 달성률 (%)": (
                        f"{r['achievement_rate_pct']:.2f}%"
                        if r.get("achievement_rate_pct") is not None
                        else "산출 불가"
                    ),
                    "영업이익 ($)": f"${float(r.get('profit') or 0):,.2f}",
                    "평균 할인율 (%)": f"{float(r.get('avg_discount_pct') or 0):.2f}%",
                    "전월 대비 증감률 (%)": (
                        f"{r['mom_growth_pct']:.2f}%"
                        if r.get("mom_growth_pct") is not None
                        else "산출 불가"
                    ),
                    "저성과 유형": flags_ko,
                }
            )
    return pd.DataFrame(records)


def _clear_loaded_data() -> None:
    """Reset uploaded/sample dataset state and return to welcome landing screen."""
    import streamlit as st

    for key in (
        "use_sample_data",
        "loaded_sales_df",
        "loaded_file_names",
        "loaded_validation_report",
        "sales_uploader_ver",
        "uploaded_sales_bytes",
        "uploaded_sales_name",
        "uploaded_targets_bytes",
        "uploaded_targets_name",
        "active_data_signature",
        "active_core_ai_signature",
        "active_report_signature",
        "strategy_filter_signature",
        "cached_summary_sig",
        "cached_summary",
        "cached_graph_sig",
        "cached_graph_data",
        "last_analysis_status",
        "policy_diff_notes",
        "strategy_plan",
        "report_html",
        "report_pdf_bytes",
        "filter_years",
        "filter_months",
        "filter_regions",
        "filter_categories",
        "analysis_view_mode",
        "selected_closing_month",
        "tab2_scope",
        "sales_chat_messages",
    ):
        st.session_state.pop(key, None)


def _render_superstore_logo_svg(compact: bool = False) -> str:
    """Render bespoke Superstore corporate emblem + brand wordmark SVG."""
    if compact:
        return (
            '<svg width="38" height="38" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<defs>'
            '<linearGradient id="ssCompactBg" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
            '<stop offset="0%" stop-color="#0F2744"/><stop offset="100%" stop-color="#1D4ED8"/>'
            '</linearGradient>'
            '<linearGradient id="ssCompactGold" x1="16" y1="16" x2="48" y2="48" gradientUnits="userSpaceOnUse">'
            '<stop offset="0%" stop-color="#FBBF24"/><stop offset="100%" stop-color="#F59E0B"/>'
            '</linearGradient>'
            '</defs>'
            '<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#ssCompactBg)"/>'
            '<path d="M43 20H26C21.6 20 18 23.1 18 27C18 30.9 21.6 33.5 26 33.5H38C42.4 33.5 46 36.2 46 40C46 43.9 42.4 47 38 47H20" '
            'stroke="#FFFFFF" stroke-width="5.2" stroke-linecap="round"/>'
            '<circle cx="46" cy="19" r="5" fill="url(#ssCompactGold)"/>'
            '</svg>'
        )

    return (
        '<svg viewBox="0 0 560 116" width="100%" style="max-width:520px;height:auto;margin:2px auto 8px auto;display:block;" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="ssHeroBg" x1="0" y1="0" x2="96" y2="96" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#0F2744"/><stop offset="55%" stop-color="#1E3A8A"/><stop offset="100%" stop-color="#2563EB"/>'
        '</linearGradient>'
        '<linearGradient id="ssHeroGold" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FCD34D"/><stop offset="100%" stop-color="#F59E0B"/>'
        '</linearGradient>'
        '</defs>'
        '<rect x="12" y="10" width="94" height="94" rx="22" fill="url(#ssHeroBg)"/>'
        '<rect x="12" y="10" width="94" height="94" rx="22" stroke="#93C5FD" stroke-opacity="0.35" stroke-width="1.5"/>'
        '<path d="M75 37H48C41.4 37 36 41.7 36 47.5C36 53.3 41.4 57.5 48 57.5H68C74.6 57.5 80 61.8 80 67.5C80 73.3 74.6 78 68 78H39" '
        'stroke="#FFFFFF" stroke-width="7.5" stroke-linecap="round"/>'
        '<path d="M37 78H48" stroke="url(#ssHeroGold)" stroke-width="7.5" stroke-linecap="round"/>'
        '<circle cx="80" cy="34" r="7.5" fill="url(#ssHeroGold)"/>'
        '<text x="126" y="48" fill="#0F2744" font-size="31" font-weight="900" letter-spacing="1.5" font-family="Pretendard, Noto Sans KR, sans-serif">SUPERSTORE</text>'
        '<rect x="366" y="25" width="128" height="26" rx="13" fill="#EFF6FF" stroke="#BFDBFE"/>'
        '<text x="430" y="42" text-anchor="middle" fill="#1D4ED8" font-size="12" font-weight="800" letter-spacing="0.8" font-family="Pretendard, sans-serif">SALES PULSE</text>'
        '<text x="128" y="75" fill="#334155" font-size="14.5" font-weight="700" font-family="Pretendard, Noto Sans KR, sans-serif">Enterprise Sales Intelligence &amp; Policy Copilot</text>'
        '<rect x="128" y="88" width="118" height="4" rx="2" fill="#2563EB"/>'
        '<rect x="252" y="88" width="44" height="4" rx="2" fill="#F59E0B"/>'
        '</svg>'
    )


def _render_admin_health_panel(
    strategy_plan: StrategyPlan | None = None,
    graph_data: dict[str, Any] | None = None,
    force_offline: bool = False,
) -> None:
    """Render live AI/RAG/Qdrant/Neo4j/Parser/Guardrail status badges in sidebar admin mode."""
    import streamlit as st

    rows: list[tuple[str, str, str]] = []

    # 1. LLM status
    if strategy_plan is not None:
        if strategy_plan.execution_mode != "offline_rule_based":
            raw_model = str(strategy_plan.model_name or "NVIDIA NIM")
            short_model = raw_model.split("/")[-1][:18]
            rows.append(("LLM 모델", f"🟢 Live · {short_model}", "hb-green"))
        else:
            rows.append(("LLM 모델", "🟡 규칙 엔진", "hb-amber"))
    else:
        if not force_offline and get_api_key("NVIDIA_API_KEY"):
            rows.append(("LLM 모델", "🟢 NVIDIA NIM 준비", "hb-green"))
        elif not force_offline and (
            get_api_key("ANTHROPIC_API_KEY") or get_api_key("GEMINI_API_KEY")
        ):
            rows.append(("LLM 모델", "🟢 Live AI 준비", "hb-green"))
        else:
            rows.append(("LLM 모델", "🟡 오프라인 대기", "hb-amber"))

    # 2. RAG retrieval mode
    rag_mode = strategy_plan.rag_mode if strategy_plan is not None else ""
    if not rag_mode:
        for chat_msg in reversed(st.session_state.get("sales_chat_messages", [])):
            if chat_msg.get("role") == "assistant" and chat_msg.get("retrieval_mode"):
                rag_mode = str(chat_msg["retrieval_mode"])
                break
    if rag_mode in ("nvidia_embed_rerank", "qdrant_nvidia_rerank"):
        rows.append(("RAG 검색", "🟢 2단계 NVIDIA", "hb-green"))
    elif rag_mode in ("nvidia_embed", "qdrant_nvidia_embed"):
        rows.append(("RAG 검색", "🟢 NVIDIA 임베딩", "hb-green"))
    elif rag_mode == "qdrant_local_hash":
        rows.append(("RAG 검색", "🟣 Qdrant 로컬벡터", "hb-purple"))
    elif rag_mode == "keyword_tfidf":
        rows.append(("RAG 검색", "🟡 TF-IDF 폴백", "hb-amber"))
    elif not force_offline and get_api_key("NVIDIA_API_KEY"):
        rows.append(("RAG 검색", "🟢 2단계 NVIDIA 준비", "hb-green"))
    else:
        rows.append(("RAG 검색", "🟡 TF-IDF 대기", "hb-amber"))

    # 3. Qdrant Vector Store
    vec_mode = get_active_vector_store_mode()
    if vec_mode == "qdrant_cloud":
        rows.append(("Qdrant", "🟢 Cloud Live", "hb-green"))
    elif vec_mode == "qdrant_memory":
        rows.append(("Qdrant", "🟣 In-Memory 활성", "hb-purple"))
    else:
        rows.append(("Qdrant", "🟡 로컬 폴백", "hb-amber"))

    # 4. Neo4j Graph DB
    if graph_data is not None:
        nc = int(graph_data.get("node_count", 0))
        ec = int(graph_data.get("edge_count", 0))
        if graph_data.get("graph_mode") == "neo4j_live":
            rows.append(("Neo4j", f"🟢 AuraDB ({nc}N/{ec}E)", "hb-green"))
        else:
            rows.append(("Neo4j", f"🟡 인메모리 ({nc}N/{ec}E)", "hb-amber"))
    else:
        if is_neo4j_configured():
            rows.append(("Neo4j", "🟣 AuraDB 설정됨", "hb-purple"))
        else:
            rows.append(("Neo4j", "🟡 인메모리 대기", "hb-amber"))

    # 5. Archive docs & PDF/Fuzzy parsers
    kb_count = (
        sum(
            1
            for p in DEFAULT_KB_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in (".md", ".txt", ".pdf")
        )
        if DEFAULT_KB_DIR.exists()
        else 0
    )
    total_kb = kb_count + len(st.session_state.get("extra_policy_docs", []))
    has_pdf = importlib.util.find_spec("pdfplumber") is not None
    has_fuzzy = importlib.util.find_spec("rapidfuzz") is not None
    if has_pdf and has_fuzzy:
        rows.append(("아카이브·파서", f"🟢 KB {total_kb}종 · PDF·퍼지", "hb-green"))
    else:
        rows.append(("아카이브·파서", f"🟡 KB {total_kb}종 (일부 미설치)", "hb-amber"))

    # 6. Grounding & Policy Guardrails
    if strategy_plan is not None:
        v_cnt = strategy_plan.verified_count
        t_cnt = strategy_plan.total_strategies
        if v_cnt == t_cnt and strategy_plan.overall_policy_compliant:
            rows.append(("검증 가드레일", f"🟢 수치 {v_cnt}/{t_cnt} · 내규 OK", "hb-green"))
        else:
            rows.append(("검증 가드레일", f"🟡 수치 {v_cnt}/{t_cnt} · 확인", "hb-amber"))
    else:
        rows.append(("검증 가드레일", "⚪ CSV 업로드 대기", "hb-slate"))

    rows_html = "".join(
        f"<div class='health-row'>"
        f"<span class='health-key'>{html.escape(k)}</span>"
        f"<span class='health-badge {tone}' title='{html.escape(badge)}'>{html.escape(badge)}</span>"
        f"</div>"
        for k, badge, tone in rows
    )

    notes: list[str] = []
    if strategy_plan is not None and strategy_plan.fallback_reason:
        notes.append(f"LLM 폴백 사유: {str(strategy_plan.fallback_reason)[:95]}")
    if graph_data is not None and graph_data.get("neo4j_note"):
        notes.append(f"Neo4j: {str(graph_data['neo4j_note'])[:105]}")

    note_html = (
        "<div class='health-note'>"
        + "<br/>".join(html.escape(n) for n in notes)
        + "</div>"
        if notes
        else ""
    )

    st.markdown(
        "<div class='health-panel'>"
        "<div class='health-panel-title'>📡 실시간 시스템 연동 상태</div>"
        f"{rows_html}"
        f"{note_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_sales_chatbot_panel(
    summary: dict[str, Any] | None,
    graph_data: dict[str, Any] | None,
    extra_policy_docs: list[tuple[str, str]],
    force_offline: bool,
    admin_mode: bool,
    key_prefix: str = "dock",
) -> None:
    """Render docked right-side Sales Rep Assistant Chatbot (ready on welcome & active views)."""
    import streamlit as st

    st.markdown(
        "<div class='chat-rail-header'>"
        "<div class='chat-rail-title'><span class='chat-live-dot'></span> Superstore 세일즈 어시스턴트</div>"
        "<span class='chat-rail-tag'>사내 내규 코치</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    if "sales_chat_messages" not in st.session_state:
        st.session_state["sales_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "안녕하세요! **Superstore 세일즈 어시스턴트**입니다.\n"
                    "할인 상한, 예외 승인 절차, 추천 번들, 고객 반론 대응 멘트 등 **사내 영업 아카이브**에 근거해 바로 답변해 드립니다."
                ),
                "citations": [],
                "evidence_snippets": [],
                "in_scope": True,
            }
        ]

    clicked_quick_q: str | None = None
    qp_exp_col, qp_clr_col = st.columns([3.6, 1.0], vertical_alignment="top")
    with qp_exp_col:
        with st.expander("💡 자주 묻는 질문 예시", expanded=False):
            if st.button(
                f"📌 {SALES_REP_QUICK_QUESTIONS[0]}",
                use_container_width=True,
                key=f"{key_prefix}_qq0",
            ):
                clicked_quick_q = SALES_REP_QUICK_QUESTIONS[0]
            if st.button(
                f"📦 {SALES_REP_QUICK_QUESTIONS[1]}",
                use_container_width=True,
                key=f"{key_prefix}_qq1",
            ):
                clicked_quick_q = SALES_REP_QUICK_QUESTIONS[1]
            if st.button(
                f"🗣️ {SALES_REP_QUICK_QUESTIONS[2]}",
                use_container_width=True,
                key=f"{key_prefix}_qq2",
            ):
                clicked_quick_q = SALES_REP_QUICK_QUESTIONS[2]
            if st.button(
                f"🛡️ {SALES_REP_QUICK_QUESTIONS[3]}",
                use_container_width=True,
                key=f"{key_prefix}_qq3",
            ):
                clicked_quick_q = SALES_REP_QUICK_QUESTIONS[3]
    if qp_clr_col.button("초기화", use_container_width=True, key=f"{key_prefix}_qq_clear"):
        st.session_state.pop("sales_chat_messages", None)
        st.rerun()

    chat_box = st.container(height=415, border=True)
    with chat_box:
        for msg in st.session_state["sales_chat_messages"]:
            avatar_icon = "🔷" if msg["role"] == "assistant" else "👤"
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    cites = msg.get("citations") or []
                    if cites:
                        cite_pills = "".join(
                            f"<span class='chat-cite-pill'>📄 {html.escape(c)}</span>"
                            for c in cites
                        )
                        st.markdown(
                            f"<div class='chat-cite-wrap'>{cite_pills}</div>",
                            unsafe_allow_html=True,
                        )
                    snippets = msg.get("evidence_snippets") or []
                    if snippets:
                        with st.expander("📖 참고 원문 보기", expanded=False):
                            for sn in snippets:
                                st.markdown(f"**[{sn['citation']}]**")
                                st.caption(sn["text"])
                    if admin_mode and msg.get("retrieval_mode"):
                        st.caption(
                            f"[관리자] retrieval={msg.get('retrieval_mode')} · "
                            f"entities={msg.get('matched_entities') or []}"
                        )

    with st.form(f"{key_prefix}_sales_chat_form", clear_on_submit=True):
        c_in, c_btn = st.columns([4.0, 1.3], vertical_alignment="bottom")
        typed_q = c_in.text_input(
            "질문 입력",
            placeholder="할인 상한, 승인 절차, 번들, 멘트 질문...",
            label_visibility="collapsed",
            key=f"{key_prefix}_sales_chat_text",
        )
        submitted_q = c_btn.form_submit_button(
            "질문", type="primary", use_container_width=True
        )

    active_question = clicked_quick_q or (
        typed_q.strip() if submitted_q and typed_q.strip() else None
    )
    if active_question:
        st.session_state["sales_chat_messages"].append(
            {"role": "user", "content": active_question}
        )
        with st.spinner("사내 아카이브 확인 중..."):
            reply = answer_sales_rep_question(
                question=active_question,
                summary=summary,
                graph_data=graph_data,
                extra_policy_docs=extra_policy_docs,
                kb_dir=DEFAULT_KB_DIR,
                chat_history=st.session_state["sales_chat_messages"][:-1],
                offline=force_offline,
            )
        st.session_state["sales_chat_messages"].append(
            {
                "role": "assistant",
                "content": reply["answer"],
                "citations": reply.get("citations", []),
                "evidence_snippets": reply.get("evidence_snippets", []),
                "in_scope": reply.get("in_scope", True),
                "retrieval_mode": reply.get("retrieval_mode", ""),
                "matched_entities": reply.get("matched_entities", []),
            }
        )
        st.rerun()


def _render_welcome_screen(
    error_msg: str | None = None,
    extra_policy_docs: list[tuple[str, str]] | None = None,
    force_offline: bool = True,
    admin_mode: bool = False,
) -> None:
    """Render Superstore Sales Pulse welcome screen: Logo Hero, CSV Uploader & Right Chatbot."""
    import streamlit as st

    st.markdown(
        """
        <style>
          .welcome-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #F0F7FF 100%);
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 20px 24px 18px 24px;
            box-shadow: 0 6px 22px rgba(15, 39, 68, 0.06);
            text-align: center;
            margin-bottom: 14px;
          }
          .welcome-title {
            font-size: 1.5rem;
            font-weight: 800;
            color: #0F2744;
            letter-spacing: -0.02em;
            margin: 4px 0 6px 0;
            line-height: 1.3;
          }
          .welcome-desc {
            font-size: 0.9rem;
            color: #475569;
            margin: 0 auto;
            max-width: 640px;
            line-height: 1.55;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    logo_svg = _render_superstore_logo_svg(compact=False)
    main_ws, right_chat = st.columns([2.45, 1.3], gap="medium")

    with main_ws:
        st.markdown(
            f"""
            <div class="welcome-hero">
              {logo_svg}
              <div class="welcome-title">영업 실적 진단부터 사내 규정 코칭까지, 현장을 위한 세일즈 인텔리전스</div>
              <div class="welcome-desc">
                CSV 데이터를 올리면 <strong>목표 미달 · 허수 매출 · 전월 대비 급락</strong>을 자동 탐지하고,
                사내 내규·성공사례에 기반한 실행 전략과 임원 보고서(PDF)를 즉시 제공합니다.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if error_msg:
            st.error(error_msg)

        welcome_sales_files = st.file_uploader(
            "여기에 영업 실적 CSV 파일을 1~12개 이상 드래그하거나 선택하세요",
            type=["csv"],
            accept_multiple_files=True,
            key="welcome_sales_uploader",
            help=(
                "필수 컬럼: Order ID, Order Date, Region, Category, Sub-Category, "
                "Sales, Quantity, Discount, Profit"
            ),
        )
        with st.expander("월간 목표 매출 CSV도 함께 업로드하기 (선택)", expanded=False):
            welcome_targets = st.file_uploader(
                "목표 매출 CSV (Year-Month, Region, Category, Target_Sales)",
                type=["csv"],
                key="welcome_targets_uploader",
            )

        if welcome_sales_files:
            payloads = [(f.name, f.getvalue()) for f in welcome_sales_files]
            merged_df, merged_rep, loaded_names, err_msgs = load_and_merge_uploaded_sales(
                payloads, existing_df=None
            )
            for msg in err_msgs:
                st.error(msg)
            if merged_df is not None and not merged_df.empty:
                st.session_state["loaded_sales_df"] = merged_df
                st.session_state["loaded_file_names"] = loaded_names
                st.session_state["loaded_validation_report"] = merged_rep
                st.session_state["use_sample_data"] = False
                if welcome_targets is not None:
                    t_bytes = welcome_targets.getvalue()
                    t_df, _, t_err = load_uploaded_csv_safely(
                        t_bytes, welcome_targets.name, kind="targets"
                    )
                    if t_err or t_df is None:
                        st.warning(f"목표 CSV를 건너뛰었습니다: {t_err}")
                    else:
                        st.session_state["uploaded_targets_bytes"] = t_bytes
                        st.session_state["uploaded_targets_name"] = welcome_targets.name
                for cache_key in (
                    "uploaded_sales_bytes",
                    "uploaded_sales_name",
                    "active_data_signature",
                    "strategy_plan",
                    "report_html",
                    "report_pdf_bytes",
                    "filter_years",
                    "filter_months",
                    "filter_regions",
                    "filter_categories",
                    "selected_closing_month",
                ):
                    st.session_state.pop(cache_key, None)
                st.rerun()

        sample_path = resolve_csv_path(DEFAULT_SALES_PATH)
        if st.button(
            "🚀 기본 샘플 데이터(Superstore)로 바로 체험하기",
            type="primary",
            use_container_width=True,
            key="welcome_sample_btn",
        ):
            if not sample_path.exists():
                st.error(
                    "기본 샘플 데이터(Sample - Superstore.csv)를 찾을 수 없습니다. "
                    "위의 업로더를 통해 CSV 파일을 직접 업로드해 주세요."
                )
            else:
                st.session_state["use_sample_data"] = True
                for cache_key in (
                    "uploaded_sales_bytes",
                    "uploaded_sales_name",
                    "uploaded_targets_bytes",
                    "uploaded_targets_name",
                    "active_data_signature",
                    "strategy_plan",
                    "report_html",
                    "report_pdf_bytes",
                    "filter_years",
                    "filter_months",
                    "filter_regions",
                    "filter_categories",
                ):
                    st.session_state.pop(cache_key, None)
                st.rerun()

    with right_chat:
        _render_sales_chatbot_panel(
            summary=None,
            graph_data=None,
            extra_policy_docs=extra_policy_docs or [],
            force_offline=force_offline,
            admin_mode=admin_mode,
            key_prefix="welcome",
        )


def main() -> None:
    """Run the Superstore Sales Pulse executive & sales-rep dashboard application."""
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="Superstore Sales Pulse",
        page_icon="🔷",
        layout="wide",
        menu_items={
            "About": "Superstore Sales Pulse — 영업 실적 진단, 사내 내규 기반 AI 영업 전략 및 세일즈 어시스턴트 플랫폼"
        },
    )
    _inject_custom_css()

    has_uploaded_sales = (
        "loaded_sales_df" in st.session_state
        or "uploaded_sales_bytes" in st.session_state
    )
    use_sample = bool(st.session_state.get("use_sample_data", False))

    if not has_uploaded_sales and not use_sample:
        with st.sidebar:
            st.markdown(
                f"<div class='brand-lockup'>{_render_superstore_logo_svg(compact=True)}"
                "<div><div style='font-weight:800;color:#0F2744;font-size:1.05rem;'>Superstore Sales Pulse</div>"
                "<div style='font-size:0.75rem;color:#64748B;'>영업성과 · 사내내규 코파일럿</div></div></div>",
                unsafe_allow_html=True,
            )
            st.markdown("---")
            with st.expander("📚 적용 중인 사내 영업 아카이브", expanded=False):
                builtin_kb_files = (
                    sorted(
                        p.name
                        for p in DEFAULT_KB_DIR.iterdir()
                        if p.is_file() and p.suffix.lower() in (".md", ".txt", ".pdf")
                    )
                    if DEFAULT_KB_DIR.exists()
                    else []
                )
                if builtin_kb_files:
                    st.caption(f"현재 반영 문서 ({len(builtin_kb_files)}종):")
                    for fname in builtin_kb_files:
                        st.caption(f"• {fname}")
                st.info(
                    "신규·개정 사내 규정(`.md` / `.txt` / `.pdf`)은 지정 경로(`knowledge_base/`)에 "
                    "파일을 등록하면 자동으로 반영됩니다."
                )
            welcome_extra_docs: list[tuple[str, str]] = st.session_state.get(
                "extra_policy_docs", []
            )
            has_api_key_w = bool(
                get_api_key("NVIDIA_API_KEY")
                or get_api_key("ANTHROPIC_API_KEY")
                or get_api_key("GEMINI_API_KEY")
            )
            sample_path = resolve_csv_path(DEFAULT_SALES_PATH)
            if sample_path.exists() and st.button(
                "샘플 데이터 바로 열기", use_container_width=True, key="sb_sample_btn"
            ):
                st.session_state["use_sample_data"] = True
                st.rerun()

            st.markdown("---")
            admin_mode_w = st.toggle(
                "🔧 관리자 · 시스템 진단 보기",
                value=False,
                key="admin_diagnostic_mode",
                help="LLM·RAG·Qdrant·Neo4j·가드레일 실시간 연동 상태를 확인합니다.",
            )
            if admin_mode_w:
                _render_admin_health_panel(
                    strategy_plan=None,
                    graph_data=None,
                    force_offline=not has_api_key_w,
                )

        _render_welcome_screen(
            extra_policy_docs=welcome_extra_docs,
            force_offline=not has_api_key_w,
            admin_mode=admin_mode_w,
        )
        return

    # Load active dataset from session_state (uploaded multi/incremental DataFrame or sample Superstore CSV)
    sales_df: pd.DataFrame | None = None
    targets_df: pd.DataFrame | None = None
    validation_report: dict[str, Any] = {}
    loaded_file_names: list[str] = list(st.session_state.get("loaded_file_names", []))
    source_label = "Sample - Superstore.csv"

    if "loaded_sales_df" in st.session_state:
        cached_df = st.session_state["loaded_sales_df"]
        if isinstance(cached_df, pd.DataFrame) and not cached_df.empty:
            sales_df = cached_df.copy()
            validation_report = dict(
                st.session_state.get("loaded_validation_report", {})
            )
            source_label = (
                ", ".join(loaded_file_names)
                if loaded_file_names
                else "uploaded_sales.csv"
            )
    elif "uploaded_sales_bytes" in st.session_state:
        s_df, s_rep, s_err = load_uploaded_csv_safely(
            st.session_state["uploaded_sales_bytes"],
            st.session_state.get("uploaded_sales_name", "uploaded_sales.csv"),
            kind="sales",
        )
        if s_err or s_df is None:
            _clear_loaded_data()
            _render_welcome_screen(error_msg=s_err)
            return
        sales_df = s_df
        validation_report = s_rep or {}
        source_label = st.session_state.get("uploaded_sales_name", "uploaded_sales.csv")
        loaded_file_names = [source_label]

    if "uploaded_targets_bytes" in st.session_state:
        t_df, t_rep, t_err = load_uploaded_csv_safely(
            st.session_state["uploaded_targets_bytes"],
            st.session_state.get("uploaded_targets_name", "uploaded_targets.csv"),
            kind="targets",
        )
        if not t_err and t_df is not None:
            targets_df = t_df
            if validation_report:
                validation_report = {
                    "total_rows": validation_report.get("total_rows", 0),
                    "valid_rows": validation_report.get("valid_rows", 0),
                    "dropped_rows": validation_report.get("dropped_rows", 0),
                    "warnings": list(validation_report.get("warnings", []))
                    + list((t_rep or {}).get("warnings", [])),
                    "sales_report": validation_report,
                    "targets_report": t_rep,
                }

    if sales_df is None:
        resolved_sales = resolve_csv_path(DEFAULT_SALES_PATH)
        resolved_targets = resolve_csv_path(DEFAULT_TARGETS_PATH)
        if not resolved_sales.exists():
            _clear_loaded_data()
            _render_welcome_screen(
                error_msg="기본 샘플 데이터 파일을 찾을 수 없습니다. CSV 파일을 직접 업로드해 주세요."
            )
            return
        default_targets = resolved_targets if resolved_targets.exists() else None
        sales_df, fallback_targets, default_report = ingest_data(
            sales_path=resolved_sales, targets_path=default_targets
        )
        if targets_df is None:
            targets_df = fallback_targets
        validation_report = default_report
        source_label = resolved_sales.name
        loaded_file_names = [resolved_sales.name]

    with st.sidebar:
        st.header("데이터 및 분석 설정")
        period_summary = _format_loaded_period_label(sales_df, loaded_file_names)
        st.markdown(
            f"<div class='sidebar-stat'><strong>로드 현황:</strong> {html.escape(period_summary)}</div>",
            unsafe_allow_html=True,
        )
        if loaded_file_names:
            with st.expander(f"로드된 파일 목록 ({len(loaded_file_names)}개)", expanded=False):
                for fname in loaded_file_names:
                    st.caption(f"• {fname}")

        btn_c1, btn_c2 = st.columns(2)
        btn_c1.button(
            "🏠 초기 화면",
            on_click=_clear_loaded_data,
            use_container_width=True,
            key="back_to_welcome_btn",
        )
        btn_c2.button(
            "로드된 데이터 초기화",
            on_click=_clear_loaded_data,
            use_container_width=True,
            key="reset_loaded_data_btn",
        )

        with st.expander("영업 데이터 파일 업로드 · 월별 추가", expanded=False):
            upload_mode = st.radio(
                "업로드 방식",
                ["새로 분석 (일괄 업로드)", "기존 데이터에 월별 파일 추가 (누적 업로드)"],
                key="sales_upload_mode",
            )
            uploader_ver = int(st.session_state.get("sales_uploader_ver", 0))
            uploaded_sales_list = st.file_uploader(
                "매출 CSV 선택 (1~12개 이상 동시 가능)",
                type=["csv"],
                accept_multiple_files=True,
                key=f"sidebar_sales_uploader_{uploader_ver}",
            )
            if uploaded_sales_list and st.button(
                "업로드 파일 반영하기",
                type="primary",
                use_container_width=True,
                key="apply_sales_upload_btn",
            ):
                is_append = "누적" in upload_mode
                payloads = [(f.name, f.getvalue()) for f in uploaded_sales_list]
                merged_df, merged_rep, new_names, err_msgs = load_and_merge_uploaded_sales(
                    payloads,
                    existing_df=(sales_df if is_append else None),
                )
                for msg in err_msgs:
                    st.error(msg)
                if merged_df is not None and not merged_df.empty:
                    if is_append:
                        combined_names = list(
                            dict.fromkeys([*loaded_file_names, *new_names])
                        )
                    else:
                        combined_names = list(dict.fromkeys(new_names))
                    st.session_state["loaded_sales_df"] = merged_df
                    st.session_state["loaded_file_names"] = combined_names
                    st.session_state["loaded_validation_report"] = merged_rep
                    st.session_state["use_sample_data"] = False
                    st.session_state["sales_uploader_ver"] = uploader_ver + 1
                    for cache_key in (
                        "uploaded_sales_bytes",
                        "uploaded_sales_name",
                        "active_data_signature",
                        "strategy_plan",
                        "report_html",
                        "report_pdf_bytes",
                        "filter_years",
                        "filter_months",
                        "filter_regions",
                        "filter_categories",
                        "selected_closing_month",
                    ):
                        st.session_state.pop(cache_key, None)
                    st.rerun()

            uploaded_targets = st.file_uploader(
                "새 목표 매출 CSV 업로드 (선택)",
                type=["csv"],
                key=f"sidebar_targets_uploader_{uploader_ver}",
            )
            if uploaded_targets is not None:
                t_bytes = uploaded_targets.getvalue()
                if t_bytes != st.session_state.get("uploaded_targets_bytes"):
                    t_df, t_rep, t_err = load_uploaded_csv_safely(
                        t_bytes, uploaded_targets.name, kind="targets"
                    )
                    if t_err:
                        st.error(t_err)
                    else:
                        st.session_state["uploaded_targets_bytes"] = t_bytes
                        st.session_state["uploaded_targets_name"] = uploaded_targets.name
                        targets_df = t_df

        targets_df, targets_auto_generated = ensure_targets_for_sales(
            sales_df, targets_df
        )
        if targets_auto_generated:
            warns = list(validation_report.get("warnings", []))
            warns.append(
                "목표 매출 미존재/불일치 구간에 직전 3개월 이동평균×1.08 기준 목표를 자동 생성했습니다."
            )
            validation_report["warnings"] = warns

        with st.expander("데이터 검증 리포트 보기", expanded=False):
            st.write(
                f"- 전체 건수: **{validation_report.get('total_rows', len(sales_df)):,}건**\n"
                f"- 유효 건수: **{validation_report.get('valid_rows', len(sales_df)):,}건**\n"
                f"- 제외 건수: **{validation_report.get('dropped_rows', 0):,}건**"
            )
            for warn in validation_report.get("warnings", []):
                st.caption(f"• {warn}")

        all_years = sorted(sales_df["Year-Month"].str.slice(0, 4).unique().tolist())
        all_months = sorted(sales_df["Year-Month"].str.slice(5, 7).unique().tolist())
        all_regions = sorted(sales_df["Region"].unique().tolist())
        all_categories = sorted(sales_df["Category"].unique().tolist())

        def _reset_filters() -> None:
            st.session_state["filter_years"] = all_years
            st.session_state["filter_months"] = all_months
            st.session_state["filter_regions"] = all_regions
            st.session_state["filter_categories"] = all_categories

        f_head, f_btn = st.columns([1.8, 1.2])
        f_head.subheader("조회 필터")
        f_btn.button("초기화", on_click=_reset_filters, use_container_width=True)

        sel_years = st.multiselect(
            "연도", all_years, default=all_years, key="filter_years"
        )
        sel_months = st.multiselect(
            "월", all_months, default=all_months, key="filter_months"
        )
        sel_regions = st.multiselect(
            "권역",
            all_regions,
            default=all_regions,
            format_func=ko_region,
            key="filter_regions",
        )
        sel_categories = st.multiselect(
            "카테고리",
            all_categories,
            default=all_categories,
            format_func=ko_category,
            key="filter_categories",
        )

    # Apply filters and run M2 analytics
    filtered_sales, filtered_targets = filter_sales_and_targets(
        sales_df, targets_df, sel_years, sel_months, sel_regions, sel_categories
    )
    filtered_orders = (
        int(filtered_sales["Order ID"].nunique()) if not filtered_sales.empty else 0
    )

    with st.sidebar:
        st.markdown(
            f"<div class='sidebar-stat'>현재 필터 적용: 주문 <strong>{filtered_orders:,}건</strong> · "
            f"거래 항목 <strong>{len(filtered_sales):,}건</strong></div>",
            unsafe_allow_html=True,
        )
        with st.expander("📚 적용 중인 사내 영업 아카이브", expanded=False):
            builtin_kb_files = (
                sorted(
                    p.name
                    for p in DEFAULT_KB_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in (".md", ".txt", ".pdf")
                )
                if DEFAULT_KB_DIR.exists()
                else []
            )
            if builtin_kb_files:
                st.caption(f"기본 반영 문서 ({len(builtin_kb_files)}종):")
                for fname in builtin_kb_files:
                    st.caption(f"• {fname}")
            st.info(
                "신규·개정 사내 규정(`.md` / `.txt` / `.pdf`)은 지정 경로(`knowledge_base/`)에 "
                "파일을 등록하면 자동으로 반영됩니다."
            )
            cur_extra = st.session_state.get("extra_policy_docs", [])
            if cur_extra:
                st.caption(
                    "관리자 테스트 문서 적용 중: "
                    + ", ".join(name for name, _ in cur_extra)
                )

        st.subheader("영업 전략 · 보고서 실행")
        has_api_key = bool(
            get_api_key("NVIDIA_API_KEY")
            or get_api_key("ANTHROPIC_API_KEY")
            or get_api_key("GEMINI_API_KEY")
        )
        run_strategy_btn = st.button("영업 전략 재분석", use_container_width=True)
        run_report_btn = st.button("임원 보고서 재생성", use_container_width=True)

        st.markdown("---")
        admin_mode = st.toggle(
            "🔧 관리자 · 시스템 진단 보기",
            value=False,
            key="admin_diagnostic_mode",
            help="개발·아키텍처 진단용(지식 그래프·임시 규정 테스트·엔진 상태) 화면을 표시합니다.",
        )
        neo4j_ready = is_neo4j_configured()
        if admin_mode:
            with st.expander("임시 규정 문서 테스트 업로드 (관리자 시연용)", expanded=False):
                uploaded_policies = st.file_uploader(
                    "테스트용 규정/지침 업로드 (.md / .txt / .pdf)",
                    type=["md", "txt", "pdf"],
                    accept_multiple_files=True,
                    key="sidebar_policy_uploader",
                )
                if uploaded_policies is not None:
                    decoded_docs: list[tuple[str, str]] = []
                    for f in uploaded_policies:
                        doc_text, doc_err = decode_policy_document(f.name, f.getvalue())
                        if doc_err:
                            st.warning(doc_err)
                        elif doc_text.strip():
                            decoded_docs.append((f.name, doc_text))
                    st.session_state["extra_policy_docs"] = decoded_docs
                if st.session_state.get("extra_policy_docs") and st.button(
                    "임시 테스트 문서 해제",
                    use_container_width=True,
                    key="clear_admin_extra_policy",
                ):
                    st.session_state.pop("extra_policy_docs", None)
                    st.rerun()

            force_offline = st.checkbox(
                "규칙 기반 오프라인 모드 사용",
                value=not has_api_key,
                help="외부 API 키가 없는 환경에서는 자동으로 오프라인 규칙 기반 분석이 실행됩니다.",
            )
            sync_neo4j_btn = st.button(
                "Neo4j AuraDB 그래프 동기화" if neo4j_ready else "지식 그래프 새로고침",
                use_container_width=True,
                help="NEO4J_URI/PASSWORD 설정 시 AuraDB로 동기화하고, 미설정 시 인메모리 지식 그래프로 분석합니다.",
            )
        else:
            force_offline = not has_api_key
            sync_neo4j_btn = False

    extra_policy_docs: list[tuple[str, str]] = st.session_state.get(
        "extra_policy_docs", []
    )

    filter_sig = (
        source_label,
        len(sales_df),
        len(filtered_sales),
        tuple(sel_years),
        tuple(sel_months),
        tuple(sel_regions),
        tuple(sel_categories),
    )
    if st.session_state.get("cached_summary_sig") == filter_sig and isinstance(
        st.session_state.get("cached_summary"), dict
    ):
        summary = st.session_state["cached_summary"]
    else:
        summary = analyze_sales(
            filtered_sales, filtered_targets, validation_report=validation_report
        )
        st.session_state["cached_summary_sig"] = filter_sig
        st.session_state["cached_summary"] = summary

    extra_docs_sig = tuple(
        (name, hashlib.md5(txt.encode("utf-8")).hexdigest()[:8])
        for name, txt in extra_policy_docs
    )
    graph_sig = (filter_sig, extra_docs_sig)
    if (
        sync_neo4j_btn
        or st.session_state.get("cached_graph_sig") != graph_sig
        or not isinstance(st.session_state.get("cached_graph_data"), dict)
    ):
        graph_data = build_sales_knowledge_graph(
            sales_df=filtered_sales,
            summary=summary,
            extra_policy_docs=extra_policy_docs,
            sync_neo4j=bool(sync_neo4j_btn or neo4j_ready),
        )
        st.session_state["cached_graph_sig"] = graph_sig
        st.session_state["cached_graph_data"] = graph_data
        if sync_neo4j_btn:
            st.sidebar.info(
                graph_data.get("neo4j_note")
                or "인메모리 지식 그래프를 최신 데이터 기준으로 갱신했습니다."
            )
    else:
        graph_data = st.session_state["cached_graph_data"]

    graph_context_str = format_graph_context_for_llm(graph_data)
    core_ai_signature = (
        source_label,
        len(sales_df),
        force_offline,
        extra_docs_sig,
    )
    core_ai_changed = st.session_state.get("active_core_ai_signature") != core_ai_signature
    force_refresh = bool(st.session_state.pop("force_refresh_strategy", False))

    def _run_and_record_strategy(prev_plan: StrategyPlan | None) -> StrategyPlan:
        t0 = time.perf_counter()
        with st.spinner("사내 규정·과거 사례와 실적 데이터를 교차 검증 중입니다..."):
            new_plan = generate_strategy_plan(
                summary=summary,
                output_path=None,
                offline=force_offline,
                extra_policy_docs=extra_policy_docs,
                graph_context=graph_context_str,
                graph_data=graph_data,
            )
        elapsed_sec = round(time.perf_counter() - t0, 2)
        st.session_state["last_analysis_status"] = {
            "run_at_kst": datetime.now(timezone(timedelta(hours=9))).strftime(
                "%Y-%m-%d %H:%M:%S (KST)"
            ),
            "source_label": period_summary,
            "elapsed_sec": elapsed_sec,
            "engine_mode": new_plan.engine_mode,
            "rag_mode": new_plan.rag_mode,
            "verified": f"{new_plan.verified_count}/{new_plan.total_strategies}",
        }
        st.session_state["policy_diff_notes"] = compute_policy_strategy_diff(
            prev_plan,
            new_plan,
            extra_doc_names=[name for name, _ in extra_policy_docs],
        )
        st.session_state["strategy_filter_signature"] = filter_sig
        return new_plan

    # Initialize or refresh M3 StrategyPlan ONLY on data/policy/mode changes or explicit button click (filter clicks stay instant!)
    if "strategy_plan" not in st.session_state or core_ai_changed or force_refresh:
        prev_plan_snapshot = st.session_state.get("strategy_plan")
        st.session_state["active_core_ai_signature"] = core_ai_signature
        can_reuse_cached_offline = (
            force_offline
            and not force_refresh
            and not run_strategy_btn
            and DEFAULT_STRATEGY_PATH.exists()
            and "loaded_sales_df" not in st.session_state
            and "uploaded_sales_bytes" not in st.session_state
            and not extra_policy_docs
            and len(filtered_sales) == len(sales_df)
        )
        if can_reuse_cached_offline:
            try:
                reused_plan = StrategyPlan.model_validate_json(
                    DEFAULT_STRATEGY_PATH.read_text(encoding="utf-8")
                )
                st.session_state["strategy_plan"] = reused_plan
                st.session_state["last_analysis_status"] = {
                    "run_at_kst": format_kst_timestamp(reused_plan.generated_at),
                    "source_label": period_summary,
                    "elapsed_sec": 0.0,
                    "engine_mode": reused_plan.engine_mode,
                    "rag_mode": reused_plan.rag_mode,
                    "verified": f"{reused_plan.verified_count}/{reused_plan.total_strategies}",
                }
                st.session_state["strategy_filter_signature"] = filter_sig
            except Exception:
                st.session_state["strategy_plan"] = _run_and_record_strategy(
                    prev_plan_snapshot
                )
        else:
            st.session_state["strategy_plan"] = _run_and_record_strategy(
                prev_plan_snapshot
            )

    if run_strategy_btn:
        prev_plan_snapshot = st.session_state.get("strategy_plan")
        st.session_state["strategy_plan"] = _run_and_record_strategy(prev_plan_snapshot)
        st.sidebar.success("AI 전략 재분석 및 수치 검증을 완료했습니다.")

    strategy_plan: StrategyPlan = st.session_state["strategy_plan"]
    if admin_mode:
        with st.sidebar:
            _render_admin_health_panel(
                strategy_plan=strategy_plan,
                graph_data=graph_data,
                force_offline=force_offline,
            )

    # Single-row Executive Header (PDF/HTML download buttons rendered right after Dual-View selection below)
    # Wait: resolve Dual-View scope first so reports & PDF always reflect the currently selected closing month!
    available_months = [
        str(m["year_month"]) for m in summary.get("monthly_trend", [])
    ]
    pre_view_mode = st.session_state.get("analysis_view_mode", "전체 기간 추이")
    pre_selected_month = st.session_state.get("selected_closing_month")
    if pre_view_mode == "기준 마감월 선택" and available_months:
        if pre_selected_month not in available_months:
            pre_selected_month = available_months[-1]
        active_closing_view: dict[str, Any] | None = compute_monthly_closing_view(
            summary, pre_selected_month
        )
    else:
        pre_selected_month = None
        active_closing_view = None

    report_signature = (
        filter_sig,
        strategy_plan.generated_at,
        strategy_plan.verified_count,
        tuple(s.target_segment for s in strategy_plan.strategies),
        pre_view_mode,
        pre_selected_month,
    )
    report_changed = st.session_state.get("active_report_signature") != report_signature

    if (
        run_report_btn
        or "report_html" not in st.session_state
        or "report_pdf_bytes" not in st.session_state
        or report_changed
        or core_ai_changed
        or force_refresh
    ):
        html_content = generate_executive_report(
            summary=summary,
            strategy_plan=strategy_plan,
            output_path=None,
            closing_view=active_closing_view,
        )
        st.session_state["report_html"] = html_content
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_html = Path(tmp_dir) / "report.html"
            tmp_pdf = Path(tmp_dir) / "report.pdf"
            tmp_html.write_text(html_content, encoding="utf-8")
            generate_pdf_report(
                html_path=tmp_html,
                pdf_path=tmp_pdf,
                summary=summary,
                highlight_month=pre_selected_month,
            )
            st.session_state["report_pdf_bytes"] = tmp_pdf.read_bytes()
        st.session_state["active_report_signature"] = report_signature
        if run_report_btn:
            st.sidebar.success("임원 보고서 HTML 및 PDF를 재생성했습니다.")

    report_html: str = st.session_state.get("report_html", "")
    report_pdf_bytes: bytes | None = st.session_state.get("report_pdf_bytes")

    # Single-row Superstore Sales Pulse Header + Chatbot toggle (downloads live in Tab 4)
    hdr_left, hdr_chat = st.columns([5.2, 1.3], vertical_alignment="center")
    with hdr_left:
        st.markdown(
            f"<div class='brand-lockup'>{_render_superstore_logo_svg(compact=True)}"
            "<div class='exec-header-wrap'>"
            "<div class='exec-title'>Superstore Sales Pulse</div>"
            "<div class='exec-subtitle'>데이터 정합성 검증 · 3중 저성과 탐지 · 사내 내규 기반 세일즈 코파일럿</div>"
            "</div></div>",
            unsafe_allow_html=True,
        )
    with hdr_chat:
        show_chatbot = st.toggle("💬 세일즈 챗봇", value=True, key="dock_chatbot_toggle")

    # Real-Time Session Analysis Status Strip + Refresh button (P0-2)
    live_status = st.session_state.get("last_analysis_status")
    pipeline_status = load_pipeline_status(DEFAULT_STATUS_PATH)
    st_col, ref_col = st.columns([5.2, 1.3], vertical_alignment="center")
    with st_col:
        if live_status:
            if admin_mode:
                st.markdown(
                    f"<div class='status-strip'>"
                    f"<strong>최근 분석 시각:</strong> {html.escape(str(live_status['run_at_kst']))} · "
                    f"<strong>분석 데이터:</strong> {html.escape(str(live_status['source_label']))} · "
                    f"<strong>소요 시간:</strong> {html.escape(str(live_status['elapsed_sec']))}초 · "
                    f"<strong>엔진:</strong> {html.escape(str(live_status['engine_mode']))} · "
                    f"<strong>검증:</strong> {html.escape(str(live_status['verified']))}"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='status-strip'>"
                    f"<strong>최근 분석 시각:</strong> {html.escape(str(live_status['run_at_kst']))} · "
                    f"<strong>분석 데이터:</strong> {html.escape(str(live_status['source_label']))} · "
                    f"<strong>소요 시간:</strong> {html.escape(str(live_status['elapsed_sec']))}초 · "
                    f"<strong>검증:</strong> 수치·사내내규 준수 ({html.escape(str(live_status['verified']))})"
                    "</div>",
                    unsafe_allow_html=True,
                )
        if admin_mode and pipeline_status:
            p_kst = format_kst_timestamp(pipeline_status.get("last_run_at"))
            p_file = pipeline_status.get("source_file", "기본 파일")
            st.caption(f"📁 폴더 감시 자동 실행(inbox) 최근 이력: {p_kst} · {p_file}")
    with ref_col:
        if st.button("최신 결과 새로고침", use_container_width=True):
            st.cache_data.clear()
            for cache_key in (
                "strategy_plan",
                "report_html",
                "report_pdf_bytes",
                "active_core_ai_signature",
                "active_report_signature",
                "cached_summary_sig",
                "cached_summary",
            ):
                st.session_state.pop(cache_key, None)
            st.session_state["force_refresh_strategy"] = True
            st.rerun()

    # Split Active Workspace: Left 4-Tab Analytics/Reports + Right Docked Sales Chatbot
    if show_chatbot:
        main_col, chat_col = st.columns([2.85, 1.25], gap="medium")
    else:
        main_col = st.container()
        chat_col = None

    with main_col:
        ctrl_c1, ctrl_c2 = st.columns([2.4, 1.6], vertical_alignment="center")
        with ctrl_c1:
            view_mode = st.radio(
                "분석 기준 선택",
                ["전체 기간 추이", "기준 마감월 선택"],
                horizontal=True,
                key="analysis_view_mode",
            )
        selected_closing_month: str | None = None
        with ctrl_c2:
            if view_mode == "기준 마감월 선택" and available_months:
                reversed_months = list(reversed(available_months))
                cur_sel = st.session_state.get("selected_closing_month")
                if cur_sel not in reversed_months:
                    st.session_state["selected_closing_month"] = reversed_months[0]
                selected_closing_month = st.selectbox(
                    "기준 마감월 (최신 월 기본)",
                    reversed_months,
                    key="selected_closing_month",
                )
            elif available_months:
                st.caption(
                    f"조회 기간: **{available_months[0]} ~ {available_months[-1]}** "
                    f"({len(available_months)}개월 · 월평균 매출 **${summary['overall_kpi'].get('monthly_avg_sales', 0.0):,.0f}**)"
                )

    # Clean 4-Tab Workspace (+ optional 5th Admin Diagnostics tab)
    tab_titles = [
        "1. 경영진 요약",
        "2. 저성과·할인 리스크 진단",
        "3. 사내 규정 기반 영업 전략",
        "4. 임원 보고서 미리보기",
    ]
    if admin_mode:
        tab_titles.append("5. 아키텍처 · 지식 그래프 (관리자)")

    tabs = main_col.tabs(tab_titles)
    tab1, tab2, tab3, tab4 = tabs[:4]
    tab_admin = tabs[4] if admin_mode and len(tabs) > 4 else None

    kpi = summary["overall_kpi"]
    counts = summary["underperforming_segments"]["summary_counts"]
    total_alerts = (
        counts["target_miss_count"]
        + counts["margin_erosion_segment_count"]
        + counts["mom_drop_segment_count"]
    )

    with tab1:
        if view_mode == "기준 마감월 선택" and selected_closing_month:
            closing = compute_monthly_closing_view(summary, selected_closing_month)
            c_ach = closing.get("achievement_rate_pct")
            c_margin = closing.get("profit_margin_pct")
            c_mom = closing.get("sales_mom_pct")
            c_vs_avg = closing.get("sales_vs_avg_pct")
            c_margin_pp = closing.get("profit_margin_mom_pp")

            c_ach_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if (c_ach is not None and c_ach >= 95.0)
                else ("warn" if (c_ach is not None and c_ach >= 80.0) else "danger")
            )
            c_margin_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if (c_margin is not None and c_margin >= 10.0)
                else ("warn" if (c_margin is not None and c_margin >= 5.0) else "danger")
            )
            c_alert_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if closing["total_alerts_count"] == 0
                else ("warn" if closing["multi_flag_critical_count"] == 0 else "danger")
            )
            c_sales_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if (c_mom is None or c_mom >= 0.0)
                else ("warn" if c_mom > -15.0 else "danger")
            )

            mom_badge = (
                f"전월 대비 {c_mom:+.2f}%"
                if c_mom is not None
                else "기준 첫 달"
            )
            vs_avg_txt = (
                f"월평균 대비 {c_vs_avg:+.1f}%"
                if c_vs_avg is not None
                else "월평균 비교"
            )
            target_sub = (
                f"목표 ${closing['target_sales']:,.0f}"
                if closing.get("target_sales") is not None
                else ""
            )
            pp_text = (
                f" ({c_margin_pp:+.2f}%p)" if c_margin_pp is not None else ""
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                _render_kpi_card(
                    label=f"당월 매출액 ({selected_closing_month})",
                    value=f"${closing['sales']:,.2f}",
                    badge_text=mom_badge,
                    badge_tone=c_sales_tone,
                    sub_text=f"{vs_avg_txt} · {target_sub}".strip(" ·"),
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                _render_kpi_card(
                    label=f"당월 목표 달성률 ({selected_closing_month})",
                    value=f"{c_ach:.2f}%" if c_ach is not None else "산출 불가",
                    badge_text=(
                        "목표 달성 양호"
                        if c_ach_tone == "ok"
                        else ("목표 근접 주의" if c_ach_tone == "warn" else "목표 미달 위험")
                    ),
                    badge_tone=c_ach_tone,
                    sub_text=(
                        "임시 기준 목표 (당월×1.05 · 4개월+ 누적 권장)"
                        if summary["metadata"].get("single_month_provisional_target")
                        else f"당월 목표 미달 {closing['target_miss_count']}건"
                    ),
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                _render_kpi_card(
                    label=f"당월 영업이익 · 이익률 ({selected_closing_month})",
                    value=f"${closing['profit']:,.2f}",
                    badge_text=(
                        f"이익률 {c_margin:.2f}%{pp_text}"
                        if c_margin is not None
                        else "산출 불가"
                    ),
                    badge_tone=c_margin_tone,
                    sub_text=f"평균 할인율 {closing['avg_discount_pct']:.2f}% · 주문 {closing['order_count']:,}건",
                ),
                unsafe_allow_html=True,
            )
            k4.markdown(
                _render_kpi_card(
                    label=f"당월 저성과 경고 ({selected_closing_month})",
                    value=f"{closing['total_alerts_count']:,}건",
                    badge_text=f"복합 위기 {closing['multi_flag_critical_count']}건",
                    badge_tone=c_alert_tone,
                    sub_text=(
                        f"할인 악화 {closing['margin_erosion_segment_count']}건 · "
                        f"급락 {closing['mom_drop_segment_count']}건"
                    ),
                ),
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            col_left, col_right = st.columns([3, 2])
            with col_left:
                st.plotly_chart(
                    _build_monthly_trend_chart(
                        summary["monthly_trend"], highlight_month=selected_closing_month
                    ),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
            with col_right:
                heatmap_metric = st.radio(
                    "히트맵 분석 지표",
                    ["profit_margin_pct", "achievement_rate_pct", "avg_discount_pct"],
                    format_func=lambda m: {
                        "profit_margin_pct": "영업이익률 (%)",
                        "achievement_rate_pct": "목표 달성률 (%)",
                        "avg_discount_pct": "평균 할인율 (%)",
                    }[m],
                    horizontal=True,
                    key="heatmap_metric_closing",
                )
                month_sales = filtered_sales.loc[
                    filtered_sales["Year-Month"].astype(str) == selected_closing_month
                ].copy()
                month_targets = (
                    filtered_targets.loc[
                        filtered_targets["Year-Month"].astype(str)
                        == selected_closing_month
                    ].copy()
                    if filtered_targets is not None
                    else None
                )
                month_summary = analyze_sales(
                    month_sales, month_targets, auto_generate_targets=False
                )
                st.caption(f"기준 마감월 성과 분포: **{selected_closing_month}**")
                st.plotly_chart(
                    _build_region_category_heatmap(
                        month_summary.get("by_region_category", []), metric=heatmap_metric
                    ),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
        else:
            ach = kpi.get("overall_achievement_rate_pct")
            margin = kpi.get("overall_profit_margin_pct")
            ach_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if (ach is not None and ach >= 95.0)
                else ("warn" if (ach is not None and ach >= 80.0) else "danger")
            )
            margin_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if (margin is not None and margin >= 10.0)
                else ("warn" if (margin is not None and margin >= 5.0) else "danger")
            )
            alert_tone: Literal["ok", "warn", "danger"] = (
                "ok"
                if counts["multi_flag_critical_count"] == 0
                else ("warn" if counts["multi_flag_critical_count"] < 20 else "danger")
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                _render_kpi_card(
                    label="총 매출액",
                    value=f"${kpi['total_sales']:,.2f}",
                    badge_text=f"주문 {kpi['total_orders']:,}건",
                    badge_tone="ok",
                    sub_text=(
                        f"월평균 ${kpi.get('monthly_avg_sales', 0.0):,.0f} · 목표 ${kpi['total_target_sales']:,.0f}"
                        if kpi.get("total_target_sales") is not None
                        else f"월평균 ${kpi.get('monthly_avg_sales', 0.0):,.0f}"
                    ),
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                _render_kpi_card(
                    label="목표 달성률",
                    value=f"{ach:.2f}%" if ach is not None else "산출 불가",
                    badge_text=(
                        "목표 달성 양호"
                        if ach_tone == "ok"
                        else ("목표 근접 주의" if ach_tone == "warn" else "목표 미달 위험")
                    ),
                    badge_tone=ach_tone,
                    sub_text=(
                        "임시 기준 목표 (당월×1.05 · 4개월+ 누적 권장)"
                        if summary["metadata"].get("single_month_provisional_target")
                        else f"목표 미달 구간 {counts['target_miss_count']}건"
                    ),
                ),
                unsafe_allow_html=True,
            )
            weighted_disc = kpi.get("weighted_avg_discount_pct", kpi["avg_discount_pct"])
            k3.markdown(
                _render_kpi_card(
                    label="총 영업이익 · 영업이익률",
                    value=f"${kpi['total_profit']:,.2f}",
                    badge_text=f"이익률 {margin:.2f}%" if margin is not None else "산출 불가",
                    badge_tone=margin_tone,
                    sub_text=f"단순 할인 {kpi['avg_discount_pct']:.2f}% · 매출가중 {weighted_disc:.2f}%",
                ),
                unsafe_allow_html=True,
            )
            k4.markdown(
                _render_kpi_card(
                    label="저성과 경고 건수",
                    value=f"{total_alerts:,}건",
                    badge_text=f"복합 위기 {counts['multi_flag_critical_count']}건",
                    badge_tone=alert_tone,
                    sub_text=f"할인 적자 품목 {counts['margin_erosion_sub_category_count']}개",
                ),
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            col_left, col_right = st.columns([3, 2])
            with col_left:
                st.plotly_chart(
                    _build_monthly_trend_chart(summary["monthly_trend"]),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
            with col_right:
                heatmap_metric = st.radio(
                    "히트맵 분석 지표",
                    ["profit_margin_pct", "achievement_rate_pct", "avg_discount_pct"],
                    format_func=lambda m: {
                        "profit_margin_pct": "영업이익률 (%)",
                        "achievement_rate_pct": "목표 달성률 (%)",
                        "avg_discount_pct": "평균 할인율 (%)",
                    }[m],
                    horizontal=True,
                    key="heatmap_metric_overall",
                )
                st.plotly_chart(
                    _build_region_category_heatmap(
                        summary.get("by_region_category", []), metric=heatmap_metric
                    ),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )

    with tab2:
        # Closing-month scope sync inside Tab 2 (P0-3)
        tab2_sales_df = filtered_sales
        tab2_summary = summary
        if view_mode == "기준 마감월 선택" and selected_closing_month:
            scope_choice = st.radio(
                "리스크 진단 대상 기간",
                [f"선택 마감월 집중 ({selected_closing_month})", "전체 필터 기간"],
                horizontal=True,
                key="tab2_scope",
            )
            if scope_choice.startswith("선택 마감월"):
                tab2_sales_df = filtered_sales.loc[
                    filtered_sales["Year-Month"].astype(str) == selected_closing_month
                ].copy()
                t2_targets = (
                    filtered_targets.loc[
                        filtered_targets["Year-Month"].astype(str) == selected_closing_month
                    ].copy()
                    if filtered_targets is not None
                    else None
                )
                tab2_summary = analyze_sales(
                    tab2_sales_df, t2_targets, auto_generate_targets=False
                )

        t2_counts = tab2_summary["underperforming_segments"]["summary_counts"]
        st.markdown(
            "<div style='margin-bottom:10px;'>"
            "<span class='pill pill-miss'>목표 미달 (달성률 80% 미만)</span>"
            "<span class='pill pill-erosion'>할인 수익성 악화 (적자 또는 할인 20%↑ &amp; 이익률 5%↓)</span>"
            "<span class='pill pill-mom'>전월 대비 급락 (-15% 이하)</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.markdown(
            _render_kpi_card(
                "목표 미달 구간",
                f"{t2_counts['target_miss_count']}건",
                "달성률 80% 미만",
                "warn" if t2_counts["target_miss_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r2.markdown(
            _render_kpi_card(
                "할인 수익성 악화 구간",
                f"{t2_counts['margin_erosion_segment_count']}건",
                f"적자 품목 {t2_counts['margin_erosion_sub_category_count']}개",
                "danger" if t2_counts["margin_erosion_segment_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r3.markdown(
            _render_kpi_card(
                "전월 대비 급락 구간",
                f"{t2_counts['mom_drop_segment_count']}건",
                "전월 대비 -15% 이하",
                "warn" if t2_counts["mom_drop_segment_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r4.markdown(
            _render_kpi_card(
                "복합 위기 구간 (2중 이상)",
                f"{t2_counts['multi_flag_critical_count']}건",
                "즉시 개선 최우선",
                "danger" if t2_counts["multi_flag_critical_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )

        st.plotly_chart(
            _build_discount_profit_scatter(tab2_sales_df),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

        seg_choice = st.selectbox(
            "상세 저성과 구간 내역 조회",
            [
                "복합 위기 구간 (2개 이상 동시 해당)",
                "목표 미달 구간",
                "할인 수익성 악화 (월별 구간)",
                "할인 수익성 악화 (세부 품목별)",
                "전월 대비 급락 구간",
            ],
        )
        under = tab2_summary["underperforming_segments"]
        if seg_choice == "할인 수익성 악화 (세부 품목별)":
            table_df = _localize_underperformance_df(
                under["margin_erosion"]["by_sub_category"], mode="sub_category"
            )
        else:
            raw_map = {
                "복합 위기 구간 (2개 이상 동시 해당)": under["multi_flag_critical"],
                "목표 미달 구간": under["target_miss"],
                "할인 수익성 악화 (월별 구간)": under["margin_erosion"][
                    "by_region_category_month"
                ],
                "전월 대비 급락 구간": under["mom_drop"]["by_region_category_month"],
            }
            table_df = _localize_underperformance_df(
                raw_map[seg_choice], mode="segment"
            )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        # P2-4: Loss Driver Drilldown (State / Segment / Top 10 Loss Orders + CSV export)
        st.markdown("---")
        st.subheader("적자 원인 드릴다운 (주·고객군·최대 적자 주문 Top 10)")
        drilldown = build_loss_drilldown(tab2_sales_df, top_n=10)
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.caption("주(State)별 누적 손익 하위 Top 10")
            state_rows = [
                {
                    "권역": ko_region(r["region"]),
                    "주(State)": r["state"],
                    "매출액 ($)": f"${r['sales']:,.2f}",
                    "영업이익 ($)": f"${r['profit']:,.2f}",
                    "이익률 (%)": f"{r['profit_margin_pct']:.2f}%" if r["profit_margin_pct"] is not None else "산출 불가",
                    "평균 할인율": f"{r['avg_discount_pct']:.1f}%",
                }
                for r in drilldown["by_state_loss"]
            ]
            st.dataframe(pd.DataFrame(state_rows), use_container_width=True, hide_index=True)
        with d_col2:
            st.caption("고객군(Segment)별 손익 구조")
            seg_rows = [
                {
                    "고객군": r["segment"],
                    "매출액 ($)": f"${r['sales']:,.2f}",
                    "영업이익 ($)": f"${r['profit']:,.2f}",
                    "이익률 (%)": f"{r['profit_margin_pct']:.2f}%" if r["profit_margin_pct"] is not None else "산출 불가",
                    "평균 할인율": f"{r['avg_discount_pct']:.1f}%",
                    "주문 건수": r["order_count"],
                }
                for r in drilldown["by_segment"]
            ]
            st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)

        loss_orders_df = pd.DataFrame(
            [
                {
                    "주문번호": r["order_id"],
                    "주문일": r["order_date"],
                    "권역": ko_region(r["region"]),
                    "주(State)": r["state"],
                    "고객명": r["customer_name"],
                    "카테고리": ko_category(r["category"]),
                    "세부 품목": ko_sub_category(r["sub_category"]),
                    "매출액 ($)": r["sales"],
                    "할인율 (%)": r["discount_pct"],
                    "영업이익 ($)": r["profit"],
                }
                for r in drilldown["top_loss_orders"]
            ]
        )
        lo_hdr, lo_dl = st.columns([3.5, 1.5], vertical_alignment="center")
        lo_hdr.caption("영업이익 손실 상위 10개 주문")
        if not loss_orders_df.empty:
            all_loss_csv = tab2_sales_df.loc[tab2_sales_df["Profit"] < 0].sort_values(
                "Profit", ascending=True
            ).to_csv(index=False, encoding="utf-8-sig")
            lo_dl.download_button(
                "적자 주문 전체 CSV 다운로드",
                data=all_loss_csv,
                file_name="loss_orders_drilldown.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.dataframe(loss_orders_df, use_container_width=True, hide_index=True)

        # P3-1: Discount Cap What-If Profitability Simulator
        st.markdown("---")
        st.subheader("할인 상한 What-If 수익성 시뮬레이터 (실측 거래 기반)")
        sc1, sc2, sc3, sc4 = st.columns(4)
        cap_furn = sc1.slider("가구 할인 상한 (%)", 0, 30, 10, step=1, key="sim_cap_furn")
        cap_off = sc2.slider("사무용품 할인 상한 (%)", 0, 30, 15, step=1, key="sim_cap_off")
        cap_tech = sc3.slider("IT 기기 할인 상한 (%)", 0, 30, 15, step=1, key="sim_cap_tech")
        retention = sc4.slider("할인 축소 시 물량 유지율 (%)", 50, 100, 85, step=5, key="sim_retention")

        sim = simulate_discount_cap_impact(
            tab2_sales_df,
            category_caps_pct={
                "Furniture": float(cap_furn),
                "Office Supplies": float(cap_off),
                "Technology": float(cap_tech),
            },
            demand_retention=retention / 100.0,
        )
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.markdown(
            _render_kpi_card(
                "상한 초과 영향 주문",
                f"{sim['affected_orders']:,}건",
                f"거래 항목 {sim['affected_rows']:,}건",
                "warn" if sim["affected_rows"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        sm2.markdown(
            _render_kpi_card(
                "현재 vs 예상 영업이익",
                f"${sim['projected_profit']:,.0f}",
                f"현재 ${sim['current_profit']:,.0f}",
                "ok" if sim["estimated_profit_gain"] >= 0 else "danger",
            ),
            unsafe_allow_html=True,
        )
        sm3.markdown(
            _render_kpi_card(
                "추정 영업이익 개선액",
                f"+${sim['estimated_profit_gain']:,.0f}" if sim["estimated_profit_gain"] >= 0 else f"-${abs(sim['estimated_profit_gain']):,.0f}",
                "실측 마진 재계산",
                "ok" if sim["estimated_profit_gain"] > 0 else "warn",
            ),
            unsafe_allow_html=True,
        )
        sm4.markdown(
            _render_kpi_card(
                "영업이익률 개선",
                f"{sim['projected_margin_pct']:.2f}%" if sim["projected_margin_pct"] is not None else "산출 불가",
                f"기존 {sim['current_margin_pct']:.2f}%" if sim["current_margin_pct"] is not None else "-",
                "ok" if (sim["projected_margin_pct"] or 0) >= (sim["current_margin_pct"] or 0) else "warn",
            ),
            unsafe_allow_html=True,
        )

    with tab3:
        if admin_mode:
            engine_label = strategy_plan.engine_mode or ko_execution_mode(
                strategy_plan.execution_mode
            )
            is_live_ai = strategy_plan.execution_mode != "offline_rule_based"
            engine_pill = (
                f"<span class='pill pill-live'>⚡ {html.escape(engine_label)}</span>"
                if is_live_ai
                else f"<span class='pill pill-demo'>⚙️ {html.escape(engine_label)}</span>"
            )
            rag_label_map = {
                "nvidia_embed_rerank": "2단계 NVIDIA RAG (임베딩 + 리랭킹)",
                "nvidia_embed": "NVIDIA 임베딩 정책 검색",
                "keyword_tfidf": "사내 정책 키워드/TF-IDF 검색",
                "qdrant_nvidia_rerank": "Qdrant + 2단계 NVIDIA Hybrid GraphRAG",
                "qdrant_nvidia_embed": "Qdrant + NVIDIA 임베딩 검색",
                "qdrant_local_vector": "Qdrant 벡터 + 지식 그래프 검색",
            }
            rag_label = rag_label_map.get(strategy_plan.rag_mode, strategy_plan.rag_mode)
            vec_mode = getattr(strategy_plan, "vector_store_mode", None) or get_active_vector_store_mode()
            vec_badge = (
                "<span class='pill pill-ok'>🟣 Qdrant Cloud</span>"
                if vec_mode == "qdrant_cloud"
                else (
                    "<span class='pill pill-live'>🟣 Qdrant 벡터 연동</span>"
                    if vec_mode == "qdrant_memory"
                    else ""
                )
            )
            tech_pills = (
                f"{engine_pill}"
                f"<span class='pill pill-live'>📚 {html.escape(rag_label)}</span>{vec_badge}"
            )
            model_info = (
                f" · <strong>모델:</strong> <code>{html.escape(strategy_plan.model_name)}</code>"
                if strategy_plan.model_name
                else ""
            )
        else:
            tech_pills = "<span class='pill pill-live'>📚 사내 내규 · 문화 · 사례 아카이브 준수</span>"
            model_info = ""

        policy_ok_pill = (
            "<span class='pill pill-ok'>✓ 할인 상한 · 내규 준수</span>"
            if getattr(strategy_plan, "overall_policy_compliant", True)
            else "<span class='pill pill-miss'>사내 규정 확인 필요</span>"
        )
        if strategy_plan.overall_grounding_verified:
            st.markdown(
                f"<div class='status-strip' style='border-left-color:#059669;background:#ECFDF5;'>"
                f"{tech_pills}{policy_ok_pill}"
                f"<span class='pill pill-ok'>✓ 실적 수치 검증 완료 ({strategy_plan.verified_count}/{strategy_plan.total_strategies})</span> "
                f"모든 수치가 실제 집계 결과와 일치하며 사내 내규·성공사례를 기준으로 작성되었습니다.{model_info}"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='status-strip' style='border-left-color:#D97706;background:#FFFBEB;'>"
                f"{tech_pills}{policy_ok_pill}"
                f"<span class='pill pill-miss'>수치 근거 확인 ({strategy_plan.verified_count}/{strategy_plan.total_strategies})</span> "
                f"일부 전략의 수치 근거 재검증이 필요합니다.{model_info}"
                "</div>",
                unsafe_allow_html=True,
            )

        if admin_mode and strategy_plan.fallback_reason:
            st.caption(f"ℹ️ Live AI 폴백 안내: {strategy_plan.fallback_reason}")

        if st.session_state.get("strategy_filter_signature") != filter_sig:
            st.info(
                "조회 필터가 변경되었습니다. 현재 필터 구간에 맞춘 새 전략을 보려면 사이드바의 [영업 전략 재분석] 버튼을 눌러주세요."
            )

        diff_notes = st.session_state.get("policy_diff_notes") or []
        if diff_notes:
            st.success("📌 사내 정책 반영 변경 요약: " + " · ".join(diff_notes))

        st.markdown(
            f"<div class='strategy-cause'><strong>핵심 요약 진단:</strong> "
            f"{_highlight_numbers_html(localize_segment_text(strategy_plan.executive_diagnosis))}</div>",
            unsafe_allow_html=True,
        )

        issue_pill_map = {
            "Target Miss": "pill-miss",
            "Margin Erosion": "pill-erosion",
            "MoM Drop": "pill-mom",
        }
        for item in strategy_plan.strategies:
            issue_cls = issue_pill_map.get(item.issue_type, "pill-miss")
            issue_label = ko_issue_type(item.issue_type)
            target_label = localize_segment_text(item.target_segment)
            verified_pill = (
                "<span class='pill pill-ok'>수치 근거 검증 완료</span>"
                if item.grounding_verified
                else "<span class='pill pill-erosion'>수치 미검증</span>"
            )
            actions_html = "".join(
                f"<li>{html.escape(localize_segment_text(act))}</li>"
                for act in item.action_plan.actions
            )
            cause_html = _highlight_numbers_html(localize_segment_text(item.root_cause))
            owner_ko = html.escape(localize_segment_text(item.action_plan.owner))
            impact_summary = html.escape(item.action_plan.expected_impact_summary)
            policy_badges_html = "".join(
                f"<span class='pill pill-live' style='margin-top:6px;'>근거 정책: {html.escape(ref)}</span>"
                for ref in (item.policy_references or [])
            )
            combined_details = [
                *(item.grounding_details or []),
                *(getattr(item, "policy_compliance_notes", None) or []),
            ]
            details_lines = "<br/>".join(html.escape(d) for d in combined_details)
            details_html = (
                f"<details style='margin-top:6px;font-size:0.78rem;color:#475569;'>"
                f"<summary style='cursor:pointer;font-weight:600;'>수치 · 사내 규정 검증 상세 보기</summary>"
                f"<div style='padding:4px 8px;background:#F8FAFC;border-radius:6px;margin-top:4px;'>{details_lines}</div>"
                "</details>"
                if details_lines
                else ""
            )

            st.markdown(
                f"""
                <div class="strategy-card">
                  <div class="strategy-head">
                    <div>
                      <span class="pill {issue_cls}">{html.escape(issue_label)}</span>
                      <span class="strategy-title">{item.priority}순위 · {html.escape(target_label)}</span>
                    </div>
                    <div>{verified_pill}</div>
                  </div>
                  <div class="strategy-cause">
                    <strong>① 데이터 기반 AI 진단 (핵심 원인):</strong> {cause_html}
                  </div>
                  <div style="font-size:0.89rem;color:#1E293B;">
                    <strong>권장 실행 과제:</strong>
                    <ul style="margin:6px 0 4px 18px;padding:0;">{actions_html}</ul>
                  </div>
                  <div class="strategy-impact">
                    <strong>기대 효과:</strong> 매출액 <strong>+${item.action_plan.expected_sales_recovery:,.2f}</strong> ·
                    영업이익 <strong>+${item.action_plan.expected_profit_recovery:,.2f}</strong>
                    (권장 할인 상한 {item.action_plan.recommended_discount_cap_pct:.1f}% · 담당: {owner_ko})<br/>
                    <span style="color:#334155;">{impact_summary}</span>
                  </div>
                  {f"<div style='margin-top:8px;font-size:0.82rem;color:#334155;'><strong>② 사내 조직문화·정책 반영 근거:</strong> {policy_badges_html}</div>" if policy_badges_html else ""}
                  {details_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab4:
        st.subheader("임원 보고서 미리보기")
        if report_html:
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                if report_pdf_bytes:
                    st.download_button(
                        label="임원 보고서 PDF 다운로드 (executive_sales_report.pdf)",
                        data=report_pdf_bytes,
                        file_name="executive_sales_report.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                        key="tab4_pdf_dl",
                    )
            with dl_col2:
                st.download_button(
                    label="HTML 보고서 다운로드 (executive_sales_report.html)",
                    data=report_html,
                    file_name="executive_sales_report.html",
                    mime="text/html",
                    use_container_width=True,
                    key="tab4_html_dl",
                )
            components.html(report_html, height=900, scrolling=True)
        else:
            st.info("사이드바의 '임원 보고서 재생성' 버튼을 눌러 보고서를 생성하세요.")

    if chat_col is not None:
        with chat_col:
            _render_sales_chatbot_panel(
                summary=summary,
                graph_data=graph_data,
                extra_policy_docs=extra_policy_docs,
                force_offline=force_offline,
                admin_mode=admin_mode,
                key_prefix="dash",
            )

    if tab_admin is not None:
        with tab_admin:
            is_neo4j_live = graph_data.get("graph_mode") == "neo4j_live"
            graph_badge = (
                "<span class='pill pill-live'>🟢 Neo4j AuraDB (Live GraphRAG)</span>"
                if is_neo4j_live
                else "<span class='pill pill-demo'>🧠 인메모리 지식 그래프 (Neo4j 폴백 모드)</span>"
            )
            vec_mode_tab5 = get_active_vector_store_mode()
            qdrant_badge = (
                "<span class='pill pill-live'>🟣 Qdrant Cloud</span>"
                if vec_mode_tab5 == "qdrant_cloud"
                else (
                    "<span class='pill pill-live'>🟣 Qdrant In-Memory (Hybrid)</span>"
                    if vec_mode_tab5 == "qdrant_memory"
                    else "<span class='pill pill-demo'>⚙️ 로컬 벡터 폴백</span>"
                )
            )
            st.markdown(
                f"<div class='status-strip'>"
                f"{graph_badge}{qdrant_badge}"
                f"<span class='pill pill-ok'>노드 {graph_data.get('node_count', 0)}개 · 관계 {graph_data.get('edge_count', 0)}개</span> "
                f"다중 홉 적자 원인(권역→주→품목) · 정책 우선순위(OVERRIDES) · 실측 공동구매 번들(CO_PURCHASED_WITH)을 분석합니다."
                "</div>",
                unsafe_allow_html=True,
            )
            if graph_data.get("neo4j_note"):
                st.caption(f"ℹ️ Neo4j 상태: {graph_data['neo4j_note']}")
            elif not graph_data.get("neo4j_configured"):
                with st.expander("Neo4j AuraDB Free 실시간 DB 연동 가이드 (선택)", expanded=False):
                    st.markdown(
                        "1. [Neo4j AuraDB Free](https://console.neo4j.io/)에서 무료 인스턴스 생성\n"
                        "2. `.env` 또는 Streamlit Cloud **Secrets**에 아래 3개 키 등록:\n"
                        "   ```toml\n"
                        '   NEO4J_URI = "neo4j+s://xxxxxxxx.databases.neo4j.io"\n'
                        '   NEO4J_USERNAME = "neo4j"\n'
                        '   NEO4J_PASSWORD = "your-password"\n'
                        "   ```\n"
                        "3. 사이드바의 **Neo4j AuraDB 그래프 동기화** 버튼을 누르면 실측 거래·정책 그래프가 즉시 적재됩니다."
                    )

            st.plotly_chart(
                build_plotly_knowledge_graph(graph_data),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

            g_col1, g_col2 = st.columns(2)
            with g_col1:
                st.subheader("정책 거버넌스 & 우선순위 (OVERRIDES)")
                gov_rules = graph_data.get("policy_governance", {}).get("rules", [])
                gov_df = pd.DataFrame(
                    [
                        {
                            "카테고리": r["category_ko"],
                            "기본 상한": f"{r['base_cap_pct']:.0f}% ({r['base_doc']})",
                            "최종 유효 상한": f"{r['effective_cap_pct']:.0f}% ({r['effective_doc']})",
                            "우선적용 여부": "✅ OVERRIDES 적용" if r["overridden"] else "기본 규정",
                        }
                        for r in gov_rules
                    ]
                )
                st.dataframe(gov_df, use_container_width=True, hide_index=True)

            with g_col2:
                st.subheader("실측 기반 공동구매 번들 추천 (CO_PURCHASED_WITH)")
                bundles = graph_data.get("bundle_recommendations", [])
                if bundles:
                    bundle_df = pd.DataFrame(
                        [
                            {
                                "적자 품목": b["loss_sub_category_ko"],
                                "흑자 번들 파트너": b["partner_sub_category_ko"],
                                "동반 주문 건수": b["co_orders"],
                                "파트너 누적 이익": f"+${b['partner_total_profit']:,.2f}",
                                "주문당 평균 이익": f"+${b['partner_avg_profit']:,.2f}",
                            }
                            for b in bundles
                        ]
                    )
                    st.dataframe(bundle_df, use_container_width=True, hide_index=True)
                else:
                    st.info("현재 필터 구간에서 공동구매 흑자 번들 조합이 탐지되지 않았습니다.")

            st.subheader("다중 홉 적자 원인 경로 (권역 → 주(State) → 세부 품목)")
            rc_paths = graph_data.get("root_cause_paths", [])
            if rc_paths:
                rc_df = pd.DataFrame(
                    [
                        {
                            "권역": p["region_ko"],
                            "주(State)": p["state"],
                            "카테고리": p["category_ko"],
                            "적자 세부 품목": p["sub_category_ko"],
                            "매출액 ($)": f"${p['sales']:,.2f}",
                            "영업이익 ($)": f"-${abs(p['profit']):,.2f}" if p["profit"] < 0 else f"${p['profit']:,.2f}",
                            "평균 할인율": f"{p['avg_discount_pct']:.1f}%",
                            "주문 건수": p["order_count"],
                        }
                        for p in rc_paths
                    ]
                )
                st.dataframe(rc_df, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("🔍 하이브리드 GraphRAG 탐색기 (Qdrant → entity_ids → Neo4j)")
            st.caption(
                "질문을 입력하면 rapidfuzz로 한/영 엔티티를 정규화하고, Qdrant에서 사내 규정(.md/.pdf)을 검색한 뒤 "
                "payload의 entity_ids로 Neo4j/지식 그래프의 1-Hop 관계(적자 경로·할인 상한·번들)를 즉시 확장합니다."
            )
            hq_col1, hq_col2 = st.columns([4.2, 1.0], vertical_alignment="bottom")
            hybrid_query = hq_col1.text_input(
                "검색 질의 (한글/영문/약어 모두 지원)",
                value="중부 테이블류 할인 상한 및 가구 번들 전략",
                key="tab5_hybrid_query",
            )
            run_hybrid_btn = hq_col2.button(
                "하이브리드 검색", type="primary", use_container_width=True, key="tab5_hybrid_btn"
            )
            if hybrid_query.strip() and (
                run_hybrid_btn or "tab5_last_hybrid_res" not in st.session_state
            ):
                st.session_state["tab5_last_hybrid_res"] = hybrid_search_policy_and_graph(
                    query=hybrid_query.strip(),
                    kb_dir=DEFAULT_KB_DIR,
                    extra_docs=extra_policy_docs,
                    graph_data=graph_data,
                    top_k=3,
                    offline=force_offline,
                    use_neo4j=True,
                )

            hybrid_res = st.session_state.get("tab5_last_hybrid_res")
            if hybrid_res:
                entity_tags = hybrid_res.get("matched_entity_ids") or []
                if entity_tags:
                    badges_str = "".join(
                        f"<span class='pill pill-live'>{html.escape(eid)}</span>"
                        for eid in entity_tags
                    )
                    st.markdown(
                        f"<div style='margin:6px 0 10px 0;'><strong>rapidfuzz 정규화 엔티티:</strong> {badges_str} "
                        f"<span class='pill pill-ok'>벡터: {html.escape(str(hybrid_res.get('vector_mode')))}</span>"
                        f"<span class='pill pill-ok'>그래프: {html.escape(str(hybrid_res.get('graph_expansion_mode')))}</span></div>",
                        unsafe_allow_html=True,
                    )

                hr_c1, hr_c2 = st.columns(2)
                with hr_c1:
                    st.caption("1) Qdrant 유사 정책 청크 Top 3")
                    for ch in hybrid_res.get("chunks") or []:
                        cite = format_policy_citation(ch)
                        e_str = ", ".join(ch.entity_ids) if ch.entity_ids else "공통 지침"
                        st.markdown(
                            f"<div class='strategy-card' style='padding:12px 14px;margin-bottom:8px;'>"
                            f"<div style='font-weight:700;color:#0F2744;margin-bottom:4px;'>📄 {html.escape(cite)} "
                            f"<span style='font-weight:500;color:#64748B;font-size:0.78rem;'>(score {ch.score})</span></div>"
                            f"<div style='font-size:0.83rem;color:#334155;margin-bottom:6px;'>{html.escape(ch.text[:220])}...</div>"
                            f"<div style='font-size:0.76rem;color:#1D4ED8;'><strong>entity_ids:</strong> {html.escape(e_str)}</div>"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                with hr_c2:
                    st.caption("2) entity_ids 기반 Neo4j/지식 그래프 1-Hop 확장 결과")
                    g_facts = hybrid_res.get("graph_facts") or []
                    if g_facts:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "출발 노드": f["source"],
                                        "관계": f["relation"],
                                        "연결 노드": f["target"],
                                        "근거 상세": f["detail"],
                                    }
                                    for f in g_facts
                                ]
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("연결된 엔티티 관계가 없습니다.")


if __name__ == "__main__":
    main()
