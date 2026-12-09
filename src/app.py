"""M4-2: Executive Sales Performance & Strategy Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import html
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure project root is importable when launched via `streamlit run src/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import StrategyPlan, generate_strategy_plan
from src.analytics import analyze_sales
from src.ingestion import (
    MissingRequiredColumnsError,
    ingest_data,
    load_and_validate_sales,
    load_and_validate_targets,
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
from src.report_generator import generate_executive_report, generate_pdf_report

DEFAULT_SALES_PATH = PROJECT_ROOT / "data" / "Sample - Superstore.csv"
DEFAULT_TARGETS_PATH = PROJECT_ROOT / "data" / "monthly_targets.csv"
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
          .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 2rem !important;
            max-width: 1380px;
          }
          .exec-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F2744;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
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


def _build_monthly_trend_chart(monthly_trend: list[dict[str, Any]]) -> go.Figure:
    """Create clean Plotly dual-axis Sales vs Target + Profit Margin % chart."""
    df = pd.DataFrame(monthly_trend)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.update_layout(
            title="월별 매출액 대비 목표 매출 추이 (표시할 데이터 없음)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        return fig

    fig.add_trace(
        go.Bar(
            x=df["year_month"],
            y=df["sales"],
            name="실제 매출액 ($)",
            marker_color="#2563EB",
            opacity=0.86,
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
    fig.update_layout(
        title=dict(text="월별 매출액 · 목표 매출 및 영업이익률 추이", font=dict(size=15)),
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


def main() -> None:
    """Run the Streamlit executive dashboard application."""
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="AI 영업성과 분석 에이전트",
        page_icon="📊",
        layout="wide",
    )
    _inject_custom_css()

    # Load base data safely before rendering header & sidebar
    with st.sidebar:
        st.header("데이터 및 분석 설정")
        sales_df: pd.DataFrame | None = None
        targets_df: pd.DataFrame | None = None
        validation_report: dict[str, Any] = {}

        with st.expander("다른 영업 데이터 파일 업로드하기", expanded=False):
            uploaded_sales = st.file_uploader(
                "매출 데이터 CSV (미선택 시 기본 데이터 자동 분석)", type=["csv"]
            )
            uploaded_targets = st.file_uploader(
                "월간 목표 매출 CSV (선택)", type=["csv"]
            )

        if uploaded_sales is not None:
            s_df, s_rep, s_err = load_uploaded_csv_safely(
                uploaded_sales.getvalue(), uploaded_sales.name, kind="sales"
            )
            if s_err:
                st.error(s_err)
                st.info("기본 영업 데이터로 안전하게 대체 분석합니다.")
            else:
                sales_df = s_df
                validation_report = s_rep or {}

        if uploaded_targets is not None:
            t_df, t_rep, t_err = load_uploaded_csv_safely(
                uploaded_targets.getvalue(), uploaded_targets.name, kind="targets"
            )
            if t_err:
                st.error(t_err)
            else:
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
            default_targets = (
                DEFAULT_TARGETS_PATH if DEFAULT_TARGETS_PATH.exists() else None
            )
            sales_df, fallback_targets, default_report = ingest_data(
                sales_path=DEFAULT_SALES_PATH, targets_path=default_targets
            )
            if targets_df is None:
                targets_df = fallback_targets
            validation_report = default_report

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

        f_head, f_btn = st.columns([2, 1])
        f_head.subheader("조회 필터")
        f_btn.button("필터 초기화", on_click=_reset_filters, use_container_width=True)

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
        st.subheader("AI 전략 · 보고서 실행")
        has_api_key = bool(
            os.getenv("ANTHROPIC_API_KEY") or os.getenv("GEMINI_API_KEY")
        )
        force_offline = st.checkbox(
            "규칙 기반 오프라인 모드 사용",
            value=not has_api_key,
            help="외부 API 키가 없는 환경에서는 자동으로 오프라인 규칙 기반 분석이 실행됩니다.",
        )
        run_strategy_btn = st.button("AI 전략 재분석", use_container_width=True)
        run_report_btn = st.button("임원 보고서 재생성", use_container_width=True)

    summary = analyze_sales(
        filtered_sales, filtered_targets, validation_report=validation_report
    )

    # Initialize or refresh M3 StrategyPlan & M4 HTML/PDF
    if "strategy_plan" not in st.session_state:
        if DEFAULT_STRATEGY_PATH.exists() and not run_strategy_btn:
            try:
                st.session_state["strategy_plan"] = StrategyPlan.model_validate_json(
                    DEFAULT_STRATEGY_PATH.read_text(encoding="utf-8")
                )
            except Exception:
                st.session_state["strategy_plan"] = generate_strategy_plan(
                    summary=summary,
                    output_path=DEFAULT_STRATEGY_PATH,
                    offline=force_offline,
                )
        else:
            st.session_state["strategy_plan"] = generate_strategy_plan(
                summary=summary,
                output_path=DEFAULT_STRATEGY_PATH,
                offline=force_offline,
            )

    if run_strategy_btn:
        st.session_state["strategy_plan"] = generate_strategy_plan(
            summary=summary,
            output_path=DEFAULT_STRATEGY_PATH,
            offline=force_offline,
        )
        st.sidebar.success("AI 전략 재분석 및 수치 검증을 완료했습니다.")

    strategy_plan: StrategyPlan = st.session_state["strategy_plan"]

    if run_report_btn or "report_html" not in st.session_state:
        html_content = generate_executive_report(
            summary=summary,
            strategy_plan=strategy_plan,
            output_path=DEFAULT_REPORT_PATH,
        )
        st.session_state["report_html"] = html_content
        pdf_out = generate_pdf_report(
            html_path=DEFAULT_REPORT_PATH,
            pdf_path=DEFAULT_PDF_PATH,
        )
        st.session_state["report_pdf_bytes"] = pdf_out.read_bytes()
        if run_report_btn:
            st.sidebar.success("임원 보고서 HTML 및 PDF를 재생성했습니다.")
    elif "report_pdf_bytes" not in st.session_state:
        if DEFAULT_PDF_PATH.exists():
            st.session_state["report_pdf_bytes"] = DEFAULT_PDF_PATH.read_bytes()
        elif DEFAULT_REPORT_PATH.exists():
            pdf_out = generate_pdf_report(
                html_path=DEFAULT_REPORT_PATH,
                pdf_path=DEFAULT_PDF_PATH,
            )
            st.session_state["report_pdf_bytes"] = pdf_out.read_bytes()

    report_html: str = st.session_state.get("report_html", "")
    report_pdf_bytes: bytes | None = st.session_state.get("report_pdf_bytes")

    # Single-row Executive Header with fixed 1-click PDF & HTML Download buttons
    hdr_left, hdr_pdf, hdr_html = st.columns([5, 1.6, 1.4])
    with hdr_left:
        st.markdown(
            "<div class='exec-title'>📊 AI 영업성과 분석 에이전트</div>"
            "<div class='exec-subtitle'>데이터 정합성 검증 · 3중 저성과 탐지 · 수치 근거 검증 기반 실행 과제 도출</div>",
            unsafe_allow_html=True,
        )
    with hdr_pdf:
        if report_pdf_bytes:
            st.download_button(
                label="임원 보고서 PDF 다운로드",
                data=report_pdf_bytes,
                file_name="executive_sales_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
                key="hdr_pdf_dl",
            )
    with hdr_html:
        if report_html:
            st.download_button(
                label="HTML 다운로드",
                data=report_html,
                file_name="executive_sales_report.html",
                mime="text/html",
                use_container_width=True,
                key="hdr_html_dl",
            )

    # Compact Automation Status Strip + Refresh button
    pipeline_status = load_pipeline_status(DEFAULT_STATUS_PATH)
    st_col, ref_col = st.columns([5.2, 1.3])
    with st_col:
        if pipeline_status:
            status_state = pipeline_status.get("status", "unknown")
            last_run = str(pipeline_status.get("last_run_at", "기록 없음"))[:19].replace(
                "T", " "
            )
            src_file = pipeline_status.get("source_file", "기본 파일")
            elapsed = pipeline_status.get("elapsed_sec", "-")
            state_ko = "정상 완료" if status_state == "success" else "실행 실패"
            cls_extra = "" if status_state == "success" else " fail"
            st.markdown(
                f"<div class='status-strip{cls_extra}'>"
                f"<strong>최근 자동화 실행 시각:</strong> {html.escape(last_run)} (UTC) · "
                f"<strong>처리 파일명:</strong> {html.escape(str(src_file))} · "
                f"<strong>소요 시간:</strong> {html.escape(str(elapsed))}초 · "
                f"<strong>상태:</strong> {state_ko}"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='status-strip'>자동화 폴더 감시 실행 이력이 아직 없습니다. "
                "<code>inbox/</code>에 CSV 파일을 넣으면 자동 분석됩니다.</div>",
                unsafe_allow_html=True,
            )
    with ref_col:
        if st.button("최신 결과 새로고침", use_container_width=True):
            for cache_key in ("strategy_plan", "report_html", "report_pdf_bytes"):
                st.session_state.pop(cache_key, None)
            st.rerun()

    # Main 4 Tabs (100% Korean)
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. 경영진 요약",
            "2. 저성과·할인 리스크 진단",
            "3. AI 영업 전략 & 실행 과제",
            "4. 임원 보고서 미리보기",
        ]
    )

    kpi = summary["overall_kpi"]
    counts = summary["underperforming_segments"]["summary_counts"]
    total_alerts = (
        counts["target_miss_count"]
        + counts["margin_erosion_segment_count"]
        + counts["mom_drop_segment_count"]
    )

    with tab1:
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
                    f"목표 ${kpi['total_target_sales']:,.0f}"
                    if kpi.get("total_target_sales") is not None
                    else ""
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
                sub_text=f"목표 미달 구간 {counts['target_miss_count']}건",
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            _render_kpi_card(
                label="총 영업이익 · 영업이익률",
                value=f"${kpi['total_profit']:,.2f}",
                badge_text=f"이익률 {margin:.2f}%" if margin is not None else "산출 불가",
                badge_tone=margin_tone,
                sub_text=f"평균 할인율 {kpi['avg_discount_pct']:.2f}%",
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
            )
            st.plotly_chart(
                _build_region_category_heatmap(
                    summary.get("by_region_category", []), metric=heatmap_metric
                ),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with tab2:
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
                f"{counts['target_miss_count']}건",
                "달성률 80% 미만",
                "warn" if counts["target_miss_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r2.markdown(
            _render_kpi_card(
                "할인 수익성 악화 구간",
                f"{counts['margin_erosion_segment_count']}건",
                f"적자 품목 {counts['margin_erosion_sub_category_count']}개",
                "danger" if counts["margin_erosion_segment_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r3.markdown(
            _render_kpi_card(
                "전월 대비 급락 구간",
                f"{counts['mom_drop_segment_count']}건",
                "전월 대비 -15% 이하",
                "warn" if counts["mom_drop_segment_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )
        r4.markdown(
            _render_kpi_card(
                "복합 위기 구간 (2중 이상)",
                f"{counts['multi_flag_critical_count']}건",
                "즉시 개선 최우선",
                "danger" if counts["multi_flag_critical_count"] > 0 else "ok",
            ),
            unsafe_allow_html=True,
        )

        st.plotly_chart(
            _build_discount_profit_scatter(filtered_sales),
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
        under = summary["underperforming_segments"]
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

    with tab3:
        mode_ko = ko_execution_mode(strategy_plan.execution_mode)
        if strategy_plan.overall_grounding_verified:
            st.markdown(
                f"<div class='status-strip' style='border-left-color:#059669;background:#ECFDF5;'>"
                f"<span class='pill pill-ok'>수치 근거 검증 완료 ({strategy_plan.verified_count}/{strategy_plan.total_strategies})</span> "
                f"<strong>분석 방식:</strong> {html.escape(mode_ko)} · 모든 수치가 파이썬 정밀 집계 결과와 일치합니다."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                f"일부 전략의 수치 근거 검증이 필요합니다 ({strategy_plan.verified_count}/{strategy_plan.total_strategies})."
            )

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
                    <strong>핵심 원인:</strong> {cause_html}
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


if __name__ == "__main__":
    main()
