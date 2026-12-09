"""M4-2: Interactive Sales Performance & Strategy Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
import os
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
from src.report_generator import generate_executive_report, generate_pdf_report

DEFAULT_SALES_PATH = PROJECT_ROOT / "data" / "Sample - Superstore.csv"
DEFAULT_TARGETS_PATH = PROJECT_ROOT / "data" / "monthly_targets.csv"
DEFAULT_STRATEGY_PATH = PROJECT_ROOT / "outputs" / "strategy_plan.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "executive_sales_report.html"
DEFAULT_PDF_PATH = PROJECT_ROOT / "outputs" / "executive_sales_report.pdf"
DEFAULT_STATUS_PATH = PROJECT_ROOT / "outputs" / "pipeline_status.json"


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


def _build_monthly_trend_chart(monthly_trend: list[dict[str, Any]]) -> go.Figure:
    """Create Plotly dual-axis Sales vs Target + Profit Margin % chart."""
    df = pd.DataFrame(monthly_trend)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.update_layout(title="월별 매출 vs 목표 추이 (표시할 데이터 없음)")
        return fig

    fig.add_trace(
        go.Bar(
            x=df["year_month"],
            y=df["sales"],
            name="실제 매출 (Sales $)",
            marker_color="#1d4ed8",
            opacity=0.85,
        ),
        secondary_y=False,
    )
    if "target_sales" in df.columns and df["target_sales"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["year_month"],
                y=df["target_sales"],
                name="목표 매출 (Target $)",
                mode="lines+markers",
                line=dict(color="#f59e0b", width=2.5, dash="dot"),
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=df["year_month"],
            y=df["profit_margin_pct"],
            name="이익률 (Profit Margin %)",
            mode="lines+markers",
            line=dict(color="#10b981", width=2),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="월별 매출 vs 목표 추이 및 이익률 (%)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
        height=400,
    )
    fig.update_yaxes(title_text="금액 (USD)", secondary_y=False)
    fig.update_yaxes(title_text="이익률 (%)", secondary_y=True)
    return fig


def _build_region_category_heatmap(
    by_region_category: list[dict[str, Any]], metric: str = "profit_margin_pct"
) -> go.Figure:
    """Build Region x Category performance heatmap."""
    df = pd.DataFrame(by_region_category)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="지역 × 카테고리 성과 히트맵 (데이터 없음)")
        return fig

    pivot = df.pivot(index="region", columns="category", values=metric)
    label_map = {
        "profit_margin_pct": "이익률 (%)",
        "achievement_rate_pct": "목표 달성률 (%)",
        "avg_discount_pct": "평균 할인율 (%)",
    }
    title_label = label_map.get(metric, metric)
    colorscale = "RdYlGn_r" if metric == "avg_discount_pct" else "RdYlGn"

    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=colorscale,
        labels=dict(x="카테고리 (Category)", y="권역 (Region)", color=title_label),
        title=f"지역 × 카테고리 {title_label} 히트맵",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=55, b=20), height=400)
    return fig


def _build_discount_profit_scatter(sales_df: pd.DataFrame) -> go.Figure:
    """Plot Discount % vs Profit $ highlighting Phantom Revenue (Discount >= 20%, Profit < 0)."""
    if sales_df.empty:
        fig = go.Figure()
        fig.update_layout(title="할인율 vs 이익 산점도 (데이터 없음)")
        return fig

    plot_df = sales_df.copy()
    plot_df["Discount_Pct"] = plot_df["Discount"] * 100.0
    plot_df["Risk_Zone"] = plot_df.apply(
        lambda r: (
            "허수 매출 위험 (할인>=20% & 적자)"
            if (r["Discount_Pct"] >= 20.0 and r["Profit"] < 0)
            else ("고할인 흑자 (할인>=20%)" if r["Discount_Pct"] >= 20.0 else "정상 구간")
        ),
        axis=1,
    )

    fig = px.scatter(
        plot_df,
        x="Discount_Pct",
        y="Profit",
        color="Risk_Zone",
        size="Sales",
        hover_data=["Order ID", "Region", "Category", "Sub-Category", "Sales"],
        color_discrete_map={
            "허수 매출 위험 (할인>=20% & 적자)": "#dc2626",
            "고할인 흑자 (할인>=20%)": "#f59e0b",
            "정상 구간": "#2563eb",
        },
        title="주문별 할인율(Discount %) vs 영업이익(Profit $) — 허수 매출 구간 진단",
        labels={"Discount_Pct": "할인율 (%)", "Profit": "영업이익 (USD)"},
    )
    min_profit = float(min(plot_df["Profit"].min(), -100.0))
    fig.add_shape(
        type="rect",
        x0=20,
        x1=max(85, float(plot_df["Discount_Pct"].max()) + 5),
        y0=min_profit * 1.05,
        y1=0,
        fillcolor="rgba(220, 38, 38, 0.08)",
        line=dict(color="rgba(220, 38, 38, 0.45)", dash="dash"),
    )
    fig.add_vline(x=20, line_dash="dash", line_color="#b91c1c")
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.add_annotation(
        x=50,
        y=min_profit * 0.85,
        text="⚠️ 허수 매출 구간 (Discount ≥ 20% & Profit < 0)",
        showarrow=False,
        font=dict(color="#b91c1c", size=12),
    )
    fig.update_layout(height=450, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def main() -> None:
    """Run the Streamlit dashboard application."""
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="AI 영업성과 분석 에이전트",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 AI 영업성과 분석 & 전략 에이전트 대시보드")
    st.caption(
        "M1(데이터 검증) → M2(3중 저성과 탐지) → M3(Zero-Hallucination 전략) → M4(임원 보고서)"
    )

    # Top automation status banner & refresh button
    pipeline_status = load_pipeline_status(DEFAULT_STATUS_PATH)
    banner_col, refresh_col = st.columns([4, 1])
    with banner_col:
        if pipeline_status:
            status_state = pipeline_status.get("status", "unknown")
            last_run = pipeline_status.get("last_run_at", "N/A")
            src_file = pipeline_status.get("source_file", "N/A")
            elapsed = pipeline_status.get("elapsed_sec", "N/A")
            banner_msg = (
                f"최근 자동화 실행 시각: `{last_run}` · 처리 파일명: `{src_file}` · "
                f"소요 시간: `{elapsed}s` · 상태: `{status_state}`"
            )
            if status_state == "success":
                st.success(f"🤖 {banner_msg}")
            else:
                err_msg = pipeline_status.get("error") or "오류 상세 없음"
                st.error(f"⚠️ {banner_msg} (사유: {err_msg})")
        else:
            st.info(
                "🤖 아직 자동화 파이프라인(`inbox/` 또는 `src/pipeline.py`) 실행 이력이 없습니다."
            )
    with refresh_col:
        if st.button("🔄 최신 자동 실행 결과 새로고침", use_container_width=True):
            for cache_key in ("strategy_plan", "report_html", "report_pdf_bytes"):
                st.session_state.pop(cache_key, None)
            st.rerun()

    # Sidebar: Data Loading & Uploads
    with st.sidebar:
        st.header("1. 데이터 소스 & 검증 (M1)")
        uploaded_sales = st.file_uploader(
            "매출 CSV 업로드 (미업로드 시 기본 Superstore 사용)", type=["csv"]
        )
        uploaded_targets = st.file_uploader(
            "목표 CSV 업로드 (선택)", type=["csv"]
        )

        sales_df: pd.DataFrame | None = None
        targets_df: pd.DataFrame | None = None
        validation_report: dict[str, Any] = {}

        if uploaded_sales is not None:
            s_df, s_rep, s_err = load_uploaded_csv_safely(
                uploaded_sales.getvalue(), uploaded_sales.name, kind="sales"
            )
            if s_err:
                st.error(s_err)
                st.info("기본 Superstore 데이터로 안전하게 대체 로드합니다.")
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

        with st.expander("M1 검증 리포트 보기", expanded=False):
            st.write(
                f"- 전체 행: **{validation_report.get('total_rows', len(sales_df)):,}**\n"
                f"- 유효 행: **{validation_report.get('valid_rows', len(sales_df)):,}**\n"
                f"- 제거 행: **{validation_report.get('dropped_rows', 0):,}**"
            )
            for warn in validation_report.get("warnings", []):
                st.warning(warn)

        st.header("2. 분석 필터")
        all_years = sorted(sales_df["Year-Month"].str.slice(0, 4).unique().tolist())
        all_months = sorted(sales_df["Year-Month"].str.slice(5, 7).unique().tolist())
        all_regions = sorted(sales_df["Region"].unique().tolist())
        all_categories = sorted(sales_df["Category"].unique().tolist())

        sel_years = st.multiselect("연도 (Year)", all_years, default=all_years)
        sel_months = st.multiselect("월 (Month)", all_months, default=all_months)
        sel_regions = st.multiselect("지역 (Region)", all_regions, default=all_regions)
        sel_categories = st.multiselect(
            "카테고리 (Category)", all_categories, default=all_categories
        )

        st.header("3. AI 전략 & 보고서 실행")
        has_api_key = bool(
            os.getenv("ANTHROPIC_API_KEY") or os.getenv("GEMINI_API_KEY")
        )
        force_offline = st.checkbox(
            "오프라인 규칙 기반 모드 강제 (--offline)",
            value=not has_api_key,
            help="API 키가 없을 때는 자동으로 오프라인 모드가 작동합니다.",
        )
        run_strategy_btn = st.button("🤖 AI 전략 재분석", use_container_width=True)
        run_report_btn = st.button(
            "📄 임원 보고서 생성 및 HTML 다운로드 준비", use_container_width=True
        )

    # Apply filters and run M2 analytics
    filtered_sales, filtered_targets = filter_sales_and_targets(
        sales_df, targets_df, sel_years, sel_months, sel_regions, sel_categories
    )
    summary = analyze_sales(
        filtered_sales, filtered_targets, validation_report=validation_report
    )

    # Initialize or refresh M3 StrategyPlan in session_state
    if "strategy_plan" not in st.session_state:
        if DEFAULT_STRATEGY_PATH.exists() and not run_strategy_btn:
            try:
                st.session_state["strategy_plan"] = StrategyPlan.model_validate_json(
                    DEFAULT_STRATEGY_PATH.read_text(encoding="utf-8")
                )
            except Exception:
                st.session_state["strategy_plan"] = generate_strategy_plan(
                    summary=summary, output_path=DEFAULT_STRATEGY_PATH, offline=force_offline
                )
        else:
            st.session_state["strategy_plan"] = generate_strategy_plan(
                summary=summary, output_path=DEFAULT_STRATEGY_PATH, offline=force_offline
            )

    if run_strategy_btn:
        st.session_state["strategy_plan"] = generate_strategy_plan(
            summary=summary,
            output_path=DEFAULT_STRATEGY_PATH,
            offline=force_offline,
        )
        st.sidebar.success("AI 전략 재분석 및 Grounding 검증이 완료되었습니다.")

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
            st.sidebar.success("임원 보고서 HTML 및 PDF 생성이 완료되었습니다.")
    elif "report_pdf_bytes" not in st.session_state:
        if DEFAULT_PDF_PATH.exists():
            st.session_state["report_pdf_bytes"] = DEFAULT_PDF_PATH.read_bytes()
        elif DEFAULT_REPORT_PATH.exists():
            pdf_out = generate_pdf_report(
                html_path=DEFAULT_REPORT_PATH,
                pdf_path=DEFAULT_PDF_PATH,
            )
            st.session_state["report_pdf_bytes"] = pdf_out.read_bytes()

    if st.session_state.get("report_html"):
        st.sidebar.download_button(
            label="⬇️ executive_sales_report.html 다운로드",
            data=st.session_state["report_html"],
            file_name="executive_sales_report.html",
            mime="text/html",
            use_container_width=True,
        )

    # Main 4 Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Executive Overview",
            "2. 저성과·할인 리스크 진단",
            "3. AI 영업 전략 & 액션 플랜",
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
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("총 매출 (Sales)", f"${kpi['total_sales']:,.2f}")
        ach = kpi.get("overall_achievement_rate_pct")
        c2.metric("목표 달성률", f"{ach:.2f}%" if ach is not None else "N/A")
        margin = kpi.get("overall_profit_margin_pct")
        c3.metric(
            "총 이익 / 이익률",
            f"${kpi['total_profit']:,.2f}",
            delta=f"이익률 {margin:.2f}%" if margin is not None else "N/A",
        )
        c4.metric(
            "저성과 경고 (3중 합계)",
            f"{total_alerts}건",
            delta=f"복합 위기 {counts['multi_flag_critical_count']}건",
            delta_color="inverse",
        )

        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.plotly_chart(
                _build_monthly_trend_chart(summary["monthly_trend"]),
                use_container_width=True,
            )
        with col_right:
            heatmap_metric = st.radio(
                "히트맵 지표 선택",
                ["profit_margin_pct", "achievement_rate_pct", "avg_discount_pct"],
                format_func=lambda m: {
                    "profit_margin_pct": "이익률 (%)",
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
            )

    with tab2:
        st.subheader("3중 저성과 구간 탐지 현황")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Target Miss (<80%)", f"{counts['target_miss_count']}건")
        m2.metric("Margin Erosion (세그먼트)", f"{counts['margin_erosion_segment_count']}건")
        m3.metric("MoM Drop (<=-15%)", f"{counts['mom_drop_segment_count']}건")
        m4.metric("복합 위기 (2+ 플래그)", f"{counts['multi_flag_critical_count']}건")

        st.plotly_chart(
            _build_discount_profit_scatter(filtered_sales),
            use_container_width=True,
        )

        seg_choice = st.selectbox(
            "저성과 경고 테이블 보기",
            [
                "복합 위기 (Multi-Flag Critical)",
                "목표 미달 (Target Miss)",
                "마진 훼손 (Margin Erosion - 월별 세그먼트)",
                "마진 훼손 (Margin Erosion - 소분류)",
                "전월 대비 급락 (MoM Drop)",
            ],
        )
        under = summary["underperforming_segments"]
        table_map = {
            "복합 위기 (Multi-Flag Critical)": under["multi_flag_critical"],
            "목표 미달 (Target Miss)": under["target_miss"],
            "마진 훼손 (Margin Erosion - 월별 세그먼트)": under["margin_erosion"][
                "by_region_category_month"
            ],
            "마진 훼손 (Margin Erosion - 소분류)": under["margin_erosion"][
                "by_sub_category"
            ],
            "전월 대비 급락 (MoM Drop)": under["mom_drop"]["by_region_category_month"],
        }
        st.dataframe(pd.DataFrame(table_map[seg_choice]), use_container_width=True)

    with tab3:
        st.subheader("AI 영업 전략 & 4요소 액션 플랜")
        if strategy_plan.overall_grounding_verified:
            st.success(
                f"✅ Grounding Verified ({strategy_plan.verified_count}/{strategy_plan.total_strategies}) · "
                f"실행 모드: `{strategy_plan.execution_mode}` · Prompt `{strategy_plan.prompt_version}`"
            )
        else:
            st.warning(
                f"⚠️ 일부 전략 수치 미검증 ({strategy_plan.verified_count}/{strategy_plan.total_strategies}) · "
                f"실행 모드: `{strategy_plan.execution_mode}`"
            )
        st.info(strategy_plan.executive_diagnosis)

        for item in strategy_plan.strategies:
            badge_text = (
                "🟢 Grounding Verified" if item.grounding_verified else "🔴 Unverified"
            )
            with st.container(border=True):
                h_col1, h_col2 = st.columns([4, 1])
                h_col1.markdown(
                    f"#### P{item.priority}. {item.target_segment} · `{item.issue_type}`"
                )
                h_col2.markdown(f"**{badge_text}**")
                st.markdown(f"**원인 진단 (M2 실측 근거):** {item.root_cause}")
                st.markdown("**실행 액션 플랜:**")
                for act in item.action_plan.actions:
                    st.markdown(f"- {act}")
                st.caption(
                    f"권장 할인율 상한: {item.action_plan.recommended_discount_cap_pct}% | "
                    f"담당: {item.action_plan.owner} | "
                    f"기대 회복: 매출 +${item.action_plan.expected_sales_recovery:,.2f} / "
                    f"이익 +${item.action_plan.expected_profit_recovery:,.2f}"
                )

    with tab4:
        st.subheader("임원 보고서 미리보기 (HTML & PDF 다운로드)")
        report_html = st.session_state.get("report_html", "")
        report_pdf_bytes = st.session_state.get("report_pdf_bytes")
        if report_html:
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="⬇️ HTML 보고서 다운로드 (executive_sales_report.html)",
                    data=report_html,
                    file_name="executive_sales_report.html",
                    mime="text/html",
                    use_container_width=True,
                )
            with dl_col2:
                if report_pdf_bytes:
                    st.download_button(
                        label="⬇️ 임원 보고서 PDF 다운로드 (executive_sales_report.pdf)",
                        data=report_pdf_bytes,
                        file_name="executive_sales_report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
            components.html(report_html, height=900, scrolling=True)
        else:
            st.info("사이드바의 '임원 보고서 생성' 버튼을 눌러 보고서를 생성하세요.")


if __name__ == "__main__":
    main()
