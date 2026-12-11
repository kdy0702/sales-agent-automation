"""M4-1: Executive Sales Performance HTML Report Generator (Print-to-PDF ready)."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.agent import StrategyPlan
from src.localization import (
    ko_category,
    ko_execution_mode,
    ko_flag,
    ko_issue_type,
    ko_region,
    ko_sub_category,
    localize_segment_text,
)

_HEADLESS_BROWSER_DISABLED: bool = False


def _load_json_or_dict(obj: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    path = Path(obj)
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_strategy_dict(
    strategy_plan: StrategyPlan | dict[str, Any] | str | Path,
) -> dict[str, Any]:
    if isinstance(strategy_plan, StrategyPlan):
        return strategy_plan.model_dump()
    return _load_json_or_dict(strategy_plan)


def _esc(val: Any) -> str:
    return html.escape(str(val)) if val is not None else "산출 불가"


def _format_kst(ts_str: Any) -> str:
    if not ts_str:
        return "산출 불가"
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        kst = dt.astimezone(timezone(timedelta(hours=9)))
        return kst.strftime("%Y-%m-%d %H:%M:%S (KST)")
    except ValueError:
        return str(ts_str)


def _fmt_money(val: Any) -> str:
    if val is None:
        return "산출 불가"
    num = float(val)
    return f"-${abs(num):,.2f}" if num < 0 else f"${num:,.2f}"


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "산출 불가"
    return f"{float(val):.2f}%"


def _build_region_category_matrix_html(summary: dict[str, Any]) -> str:
    """Build Region x Category performance cross-tab matrix HTML."""
    rc_rows = summary.get("by_region_category", [])
    if not rc_rows:
        # Fallback to separate Region & Category tables if matrix data is absent
        reg_rows = "".join(
            f"<tr><td><strong>{_esc(ko_region(r['region']))}</strong></td>"
            f"<td class='num'>{_fmt_money(r['sales'])}</td>"
            f"<td class='num'>{_fmt_money(r['profit'])}</td>"
            f"<td class='num'>{_fmt_pct(r.get('profit_margin_pct'))}</td>"
            f"<td class='num'>{_fmt_pct(r.get('avg_discount_pct'))}</td>"
            f"<td class='num'>{_fmt_pct(r.get('achievement_rate_pct'))}</td></tr>"
            for r in summary.get("by_region", [])
        )
        return (
            "<table><thead><tr><th>권역</th><th class='num'>매출액</th><th class='num'>영업이익</th>"
            "<th class='num'>영업이익률</th><th class='num'>평균 할인율</th><th class='num'>목표 달성률</th></tr>"
            f"</thead><tbody>{reg_rows}</tbody></table>"
        )

    regions = sorted({r["region"] for r in rc_rows})
    categories = sorted({r["category"] for r in rc_rows})
    lookup = {(r["region"], r["category"]): r for r in rc_rows}
    reg_totals = {r["region"]: r for r in summary.get("by_region", [])}

    header_cols = "".join(
        f"<th colspan='1'>{_esc(ko_category(cat))} (매출액 · 영업이익률 · 평균 할인율)</th>"
        for cat in categories
    )
    body_rows: list[str] = []
    for reg in regions:
        cells: list[str] = [f"<td><strong>{_esc(ko_region(reg))}</strong></td>"]
        for cat in categories:
            cell = lookup.get((reg, cat))
            if not cell:
                cells.append("<td class='muted'>데이터 없음</td>")
                continue
            margin = cell.get("profit_margin_pct")
            discount = cell.get("avg_discount_pct")
            ach = cell.get("achievement_rate_pct")
            is_erosion = bool(cell.get("is_margin_erosion"))
            cell_cls = "risk-cell" if is_erosion else (
                "strong-cell" if (margin is not None and margin >= 15.0) else ""
            )
            badge = (
                " <span class='badge badge-danger'>할인 수익성 악화</span>"
                if is_erosion
                else ""
            )
            cells.append(
                f"<td class='{cell_cls}'>"
                f"<div><strong>{_fmt_money(cell['sales'])}</strong>{badge}</div>"
                f"<div class='sub-metric'>영업이익 {_fmt_money(cell['profit'])} ({_fmt_pct(margin)}) · "
                f"할인 {_fmt_pct(discount)} · 달성 {_fmt_pct(ach)}</div>"
                "</td>"
            )
        tot = reg_totals.get(reg)
        if tot:
            cells.append(
                f"<td class='num'><strong>{_fmt_money(tot['sales'])}</strong>"
                f"<div class='sub-metric'>영업이익률 {_fmt_pct(tot.get('profit_margin_pct'))} · "
                f"달성 {_fmt_pct(tot.get('achievement_rate_pct'))}</div></td>"
            )
        else:
            cells.append("<td class='num'>산출 불가</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        "<table>"
        f"<thead><tr><th>권역</th>{header_cols}<th>권역 합계</th></tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _build_monthly_trend_svg(
    monthly_trend: list[dict[str, Any]],
    highlight_month: str | None = None,
) -> str:
    """Render a lightweight pure-SVG monthly sales vs target + average chart."""
    if not monthly_trend:
        return ""
    rows = monthly_trend[-12:] if len(monthly_trend) > 12 else monthly_trend
    n = len(rows)
    w, h = 960, 210
    pad_l, pad_r, pad_t, pad_b = 56, 20, 22, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_val = max(
        [max(float(m.get("sales") or 0), float(m.get("target_sales") or 0)) for m in rows]
        or [1.0]
    )
    max_val = max(max_val, 1.0)
    avg_sales = sum(float(m.get("sales") or 0.0) for m in rows) / n

    def _y(val: float) -> float:
        return pad_t + plot_h - (max(0.0, val) / max_val) * plot_h

    slot_w = plot_w / max(1, n)
    bar_w = max(12.0, min(42.0, slot_w * 0.56))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:100%;height:auto;margin:6px 0 12px 0;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;" xmlns="http://www.w3.org/2000/svg">'
    ]

    # Grid lines + Y labels (0%, 50%, 100%)
    for frac in (0.0, 0.5, 1.0):
        gy = _y(max_val * frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#F1F5F9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" font-size="9.5" fill="#64748B">${max_val * frac:,.0f}</text>'
        )

    target_pts: list[str] = []
    for idx, m in enumerate(rows):
        ym = str(m.get("year_month", ""))
        sales_val = float(m.get("sales") or 0.0)
        target_val = m.get("target_sales")
        cx = pad_l + (idx + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        by = _y(sales_val)
        bh = (pad_t + plot_h) - by
        is_hl = bool(highlight_month and ym == highlight_month)
        fill = "#0F2744" if is_hl else ("#93C5FD" if highlight_month else "#2563EB")
        stroke = ' stroke="#F59E0B" stroke-width="2"' if is_hl else ""
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" rx="3" fill="{fill}"{stroke}/>'
        )
        label = ym[2:] if len(ym) == 7 else ym
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 12}" text-anchor="middle" font-size="9.5" font-weight="{"700" if is_hl else "400"}" fill="{"#0F2744" if is_hl else "#64748B"}">{_esc(label)}</text>'
        )
        if target_val is not None:
            target_pts.append(f"{cx:.1f},{_y(float(target_val)):.1f}")

    # Monthly average line
    avg_y = _y(avg_sales)
    parts.append(
        f'<line x1="{pad_l}" y1="{avg_y:.1f}" x2="{w - pad_r}" y2="{avg_y:.1f}" stroke="#64748B" stroke-width="1.4" stroke-dasharray="4,4"/>'
    )
    parts.append(
        f'<text x="{pad_l + 6}" y="{max(pad_t + 10, avg_y - 4):.1f}" font-size="9.5" font-weight="700" fill="#475569">월평균 ${avg_sales:,.0f}</text>'
    )

    # Target polyline
    if len(target_pts) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-dasharray="5,3" points="{" ".join(target_pts)}"/>'
        )
        for pt in target_pts:
            px_s, py_s = pt.split(",")
            parts.append(
                f'<circle cx="{px_s}" cy="{py_s}" r="3" fill="#F59E0B"/>'
            )

    parts.append("</svg>")
    return "".join(parts)


def generate_executive_report(
    summary: dict[str, Any] | str | Path = "outputs/analysis_summary.json",
    strategy_plan: StrategyPlan | dict[str, Any] | str | Path = "outputs/strategy_plan.json",
    output_path: str | Path | None = "outputs/executive_sales_report.html",
    closing_view: dict[str, Any] | None = None,
) -> str:
    """Render consulting-grade standalone HTML executive sales report."""
    summary_data = _load_json_or_dict(summary)
    strategy_data = _load_strategy_dict(strategy_plan)

    kpi = summary_data.get("overall_kpi", {})
    val_rep = summary_data.get("validation_report", {})
    under = summary_data.get("underperforming_segments", {})
    counts = under.get("summary_counts", {})
    monthly = summary_data.get("monthly_trend", [])
    recent_months = monthly[-12:] if len(monthly) > 12 else monthly
    date_range = kpi.get("date_range", {})
    selected_month = (
        str(closing_view["selected_month"])
        if closing_view and closing_view.get("selected_month")
        else None
    )

    total_warnings_count = (
        int(counts.get("target_miss_count", 0))
        + int(counts.get("margin_erosion_segment_count", 0))
        + int(counts.get("mom_drop_segment_count", 0))
    )

    overall_verified = bool(strategy_data.get("overall_grounding_verified", False))
    verified_badge = (
        "<span class='badge badge-success'>수치 근거 검증 완료 "
        f"({strategy_data.get('verified_count', 0)}/{strategy_data.get('total_strategies', 0)})</span>"
        if overall_verified
        else "<span class='badge badge-warn'>일부 수치 미검증</span>"
    )

    # Monthly trend rows (recent 12 months)
    max_month_scale = max(
        [
            max(float(m.get("sales") or 0), float(m.get("target_sales") or 0))
            for m in recent_months
        ]
        or [1.0]
    )
    monthly_rows_html: list[str] = []
    for m in recent_months:
        sales_val = float(m.get("sales") or 0.0)
        target_val = m.get("target_sales")
        bar_width = min(100.0, (sales_val / max_month_scale) * 100.0) if max_month_scale > 0 else 0.0
        flags_html = []
        if m.get("is_target_miss"):
            flags_html.append("<span class='badge badge-warn'>목표 미달</span>")
        if m.get("is_margin_erosion"):
            flags_html.append("<span class='badge badge-danger'>할인 수익성 악화</span>")
        if m.get("is_mom_drop"):
            flags_html.append("<span class='badge badge-purple'>전월 대비 급락</span>")
        if not flags_html:
            flags_html.append("<span class='badge badge-neutral'>정상</span>")

        row_style = (
            " style='background:#EFF6FF;font-weight:700;'"
            if (selected_month and str(m.get("year_month")) == selected_month)
            else ""
        )
        monthly_rows_html.append(
            f"<tr{row_style}>"
            f"<td><strong>{_esc(m.get('year_month'))}</strong>"
            f"{' <span class=\"badge badge-info\">기준월</span>' if (selected_month and str(m.get('year_month')) == selected_month) else ''}</td>"
            f"<td class='num'>{_fmt_money(sales_val)}"
            f"<div class='bar-track'><div class='bar-fill' style='width:{bar_width:.1f}%'></div></div></td>"
            f"<td class='num'>{_fmt_money(target_val)}</td>"
            f"<td class='num'>{_fmt_pct(m.get('achievement_rate_pct'))}</td>"
            f"<td class='num'>{_fmt_money(m.get('profit'))}</td>"
            f"<td class='num'>{_fmt_pct(m.get('profit_margin_pct'))}</td>"
            f"<td class='num'>{_fmt_pct(m.get('avg_discount_pct'))}</td>"
            f"<td class='num'>{_fmt_pct(m.get('mom_growth_pct'))}</td>"
            f"<td>{' '.join(flags_html)}</td>"
            "</tr>"
        )

    # Section 4: Phantom revenue callout + Top 5 multi-flag segments
    erosion_subcats = under.get("margin_erosion", {}).get("by_sub_category", [])
    phantom_subcats = [
        s for s in erosion_subcats if float(s.get("avg_discount_pct") or 0.0) >= 20.0
    ]
    phantom_items_html = "".join(
        "<li>"
        f"<strong>{_esc(ko_category(s['category']))} &gt; {_esc(ko_sub_category(s['sub_category']))}</strong>: "
        f"매출액 {_fmt_money(s['sales'])} | 평균 할인율 <span class='text-danger'>{_fmt_pct(s['avg_discount_pct'])}</span> | "
        f"영업이익 <span class='text-danger'>{_fmt_money(s['profit'])}</span> (영업이익률 {_fmt_pct(s.get('profit_margin_pct'))})"
        "</li>"
        for s in (phantom_subcats or erosion_subcats)
    )

    top5_segments = (
        under.get("multi_flag_critical", [])[:5]
        or under.get("margin_erosion", {}).get("by_region_category_month", [])[:5]
        or under.get("target_miss", [])[:5]
    )
    flag_badge_class = {
        "target_miss": "badge-warn",
        "margin_erosion": "badge-danger",
        "mom_drop": "badge-purple",
    }
    top5_rows_html: list[str] = []
    for idx, seg in enumerate(top5_segments, start=1):
        flag_badges = " ".join(
            f"<span class='badge {flag_badge_class.get(fl, 'badge-danger')}'>{_esc(ko_flag(fl))}</span>"
            for fl in seg.get("flags", [])
        )
        top5_rows_html.append(
            "<tr>"
            f"<td class='num'>{idx}</td>"
            f"<td><strong>{_esc(seg.get('year_month'))}</strong> · {_esc(ko_region(seg.get('region')))} &gt; {_esc(ko_category(seg.get('category')))}</td>"
            f"<td class='num'>{_fmt_money(seg.get('sales'))}</td>"
            f"<td class='num'>{_fmt_money(seg.get('target_sales'))}</td>"
            f"<td class='num'>{_fmt_pct(seg.get('achievement_rate_pct'))}</td>"
            f"<td class='num text-danger'><strong>{_fmt_money(seg.get('profit'))}</strong></td>"
            f"<td class='num'>{_fmt_pct(seg.get('avg_discount_pct'))}</td>"
            f"<td class='num'>{_fmt_pct(seg.get('mom_growth_pct'))}</td>"
            f"<td>{flag_badges}</td>"
            "</tr>"
        )

    # Section 5: Strategy action plan table
    issue_badge_class = {
        "Target Miss": "badge-warn",
        "Margin Erosion": "badge-danger",
        "MoM Drop": "badge-purple",
    }
    strategy_rows_html: list[str] = []
    for st_item in strategy_data.get("strategies", []):
        ap = st_item.get("action_plan", {})
        actions_list = "".join(
            f"<li>{_esc(localize_segment_text(act))}</li>"
            for act in ap.get("actions", [])
        )
        g_badge = (
            "<span class='badge badge-success'>수치 근거 검증 완료</span>"
            if st_item.get("grounding_verified")
            else "<span class='badge badge-danger'>미검증</span>"
        )
        raw_issue = st_item.get("issue_type")
        issue_cls = issue_badge_class.get(str(raw_issue), "badge-info")
        policy_refs = st_item.get("policy_references") or []
        policy_badges = "".join(
            f"<span class='badge badge-info' style='margin-top:4px;margin-right:4px;'>근거 정책: {_esc(ref)}</span>"
            for ref in policy_refs
        )
        policy_block_html = (
            f"<div class='sub-metric' style='margin-top:6px;'><strong>조직문화·정책 반영 근거:</strong> {policy_badges}</div>"
            if policy_badges
            else ""
        )
        strategy_rows_html.append(
            "<tr>"
            f"<td class='num'><strong>{st_item.get('priority')}순위</strong></td>"
            f"<td><strong>{_esc(localize_segment_text(str(st_item.get('target_segment', ''))))}</strong>"
            f"<div class='sub-metric'><span class='badge {issue_cls}'>{_esc(ko_issue_type(raw_issue))}</span></div></td>"
            f"<td>{_esc(localize_segment_text(str(st_item.get('root_cause', ''))))}</td>"
            f"<td><ul class='action-list'>{actions_list}</ul>"
            f"<div class='sub-metric'>권장 할인 상한: <strong>{_fmt_pct(ap.get('recommended_discount_cap_pct'))}</strong> · "
            f"담당: {_esc(localize_segment_text(str(ap.get('owner', ''))))}</div>"
            f"{policy_block_html}</td>"
            f"<td class='impact-cell'>매출액 +{_fmt_money(ap.get('expected_sales_recovery'))}<br>"
            f"영업이익 +{_fmt_money(ap.get('expected_profit_recovery'))}"
            f"<div class='sub-metric'>{_esc(localize_segment_text(str(ap.get('expected_impact_summary') or '')))}</div></td>"
            f"<td>{g_badge}</td>"
            "</tr>"
        )

    matrix_html = _build_region_category_matrix_html(summary_data)
    mode_label = _esc(ko_execution_mode(strategy_data.get("execution_mode")))
    monthly_svg_html = _build_monthly_trend_svg(recent_months, highlight_month=selected_month)
    closing_banner_html = ""
    if selected_month and closing_view:
        c_mom = closing_view.get("sales_mom_pct")
        c_vs_avg = closing_view.get("sales_vs_avg_pct")
        closing_banner_html = (
            "<div class='kpi-grid' style='margin-bottom:10px;'>"
            f"<div class='kpi-card' style='border-top-color:#1D4ED8;background:#EFF6FF;'>"
            f"<div class='kpi-label'>당월 마감 매출 ({_esc(selected_month)})</div>"
            f"<div class='kpi-value'>{_fmt_money(closing_view.get('sales'))}</div>"
            f"<div class='kpi-sub'>전월 대비 {_fmt_pct(c_mom)} · 월평균 대비 {_fmt_pct(c_vs_avg)}</div></div>"
            f"<div class='kpi-card' style='border-top-color:#1D4ED8;background:#EFF6FF;'>"
            f"<div class='kpi-label'>당월 목표 달성률</div>"
            f"<div class='kpi-value'>{_fmt_pct(closing_view.get('achievement_rate_pct'))}</div>"
            f"<div class='kpi-sub'>당월 목표 {_fmt_money(closing_view.get('target_sales'))} · 미달 {_esc(closing_view.get('target_miss_count', 0))}건</div></div>"
            f"<div class='kpi-card' style='border-top-color:#1D4ED8;background:#EFF6FF;'>"
            f"<div class='kpi-label'>당월 영업이익 · 이익률</div>"
            f"<div class='kpi-value'>{_fmt_money(closing_view.get('profit'))}</div>"
            f"<div class='kpi-sub'>이익률 {_fmt_pct(closing_view.get('profit_margin_pct'))} · 할인 {_fmt_pct(closing_view.get('avg_discount_pct'))}</div></div>"
            f"<div class='kpi-card risk'>"
            f"<div class='kpi-label'>당월 저성과 경고</div>"
            f"<div class='kpi-value'>{_esc(closing_view.get('total_alerts_count', 0))}건</div>"
            f"<div class='kpi-sub'>복합 위기 {_esc(closing_view.get('multi_flag_critical_count', 0))}건 · 할인 악화 {_esc(closing_view.get('margin_erosion_segment_count', 0))}건</div></div>"
            "</div>"
        )
    closing_meta_part = f" · <strong>기준 마감월:</strong> {_esc(selected_month)}" if selected_month else ""
    weighted_disc_sub = (
        f" · 매출가중 {_fmt_pct(kpi.get('weighted_avg_discount_pct'))}"
        if kpi.get("weighted_avg_discount_pct") is not None
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>임원 보고용 월간 영업성과 분석 보고서</title>
  <style>
    :root {{
      --navy: #0f2744;
      --slate: #334155;
      --muted: #64748b;
      --border: #e2e8f0;
      --bg: #f8fafc;
      --card: #ffffff;
      --accent: #1d4ed8;
      --danger: #b91c1c;
      --danger-bg: #fef2f2;
      --success: #047857;
      --success-bg: #ecfdf5;
      --warn: #b45309;
      --warn-bg: #fffbeb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 14px;
      font-family: "Pretendard", "Malgun Gothic", "Segoe UI", Arial, sans-serif;
      color: #0f172a;
      background: var(--bg);
      line-height: 1.5;
      font-size: 12.5px;
    }}
    .container {{
      max-width: 100%;
      margin: 0 auto;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 22px 24px;
      box-shadow: 0 4px 20px rgba(15, 39, 68, 0.06);
      overflow-x: hidden;
    }}
    header.report-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 3px solid var(--navy);
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    header h1 {{
      margin: 0 0 6px 0;
      font-size: 22px;
      color: var(--navy);
      letter-spacing: -0.02em;
    }}
    .meta-line {{
      color: var(--muted);
      font-size: 12px;
    }}
    section {{
      margin-bottom: 28px;
      break-inside: avoid;
    }}
    h2.section-title {{
      font-size: 16px;
      color: var(--navy);
      border-left: 4px solid var(--accent);
      padding-left: 10px;
      margin: 0 0 12px 0;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-bottom: 14px;
    }}
    .kpi-card {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-top: 3px solid var(--navy);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-card.risk {{
      border-top-color: var(--danger);
      background: #fffafa;
    }}
    .kpi-label {{
      font-size: 11px;
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
    }}
    .kpi-value {{
      font-size: 20px;
      font-weight: 700;
      color: var(--navy);
      margin: 4px 0;
    }}
    .kpi-sub {{
      font-size: 11.5px;
      color: var(--slate);
    }}
    .diagnosis-box {{
      background: #f1f5f9;
      border-left: 4px solid var(--navy);
      padding: 12px 16px;
      border-radius: 4px;
      font-size: 12.5px;
    }}
    .callout-phantom {{
      background: var(--danger-bg);
      border: 1px solid #fecaca;
      border-left: 5px solid var(--danger);
      border-radius: 6px;
      padding: 12px 16px;
      margin-bottom: 14px;
    }}
    .callout-phantom h3 {{
      margin: 0 0 6px 0;
      font-size: 13.5px;
      color: var(--danger);
    }}
    .callout-phantom ul {{
      margin: 4px 0 0 18px;
      padding: 0;
    }}
    table {{
      width: 100%;
      table-layout: fixed;
      border-collapse: collapse;
      font-size: 11.5px;
      margin-top: 6px;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 7px 8px;
      text-align: left;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: keep-all;
    }}
    th {{
      background: var(--navy);
      color: #ffffff;
      font-weight: 600;
      font-size: 11px;
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    td.impact-cell {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: normal;
      overflow-wrap: anywhere;
      word-break: keep-all;
    }}
    tbody tr:nth-child(even) {{
      background: #f8fafc;
    }}
    .risk-cell {{
      background: var(--danger-bg) !important;
    }}
    .strong-cell {{
      background: var(--success-bg) !important;
    }}
    .sub-metric {{
      font-size: 10.5px;
      color: var(--muted);
      margin-top: 3px;
      white-space: normal;
      overflow-wrap: anywhere;
      word-break: keep-all;
    }}
    .text-danger {{ color: var(--danger); }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 10px;
      font-size: 10px;
      font-weight: 600;
      white-space: normal;
      max-width: 100%;
      line-height: 1.35;
      overflow-wrap: anywhere;
    }}
    .badge-success {{ background: var(--success-bg); color: var(--success); border: 1px solid #a7f3d0; }}
    .badge-danger {{ background: var(--danger-bg); color: var(--danger); border: 1px solid #fecaca; }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn); border: 1px solid #fde68a; }}
    .badge-info {{ background: #eff6ff; color: var(--accent); border: 1px solid #bfdbfe; }}
    .badge-purple {{ background: #f5f3ff; color: #6d28d9; border: 1px solid #ddd6fe; }}
    .badge-neutral {{ background: #f1f5f9; color: var(--slate); border: 1px solid var(--border); }}
    .bar-track {{
      height: 4px;
      background: #e2e8f0;
      border-radius: 2px;
      margin-top: 4px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      background: var(--accent);
    }}
    ul.action-list {{
      margin: 0;
      padding-left: 16px;
    }}
    ul.action-list li {{
      margin-bottom: 3px;
    }}
    footer.report-footer {{
      margin-top: 20px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 11px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
    }}
    @media print {{
      @page {{
        size: A4 landscape;
        margin: 10mm;
      }}
      body {{
        background: #ffffff;
        padding: 0;
        font-size: 11px;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }}
      .container {{
        max-width: 100%;
        border: none;
        box-shadow: none;
        padding: 0;
      }}
      section {{
        break-inside: avoid;
      }}
      tr {{
        break-inside: avoid;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div>
        <h1>임원 보고용 {f"{_esc(selected_month)} 월간 마감 " if selected_month else ""}영업성과 분석 보고서</h1>
        <div class="meta-line">
          분석 기간: {_esc(date_range.get('start'))} ~ {_esc(date_range.get('end'))} ({_esc(date_range.get('months_count'))}개월){closing_meta_part} ·
          유효 데이터: {_esc(val_rep.get('valid_rows', 0))}건 / 전체 {_esc(val_rep.get('total_rows', 0))}건 (제거 {_esc(val_rep.get('dropped_rows', 0))}건)
        </div>
      </div>
      <div style="text-align:right;">
        {verified_badge}
        <div class="meta-line" style="margin-top:4px;">분석 방식: {mode_label} · 기준 {_esc(strategy_data.get('prompt_version', 'v3'))}</div>
      </div>
    </header>

    <section id="executive-summary">
      <h2 class="section-title">1. 핵심 요약</h2>
      {closing_banner_html}
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">총 매출액</div>
          <div class="kpi-value">{_fmt_money(kpi.get('total_sales'))}</div>
          <div class="kpi-sub">목표 매출 {_fmt_money(kpi.get('total_target_sales'))} · 주문 {_esc(kpi.get('total_orders'))}건</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">목표 달성률</div>
          <div class="kpi-value">{_fmt_pct(kpi.get('overall_achievement_rate_pct'))}</div>
          <div class="kpi-sub">목표 미달 구간 {_esc(counts.get('target_miss_count', 0))}건 (80% 미만)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">총 영업이익 · 영업이익률</div>
          <div class="kpi-value">{_fmt_money(kpi.get('total_profit'))}</div>
          <div class="kpi-sub">영업이익률 {_fmt_pct(kpi.get('overall_profit_margin_pct'))} · 평균 할인율 {_fmt_pct(kpi.get('avg_discount_pct'))}{weighted_disc_sub}</div>
        </div>
        <div class="kpi-card risk">
          <div class="kpi-label">저성과 경고 건수</div>
          <div class="kpi-value">{total_warnings_count}건</div>
          <div class="kpi-sub">복합 위기 {_esc(counts.get('multi_flag_critical_count', 0))}건 · 할인 수익성 악화 {_esc(counts.get('margin_erosion_segment_count', 0))}건</div>
        </div>
      </div>
      <div class="diagnosis-box">
        <strong>핵심 경영 진단:</strong> {_esc(localize_segment_text(str(strategy_data.get('executive_diagnosis', ''))))}
      </div>
    </section>

    <section id="monthly-trend">
      <h2 class="section-title">2. 월별 매출액 대비 목표 매출 추이 및 영업이익률 요약 (최근 {len(recent_months)}개월)</h2>
      {monthly_svg_html}
      <table>
        <colgroup>
          <col style="width:9%"/><col style="width:15%"/><col style="width:12%"/>
          <col style="width:10%"/><col style="width:11%"/><col style="width:10%"/>
          <col style="width:10%"/><col style="width:10%"/><col style="width:13%"/>
        </colgroup>
        <thead>
          <tr>
            <th>연월</th>
            <th class="num">매출액</th>
            <th class="num">목표 매출</th>
            <th class="num">목표 달성률</th>
            <th class="num">영업이익</th>
            <th class="num">영업이익률</th>
            <th class="num">평균 할인율</th>
            <th class="num">전월 대비 증감률</th>
            <th>진단 상태</th>
          </tr>
        </thead>
        <tbody>
          {''.join(monthly_rows_html) if monthly_rows_html else "<tr><td colspan='9'>월별 데이터가 없습니다.</td></tr>"}
        </tbody>
      </table>
    </section>

    <section id="region-category-matrix">
      <h2 class="section-title">3. 권역·카테고리별 성과 매트릭스</h2>
      {matrix_html}
    </section>

    <section id="underperforming-top5">
      <h2 class="section-title">4. 3중 저성과 구간 상위 5개 심층 진단 (허수 매출 집중 점검)</h2>
      <div class="callout-phantom">
        <h3>허수 매출 (고할인 적자) 경고 — 평균 할인율 20% 이상 적자·저마진 세부 품목</h3>
        <div>할인 남발로 외형 매출액만 발생하고 실제 영업이익을 잠식하는 세부 품목군입니다:</div>
        <ul>
          {phantom_items_html if phantom_items_html else "<li>고할인 수익성 악화 세부 품목이 탐지되지 않았습니다.</li>"}
        </ul>
      </div>
      <table>
        <colgroup>
          <col style="width:5%"/><col style="width:19%"/><col style="width:11%"/>
          <col style="width:11%"/><col style="width:10%"/><col style="width:11%"/>
          <col style="width:9%"/><col style="width:10%"/><col style="width:14%"/>
        </colgroup>
        <thead>
          <tr>
            <th class="num">순위</th>
            <th>대상 구간 (연월 · 권역 &gt; 카테고리)</th>
            <th class="num">매출액</th>
            <th class="num">목표 매출</th>
            <th class="num">목표 달성률</th>
            <th class="num">영업이익</th>
            <th class="num">평균 할인율</th>
            <th class="num">전월 대비 증감률</th>
            <th>저성과 유형</th>
          </tr>
        </thead>
        <tbody>
          {''.join(top5_rows_html) if top5_rows_html else "<tr><td colspan='9'>저성과 복합 구간이 없습니다.</td></tr>"}
        </tbody>
      </table>
    </section>

    <section id="action-plan">
      <h2 class="section-title">5. 차월 영업 실행 과제</h2>
      <table>
        <colgroup>
          <col style="width:6%"/><col style="width:14%"/><col style="width:24%"/>
          <col style="width:31%"/><col style="width:17%"/><col style="width:8%"/>
        </colgroup>
        <thead>
          <tr>
            <th class="num">우선순위</th>
            <th>대상 구간 · 저성과 유형</th>
            <th>핵심 원인 (실측 근거)</th>
            <th>실행 과제 · 권장 할인 상한 · 담당 조직</th>
            <th class="num">기대 효과</th>
            <th>수치 검증</th>
          </tr>
        </thead>
        <tbody>
          {''.join(strategy_rows_html) if strategy_rows_html else "<tr><td colspan='6'>생성된 실행 과제가 없습니다.</td></tr>"}
        </tbody>
      </table>
    </section>

    <footer class="report-footer">
      <div>AI 영업성과 분석 에이전트 · 수치 근거 검증 기반 임원 보고서</div>
      <div>생성 시각: {_esc(_format_kst(strategy_data.get('generated_at')))}</div>
    </footer>
  </div>
</body>
</html>
"""

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_doc, encoding="utf-8")

    return html_doc


def _is_valid_pdf(pdf_file: Path) -> bool:
    """Verify generated PDF exists, exceeds 1KB, and begins with %PDF header."""
    if not pdf_file.exists() or pdf_file.stat().st_size <= 1024:
        return False
    try:
        with pdf_file.open("rb") as fh:
            return fh.read(4) == b"%PDF"
    except OSError:
        return False


class _ReportHTMLParser(HTMLParser):
    """Extract structured headings, callouts, KPI cards, and tables from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict[str, Any]] = []
        self._skip_depth = 0
        self._in_h1 = False
        self._in_h2 = False
        self._in_h3 = False
        self._in_meta = False
        self._in_diag = False
        self._in_li = False
        self._in_kpi_card = False
        self._kpi_buf: list[str] = []
        self._kpi_group: list[str] = []
        self._text_buf: list[str] = []
        self._in_table = False
        self._in_tr = False
        self._in_cell = False
        self._cell_is_header = False
        self._current_table: list[tuple[bool, list[str]]] = []
        self._current_row: list[str] = []
        self._current_row_is_header = False
        self._cell_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""

        if tag in ("style", "script"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if tag == "h1":
            self._in_h1 = True
            self._text_buf = []
        elif tag == "h2":
            self._flush_kpi_group()
            self._in_h2 = True
            self._text_buf = []
        elif tag == "h3":
            self._in_h3 = True
            self._text_buf = []
        elif tag == "div" and "meta-line" in cls:
            self._in_meta = True
            self._text_buf = []
        elif tag == "div" and "diagnosis-box" in cls:
            self._flush_kpi_group()
            self._in_diag = True
            self._text_buf = []
        elif tag == "div" and "kpi-card" in cls:
            if self._in_kpi_card and self._kpi_buf:
                self._kpi_group.append(" | ".join(self._kpi_buf))
            self._in_kpi_card = True
            self._kpi_buf = []
        elif tag == "li":
            self._in_li = True
            self._text_buf = []
        elif tag == "table":
            self._flush_kpi_group()
            self._in_table = True
            self._current_table = []
        elif tag == "tr" and self._in_table:
            self._in_tr = True
            self._current_row = []
            self._current_row_is_header = False
        elif tag in ("th", "td") and self._in_tr:
            self._in_cell = True
            self._cell_is_header = tag == "th"
            if tag == "th":
                self._current_row_is_header = True
            self._cell_buf = []
        elif tag == "br" and self._in_cell:
            self._cell_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            txt = _collapse_ws("".join(self._text_buf))
            if txt:
                self.blocks.append({"type": "h1", "text": txt})
        elif tag == "h2" and self._in_h2:
            self._in_h2 = False
            txt = _collapse_ws("".join(self._text_buf))
            if txt:
                self.blocks.append({"type": "h2", "text": txt})
        elif tag == "h3" and self._in_h3:
            self._in_h3 = False
            txt = _collapse_ws("".join(self._text_buf))
            if txt:
                self.blocks.append({"type": "h3", "text": txt})
        elif tag == "div" and self._in_meta:
            self._in_meta = False
            txt = _collapse_ws("".join(self._text_buf))
            if txt:
                self.blocks.append({"type": "meta", "text": txt})
        elif tag == "div" and self._in_diag:
            self._in_diag = False
            txt = _collapse_ws("".join(self._text_buf))
            if txt:
                self.blocks.append({"type": "callout", "text": txt})
        elif tag == "div" and self._in_kpi_card and not self._in_meta:
            # Close outer kpi-card when inner divs close? Track cleanly by checking lines
            pass
        elif tag == "li":
            if self._in_cell:
                self._cell_buf.append("\n")
            elif self._in_li:
                self._in_li = False
                txt = _collapse_ws("".join(self._text_buf))
                if txt:
                    self.blocks.append({"type": "bullet", "text": txt})
        elif tag in ("th", "td") and self._in_cell:
            self._in_cell = False
            raw_cell = "".join(self._cell_buf)
            lines = [_collapse_ws(ln) for ln in raw_cell.splitlines()]
            cleaned = "\n".join(ln for ln in lines if ln)
            self._current_row.append(cleaned)
        elif tag == "tr" and self._in_tr:
            self._in_tr = False
            if self._current_row:
                self._current_table.append(
                    (self._current_row_is_header, self._current_row)
                )
        elif tag == "table" and self._in_table:
            self._in_table = False
            if self._current_table:
                self.blocks.append({"type": "table", "rows": self._current_table})

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_cell:
            if self._in_li and not self._cell_buf:
                self._cell_buf.append("• ")
            elif self._in_li and self._cell_buf and self._cell_buf[-1] == "\n":
                self._cell_buf.append("• ")
            self._cell_buf.append(data)
        elif self._in_h1 or self._in_h2 or self._in_h3 or self._in_meta or self._in_diag or self._in_li:
            self._text_buf.append(data)
        elif self._in_kpi_card:
            txt = _collapse_ws(data)
            if txt:
                self._kpi_buf.append(txt)

    def _flush_kpi_group(self) -> None:
        if self._in_kpi_card:
            self._in_kpi_card = False
        if self._kpi_buf:
            self._kpi_group.append(" | ".join(self._kpi_buf))
            self._kpi_buf = []
        if self._kpi_group:
            self.blocks.append({"type": "kpi_summary", "items": list(self._kpi_group)})
            self._kpi_group = []


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _register_reportlab_fonts() -> tuple[str, str]:
    """Register a Unicode/Korean TTF/TTC font for ReportLab, or CID Korean fallback."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    repo_root = Path(__file__).resolve().parent.parent
    candidates: list[tuple[str, str, Path, Path]] = [
        (
            "BundledNanumGothic",
            "BundledNanumGothicBold",
            repo_root / "assets" / "fonts" / "NanumGothic.ttf",
            repo_root / "assets" / "fonts" / "NanumGothicBold.ttf",
        ),
        (
            "MalgunGothic",
            "MalgunGothicBold",
            Path(r"C:\Windows\Fonts\malgun.ttf"),
            Path(r"C:\Windows\Fonts\malgunbd.ttf"),
        ),
        (
            "NanumGothic",
            "NanumGothicBold",
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
        ),
        (
            "NanumBarunGothic",
            "NanumBarunGothicBold",
            Path("/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"),
        ),
        (
            "NotoSansCJK",
            "NotoSansCJKBold",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ),
        (
            "MacNanumGothic",
            "MacNanumGothicBold",
            Path("/Library/Fonts/NanumGothic.ttf"),
            Path("/Library/Fonts/NanumGothicBold.ttf"),
        ),
        (
            "AppleSDGothicNeo",
            "AppleSDGothicNeoBold",
            Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
            Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
        ),
    ]

    # Dynamic scan under /usr/share/fonts when Linux font path differs by distro
    linux_fonts_dir = Path("/usr/share/fonts")
    if linux_fonts_dir.exists():
        for pattern in ("*Nanum*Gothic*.ttf", "*NotoSansKR*.ttf", "*UnDotum*.ttf"):
            for found in sorted(linux_fonts_dir.rglob(pattern))[:2]:
                candidates.append(
                    (
                        f"Scan_{found.stem}",
                        f"Scan_{found.stem}",
                        found,
                        found,
                    )
                )

    def _register_tt(name: str, font_path: Path) -> None:
        if name in pdfmetrics.getRegisteredFontNames():
            return
        if font_path.suffix.lower() == ".ttc":
            pdfmetrics.registerFont(TTFont(name, str(font_path), subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont(name, str(font_path)))

    for reg_name, bold_name, reg_path, bold_path in candidates:
        if reg_path.exists():
            try:
                _register_tt(reg_name, reg_path)
                if bold_path.exists():
                    _register_tt(bold_name, bold_path)
                else:
                    bold_name = reg_name
                return reg_name, bold_name
            except Exception:
                continue

    # Guaranteed Korean CID fallback (zero tofu boxes even without system TTF fonts)
    try:
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        cid_name = "HYSMyeongJo-Medium"
        if cid_name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(UnicodeCIDFont(cid_name))
        return cid_name, cid_name
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def _build_reportlab_monthly_chart(
    monthly_trend: list[dict[str, Any]],
    avail_width: float,
    font_reg: str,
    highlight_month: str | None = None,
) -> Any | None:
    """Create a ReportLab Drawing showing monthly sales bars, target line, and average line."""
    rows = monthly_trend[-12:] if len(monthly_trend) > 12 else monthly_trend
    if not rows:
        return None
    from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String
    from reportlab.lib import colors

    w = float(avail_width)
    h = 115.0
    pad_l, pad_r, pad_t, pad_b = 38.0, 12.0, 14.0, 20.0
    plot_w = max(50.0, w - pad_l - pad_r)
    plot_h = max(30.0, h - pad_t - pad_b)

    max_val = max(
        [max(float(m.get("sales") or 0), float(m.get("target_sales") or 0)) for m in rows]
        or [1.0]
    )
    max_val = max(max_val, 1.0)
    avg_sales = sum(float(m.get("sales") or 0.0) for m in rows) / len(rows)

    def _y(val: float) -> float:
        return pad_b + (max(0.0, val) / max_val) * plot_h

    d = Drawing(w, h)
    # Baseline axis
    d.add(
        Line(pad_l, pad_b, w - pad_r, pad_b, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.6)
    )
    d.add(
        String(pad_l - 4, pad_b, "$0", fontName=font_reg, fontSize=6.5, fillColor=colors.HexColor("#64748B"), textAnchor="end")
    )
    d.add(
        String(pad_l - 4, pad_b + plot_h - 4, f"${max_val/1000:,.0f}K", fontName=font_reg, fontSize=6.5, fillColor=colors.HexColor("#64748B"), textAnchor="end")
    )

    slot_w = plot_w / len(rows)
    bar_w = max(8.0, min(26.0, slot_w * 0.54))
    target_coords: list[float] = []

    for idx, m in enumerate(rows):
        ym = str(m.get("year_month", ""))
        sales_val = float(m.get("sales") or 0.0)
        target_val = m.get("target_sales")
        cx = pad_l + (idx + 0.5) * slot_w
        bar_h = max(1.0, (sales_val / max_val) * plot_h)
        is_hl = bool(highlight_month and ym == highlight_month)
        bar_color = (
            colors.HexColor("#0F2744")
            if is_hl
            else (colors.HexColor("#93C5FD") if highlight_month else colors.HexColor("#2563EB"))
        )
        d.add(
            Rect(cx - bar_w / 2.0, pad_b, bar_w, bar_h, fillColor=bar_color, strokeColor=bar_color, strokeWidth=0.2)
        )
        lbl = ym[2:] if len(ym) == 7 else ym
        d.add(
            String(cx, 6, lbl, fontName=font_reg, fontSize=6.5, fillColor=colors.HexColor("#475569"), textAnchor="middle")
        )
        if target_val is not None:
            target_coords.extend([cx, _y(float(target_val))])

    # Monthly average dashed line
    avg_y = _y(avg_sales)
    d.add(
        Line(
            pad_l,
            avg_y,
            w - pad_r,
            avg_y,
            strokeColor=colors.HexColor("#64748B"),
            strokeWidth=0.9,
            strokeDashArray=[3, 3],
        )
    )
    d.add(
        String(
            pad_l + 4,
            min(h - 9, avg_y + 3),
            f"월평균 ${avg_sales:,.0f}",
            fontName=font_reg,
            fontSize=6.5,
            fillColor=colors.HexColor("#475569"),
        )
    )

    # Target polyline
    if len(target_coords) >= 4:
        d.add(
            PolyLine(
                target_coords,
                strokeColor=colors.HexColor("#F59E0B"),
                strokeWidth=1.4,
            )
        )
    return d


def _render_html_to_pdf_reportlab(
    html_text: str,
    pdf_file: Path,
    summary: dict[str, Any] | None = None,
    highlight_month: str | None = None,
) -> None:
    """Pure-Python ReportLab PDF generator from executive report HTML."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    parser = _ReportHTMLParser()
    parser.feed(html_text)
    parser.close()

    font_reg, font_bold = _register_reportlab_fonts()
    page_size = landscape(A4)
    doc = SimpleDocTemplate(
        str(pdf_file),
        pagesize=page_size,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="임원 보고용 월간 영업성과 분석 보고서",
    )
    avail_width = page_size[0] - 24 * mm

    base_styles = getSampleStyleSheet()
    style_h1 = ParagraphStyle(
        "ExecH1",
        parent=base_styles["Heading1"],
        fontName=font_bold,
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0F2744"),
        spaceAfter=4,
        wordWrap="CJK",
    )
    style_h2 = ParagraphStyle(
        "ExecH2",
        parent=base_styles["Heading2"],
        fontName=font_bold,
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0F2744"),
        spaceBefore=8,
        spaceAfter=4,
        wordWrap="CJK",
    )
    style_h3 = ParagraphStyle(
        "ExecH3",
        parent=base_styles["Heading3"],
        fontName=font_bold,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#B91C1C"),
        spaceBefore=4,
        spaceAfter=2,
        wordWrap="CJK",
    )
    style_body = ParagraphStyle(
        "ExecBody",
        parent=base_styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3,
        wordWrap="CJK",
    )
    style_meta = ParagraphStyle(
        "ExecMeta",
        parent=style_body,
        fontSize=8,
        textColor=colors.HexColor("#64748B"),
        wordWrap="CJK",
    )
    style_th = ParagraphStyle(
        "ExecTH",
        parent=style_body,
        fontName=font_bold,
        fontSize=7.5,
        leading=10,
        textColor=colors.white,
        wordWrap="CJK",
    )
    style_td = ParagraphStyle(
        "ExecTD",
        parent=style_body,
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="CJK",
    )

    story: list[Any] = []
    if not parser.blocks:
        story.append(
            Paragraph("Executive Sales Performance Report", style_h1)
        )
        story.append(
            Paragraph(html.escape(_collapse_ws(re.sub(r"<[^>]+>", " ", html_text))[:3000]), style_body)
        )
    else:
        for blk in parser.blocks:
            btype = blk["type"]
            if btype == "h1":
                story.append(Paragraph(html.escape(blk["text"]), style_h1))
            elif btype == "h2":
                story.append(Spacer(1, 3))
                story.append(Paragraph(html.escape(blk["text"]), style_h2))
                if summary and blk["text"].startswith("2.") and summary.get("monthly_trend"):
                    chart_drawing = _build_reportlab_monthly_chart(
                        summary["monthly_trend"],
                        avail_width=avail_width,
                        font_reg=font_reg,
                        highlight_month=highlight_month,
                    )
                    if chart_drawing is not None:
                        story.append(chart_drawing)
                        story.append(Spacer(1, 4))
            elif btype == "h3":
                story.append(Paragraph(html.escape(blk["text"]), style_h3))
            elif btype == "meta":
                story.append(Paragraph(html.escape(blk["text"]), style_meta))
            elif btype == "callout":
                story.append(Paragraph(html.escape(blk["text"]), style_body))
            elif btype == "bullet":
                story.append(Paragraph(f"• {html.escape(blk['text'])}", style_body))
            elif btype == "kpi_summary":
                kpi_items = [str(it) for it in blk["items"] if str(it).strip()]
                if kpi_items:
                    cols = min(4, len(kpi_items))
                    kpi_row: list[Paragraph] = []
                    for item_str in kpi_items[:4]:
                        parts = [p.strip() for p in item_str.split(" | ") if p.strip()]
                        if len(parts) >= 2:
                            cell_html = (
                                f"<b>{html.escape(parts[0])}</b><br/>"
                                f"<font size='10' color='#0F2744'><b>{html.escape(parts[1])}</b></font>"
                            )
                            if len(parts) >= 3:
                                cell_html += (
                                    f"<br/><font size='7' color='#475569'>{html.escape(' · '.join(parts[2:]))}</font>"
                                )
                        else:
                            cell_html = html.escape(item_str)
                        kpi_row.append(Paragraph(cell_html, style_td))
                    kpi_tbl = Table([kpi_row], colWidths=[avail_width / cols] * cols)
                    kpi_tbl.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                                ("LINEABOVE", (0, 0), (-1, 0), 2.0, colors.HexColor("#1D4ED8")),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("TOPPADDING", (0, 0), (-1, -1), 5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                            ]
                        )
                    )
                    story.append(kpi_tbl)
                    story.append(Spacer(1, 5))
            elif btype == "table":
                rows = blk["rows"]
                col_count = max(len(r[1]) for r in rows)
                if col_count == 0:
                    continue
                table_data: list[list[Paragraph]] = []
                for is_hdr, row_cells in rows:
                    padded = list(row_cells) + [""] * (col_count - len(row_cells))
                    cell_style = style_th if is_hdr else style_td
                    table_data.append(
                        [
                            Paragraph(
                                html.escape(c).replace("\n", "<br/>"), cell_style
                            )
                            for c in padded
                        ]
                    )
                if col_count == 6:
                    weights = [0.06, 0.14, 0.24, 0.31, 0.17, 0.08]
                    col_widths = [avail_width * w for w in weights]
                elif col_count == 9:
                    weights = [0.08, 0.16, 0.12, 0.10, 0.11, 0.10, 0.10, 0.10, 0.13]
                    col_widths = [avail_width * w for w in weights]
                else:
                    col_widths = [avail_width / col_count] * col_count
                tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2744")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("LEFTPADDING", (0, 0), (-1, -1), 5),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ]
                    )
                )
                story.append(tbl)
                story.append(Spacer(1, 6))

    doc.build(story)


def _find_headless_browser() -> str | None:
    """Locate Chromium/Edge/Chrome binary if installed."""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("chromium"),
        shutil.which("google-chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def generate_pdf_report(
    html_path: str | Path,
    pdf_path: str | Path,
    summary: dict[str, Any] | None = None,
    highlight_month: str | None = None,
) -> Path:
    """Convert HTML executive report to PDF with multi-tier fallback.

    Priority:
    1. Playwright (Chromium headless)
    2. WeasyPrint
    3. System headless Edge/Chrome (skipped automatically if blocked)
    4. xhtml2pdf
    5. Pure-Python ReportLab fallback (guaranteed cross-platform output)
    """
    html_file = Path(html_path)
    if not html_file.exists():
        raise FileNotFoundError(f"HTML report not found: {html_file}")

    pdf_file = Path(pdf_path)
    pdf_file.parent.mkdir(parents=True, exist_ok=True)
    if pdf_file.exists():
        pdf_file.unlink()

    # 1. Playwright
    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(html_file.resolve().as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(pdf_file),
                format="A4",
                landscape=True,
                print_background=True,
            )
            browser.close()
        if _is_valid_pdf(pdf_file):
            return pdf_file
    except Exception:
        pass

    # 2. WeasyPrint
    try:
        import weasyprint  # type: ignore

        weasyprint.HTML(filename=str(html_file)).write_pdf(str(pdf_file))
        if _is_valid_pdf(pdf_file):
            return pdf_file
    except Exception:
        pass

    # 3. Optional System Headless Edge / Chrome (opt-in via ENABLE_HEADLESS_BROWSER_PDF=1)
    global _HEADLESS_BROWSER_DISABLED
    if (
        not _HEADLESS_BROWSER_DISABLED
        and os.getenv("ENABLE_HEADLESS_BROWSER_PDF") == "1"
    ):
        browser_bin = _find_headless_browser()
        if browser_bin:
            try:
                with tempfile.TemporaryDirectory() as tmp_profile:
                    subprocess.run(
                        [
                            browser_bin,
                            "--headless=new",
                            "--disable-gpu",
                            "--no-sandbox",
                            "--no-first-run",
                            f"--user-data-dir={tmp_profile}",
                            "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf_file.resolve()}",
                            html_file.resolve().as_uri(),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=6,
                        check=False,
                    )
                if _is_valid_pdf(pdf_file):
                    return pdf_file
                _HEADLESS_BROWSER_DISABLED = True
            except Exception:
                _HEADLESS_BROWSER_DISABLED = True

    # 4. xhtml2pdf
    try:
        from xhtml2pdf import pisa  # type: ignore

        html_text = html_file.read_text(encoding="utf-8")
        with pdf_file.open("wb") as out_fh:
            status = pisa.CreatePDF(html_text, dest=out_fh, encoding="utf-8")
        if not status.err and _is_valid_pdf(pdf_file):
            return pdf_file
    except Exception:
        pass

    # 5. Pure-Python ReportLab fallback
    html_text = html_file.read_text(encoding="utf-8")
    _render_html_to_pdf_reportlab(
        html_text,
        pdf_file,
        summary=summary,
        highlight_month=highlight_month,
    )
    if not _is_valid_pdf(pdf_file):
        raise RuntimeError(f"Failed to generate a valid PDF at {pdf_file}")
    return pdf_file


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M4-1: Generate executive sales report HTML (and optional PDF) from M2 and M3 JSONs."
    )
    parser.add_argument(
        "--summary",
        default="outputs/analysis_summary.json",
        help="Path to M2 analysis_summary.json.",
    )
    parser.add_argument(
        "--strategy",
        default="outputs/strategy_plan.json",
        help="Path to M3 strategy_plan.json.",
    )
    parser.add_argument(
        "--output",
        default="outputs/executive_sales_report.html",
        help="Output HTML report path.",
    )
    parser.add_argument(
        "--pdf",
        default="",
        help="Optional output PDF report path.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    generate_executive_report(
        summary=args.summary,
        strategy_plan=args.strategy,
        output_path=args.output,
    )
    print(f"Saved executive HTML report -> {args.output}")
    if args.pdf:
        pdf_out = generate_pdf_report(args.output, args.pdf)
        print(f"Saved executive PDF report -> {pdf_out}")
