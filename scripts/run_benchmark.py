"""Measure end-to-end M1->M2->M3->M4 runtime and generate docs/BENCHMARK.md."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import generate_strategy_plan
from src.analytics import analyze_sales, save_analysis_summary
from src.ingestion import ingest_data
from src.report_generator import generate_executive_report

MANUAL_BASELINE_HOURS = 6.0
MANUAL_BASELINE_SECONDS = MANUAL_BASELINE_HOURS * 3600.0  # 21,600s


def run_benchmark(
    sales_path: str | Path = PROJECT_ROOT / "data" / "Sample - Superstore.csv",
    targets_path: str | Path = PROJECT_ROOT / "data" / "monthly_targets.csv",
    summary_path: str | Path = PROJECT_ROOT / "outputs" / "analysis_summary.json",
    strategy_path: str | Path = PROJECT_ROOT / "outputs" / "strategy_plan.json",
    report_path: str | Path = PROJECT_ROOT / "outputs" / "executive_sales_report.html",
    benchmark_doc_path: str | Path = PROJECT_ROOT / "docs" / "BENCHMARK.md",
) -> dict[str, Any]:
    """Benchmark M1->M2->M3->M4 pipeline and write docs/BENCHMARK.md."""
    # M1: Ingestion & Validation
    t0 = time.perf_counter()
    sales_df, targets_df, validation_report = ingest_data(
        sales_path=sales_path, targets_path=targets_path
    )
    t_m1 = time.perf_counter() - t0

    # M2: Analytics Core & JSON Export
    t0 = time.perf_counter()
    summary = analyze_sales(
        sales_df=sales_df, targets_df=targets_df, validation_report=validation_report
    )
    save_analysis_summary(summary, output_path=summary_path)
    t_m2 = time.perf_counter() - t0

    # M3: Strategy Generation (Offline deterministic)
    t0 = time.perf_counter()
    strategy_plan = generate_strategy_plan(
        summary=summary, output_path=strategy_path, offline=True
    )
    t_m3_offline = time.perf_counter() - t0

    # Optional M3 Online benchmark if API key is configured
    t_m3_online: float | None = None
    online_mode_label = "미측정 (API 키 미설정 — 오프라인 폴백 자동 전환)"
    has_key = bool(
        os.getenv("ANTHROPIC_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    if has_key:
        t0 = time.perf_counter()
        online_plan = generate_strategy_plan(
            summary=summary, output_path=strategy_path, offline=False
        )
        t_m3_online = time.perf_counter() - t0
        online_mode_label = (
            f"{t_m3_online:.4f}초 ({online_plan.execution_mode}, "
            f"verified {online_plan.verified_count}/{online_plan.total_strategies})"
        )
        strategy_plan = online_plan

    # M4: Executive HTML Report Generation
    t0 = time.perf_counter()
    generate_executive_report(
        summary=summary, strategy_plan=strategy_plan, output_path=report_path
    )
    t_m4 = time.perf_counter() - t0

    total_auto_sec = t_m1 + t_m2 + t_m3_offline + t_m4
    reduction_pct = (
        (MANUAL_BASELINE_SECONDS - total_auto_sec) / MANUAL_BASELINE_SECONDS
    ) * 100.0
    speedup = MANUAL_BASELINE_SECONDS / total_auto_sec if total_auto_sec > 0 else 0.0

    # Manual breakdown (Total 6.0 hours = 21,600s)
    manual_m1 = 9000.0   # 2.5h: 다중 파일 인코딩 복구 및 엑셀 피벗 취합
    manual_m2 = 5400.0   # 1.5h: 저성과·고할인·MoM 급락 구간 수동 필터링
    manual_m3 = 3600.0   # 1.0h: 원인 진단 및 영업 전략 초안 작성
    manual_m4 = 3600.0   # 1.0h: 임원 보고용 PPT/문서 편집

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    doc_lines = [
        "# BENCHMARK.md — 파이프라인 성능 및 효율 개선 측정 리포트",
        "",
        f"- **측정 일시**: {now_utc}",
        f"- **실행 환경**: Python `{platform.python_version()}` · `{platform.system()} {platform.release()}`",
        f"- **입력 데이터**: `Sample - Superstore.csv` ({validation_report['total_rows']:,}행) + `monthly_targets.csv` ({len(targets_df) if targets_df is not None else 0:,}행)",
        f"- **검증 상태**: M3 Grounding Verified `{strategy_plan.verified_count}/{strategy_plan.total_strategies}` (`{strategy_plan.overall_grounding_verified}`)",
        "",
        "---",
        "",
        "## 1. 수작업(As-Is) vs AI 에이전트 자동화(To-Be) 효율 비교",
        "",
        "| 단계 (Module) | 수작업 기준 (As-Is, 6시간) | 자동화 실측 (To-Be, 초) | 단축률 (%) | 비고 |",
        "|---|---:|---:|---:|---|",
        f"| **M1. 데이터 수집·인코딩·정제** | 9,000.00초 (2.5시간) | **{t_m1:.4f}초** | {((manual_m1 - t_m1) / manual_m1 * 100):.4f}% | `cp1252` 폴백 + 9,994행 검증 |",
        f"| **M2. KPI 집계·3중 저성과 탐지** | 5,400.00초 (1.5시간) | **{t_m2:.4f}초** | {((manual_m2 - t_m2) / manual_m2 * 100):.4f}% | 월별/권역/소분류 + JSON 저장 |",
        f"| **M3. AI 전략 수립 & 환각 검증** | 3,600.00초 (1.0시간) | **{t_m3_offline:.4f}초** | {((manual_m3 - t_m3_offline) / manual_m3 * 100):.4f}% | 오프라인 규칙 모드 + `verify_grounding` |",
        f"| **M4. 임원 보고서(HTML/PDF) 생성** | 3,600.00초 (1.0시간) | **{t_m4:.4f}초** | {((manual_m4 - t_m4) / manual_m4 * 100):.4f}% | `@media print` 5개 섹션 보고서 |",
        f"| **전체 합계 (End-to-End)** | **21,600.00초 (6.0시간)** | **{total_auto_sec:.4f}초** | **{reduction_pct:.4f}%** | **약 {speedup:,.1f}배 속도 향상** |",
        "",
        f"- **M3 온라인 LLM 모드 측정**: {online_mode_label}",
        "",
        "---",
        "",
        "## 2. 재현 명령어",
        "```bash",
        "python scripts/run_benchmark.py",
        "```",
    ]

    out_doc = Path(benchmark_doc_path)
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text("\n".join(doc_lines) + "\n", encoding="utf-8")

    return {
        "m1_seconds": round(t_m1, 4),
        "m2_seconds": round(t_m2, 4),
        "m3_offline_seconds": round(t_m3_offline, 4),
        "m3_online_seconds": round(t_m3_online, 4) if t_m3_online is not None else None,
        "m4_seconds": round(t_m4, 4),
        "total_seconds": round(total_auto_sec, 4),
        "manual_baseline_seconds": MANUAL_BASELINE_SECONDS,
        "reduction_pct": round(reduction_pct, 4),
        "speedup_x": round(speedup, 1),
        "benchmark_doc_path": str(out_doc),
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Benchmark M1->M2->M3->M4 pipeline and update docs/BENCHMARK.md."
    )


if __name__ == "__main__":
    _build_cli_parser().parse_args()
    metrics = run_benchmark()
    print(
        f"Benchmark complete -> {metrics['benchmark_doc_path']}\n"
        f"M1={metrics['m1_seconds']}s | M2={metrics['m2_seconds']}s | "
        f"M3(offline)={metrics['m3_offline_seconds']}s | M4={metrics['m4_seconds']}s | "
        f"Total={metrics['total_seconds']}s (vs 21,600s manual, "
        f"{metrics['reduction_pct']}% reduced, {metrics['speedup_x']}x faster)"
    )
