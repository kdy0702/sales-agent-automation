---
description: M2 분석 코어 실행 — 월별 추이, 목표 달성률, 3중 저성과 구간을 계산해 outputs/analysis_summary.json을 생성합니다.
---

# /analyze-sales — M2 영업성과 분석 워크플로

## 목표
M1 정제 데이터를 기반으로 월별 매출·이익·목표 달성률 추이, Region·Category·Sub-Category별 집계, 그리고 3중 저성과 구간(Target Miss / Margin Erosion / MoM Drop)을 Python으로 계산하여 `outputs/analysis_summary.json`에 저장하고 핵심 결과를 요약합니다.

## 실행 절차
1. `data/monthly_targets.csv`가 없는 경우 `python scripts/generate_targets.py`를 먼저 실행합니다.
2. M1→M2 통합 파이프라인을 실행합니다:
   ```bash
   python -m src.analytics --sales "data/Sample - Superstore.csv" --targets "data/monthly_targets.csv" --output "outputs/analysis_summary.json"
   ```
3. 생성된 `outputs/analysis_summary.json`을 읽고 아래 구조로 요약 보고서를 작성합니다:
   - **전사 핵심 KPI (`overall_kpi`)**: 총매출, 총이익, 이익률, 평균 할인율, 총 주문수, 총 목표매출, 목표 달성률, 분석 기간
   - **권역/카테고리/소분류 성과 (`by_region`, `by_category`, `by_sub_category`)**: 상위·하위 성과 및 적자 품목군
   - **3중 저성과 탐지 요약 (`underperforming_segments.summary_counts`)**:
     - Target Miss (`< 80.0%`) 건수 및 최하위 Top 5 세그먼트
     - Margin Erosion (`Profit < 0` 또는 `Profit_Margin < 5.0% & Discount >= 20.0%`) 해당 Sub-Category 및 상위 적자 세그먼트
     - MoM Drop (`<= -15.0%`) 월별·세그먼트 급락 구간
     - 복합 위기(`multi_flag_critical`, 2개 이상 플래그 동시 해당) 최우선 관리 구간 Top 5

## 엄격 규칙 (Guardrails)
- **수치 환각 금지**: `CLAUDE.md` 규칙에 따라 반드시 `outputs/analysis_summary.json`에 기록된 수치만 인용합니다.
- JSON 내 `null` 값은 `"N/A"`로 표기하며 임의로 `0`이나 추정치를 채우지 않습니다.
- Python 코드를 우회하여 CSV를 직접 암산·추정하지 않습니다.
