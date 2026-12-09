---
description: M3 영업 전략 생성 — outputs/analysis_summary.json을 기반으로 4요소(대상·원인·액션·기대효과) 개선 전략을 도출합니다.
---

# /propose-strategy — M3 AI 영업 전략 수립 워크플로

## 목표
`outputs/analysis_summary.json`에 탐지된 저성과 구간을 대상으로 **4요소(대상 · 원인 · 액션 · 기대효과)** 구조의 실행 가능한 영업 개선 전략을 도출합니다.

## 실행 절차
1. `outputs/analysis_summary.json` 존재 여부를 확인합니다. 파일이 없으면 먼저 `/analyze-sales` (`python -m src.analytics`)를 실행합니다.
2. `outputs/analysis_summary.json`에서 아래 핵심 근거 데이터를 읽습니다:
   - `underperforming_segments.multi_flag_critical` (우선순위 1: 복합 위기 구간)
   - `underperforming_segments.margin_erosion.by_sub_category` 및 `by_region_category_month` (고할인·적자 구간)
   - `underperforming_segments.target_miss` 및 `mom_drop` (목표 미달·급락 구간)
   - `by_region`, `by_category` (전사 맥락 및 비교 기준)
3. 상위 핵심 저성과 대상(최소 3~5개, 복합 위기 및 적자 Sub-Category 필수 포함)별로 아래 **4요소 전략**을 작성하고, 필요 시 `outputs/strategy_proposals.json`(`SPEC.md` 2.3 스키마 준수)으로 저장합니다:
   - **① 대상 (Target)**: `Region / Category / Sub-Category / Year-Month` 및 JSON 기준 실측 수치(`sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `achievement_rate_pct`, `mom_growth_pct`, `flags`)
   - **② 원인 (Root Cause)**: 할인율 과다(`>= 20%`), 목표 대비 수주 부진, 계절성/전월 기저효과 등 JSON 수치에 직접 연결된 구조적 원인
   - **③ 실행 액션 (Action Plan)**: 할인 상한선(Discount Cap) 설정, 번들링/가격 정책 조정, 권역별 파이프라인 리밸런싱 등 즉시 실행 가능한 2~3단계 조치
   - **④ 기대효과 (Expected Impact)**: JSON 기준 현재 수치 대비 목표 개선 방향 및 정량 목표 범위(가정 조건 명시)

## 엄격 규칙 (Guardrails)
- **수치 환각 금지**: 현재 실적 수치(`sales`, `profit`, `discount` 등)는 반드시 `outputs/analysis_summary.json`의 원문을 인용합니다.
- 기대효과는 과거 실측치가 아닌 **"목표 시나리오(가정)"**임을 명확히 구분 표기합니다.
- JSON에 근거가 없는 외부 시장 수치나 가상의 고객 데이터를 지어내지 않습니다.
