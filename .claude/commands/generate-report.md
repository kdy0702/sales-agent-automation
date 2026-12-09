---
description: M4 경영진 보고서 생성 — 분석 JSON과 4요소 전략을 바탕으로 경영진 보고용 HTML/PDF 리포트를 생성합니다.
---

# /generate-report — M4 경영진 보고서 생성 워크플로

## 목표
`outputs/analysis_summary.json`(M2)과 전략 도출 결과(M3, 예: `outputs/strategy_proposals.json` 또는 `/propose-strategy` 결과)를 통합하여 경영진이 5분 내 의사결정을 내릴 수 있는 **HTML/PDF 보고서**(`outputs/executive_report.html` 및 가능 시 `.pdf`)를 생성합니다.

## 실행 절차
1. 입력 산출물을 확인합니다:
   - 필수: `outputs/analysis_summary.json` (없으면 `python -m src.analytics` 선행 실행)
   - 선택/권장: M3 전략 결과 (없으면 `/propose-strategy` 절차에 따라 4요소 전략 생성)
2. 보고서는 아래 5개 섹션으로 구성합니다:
   1. **Executive Summary**: 전사 KPI 4대 요약 카드(총매출, 총이익, 이익률, 목표 달성률) 및 데이터 검증 상태(`validation_report`)
   2. **월별 추이 및 권역/카테고리 성과**: `monthly_trend`, `by_region`, `by_category` 표 및 시각화(Plotly 또는 SVG/Canvas 차트)
   3. **3중 저성과 진단 (Risk Deep-Dive)**:
      - Target Miss (`< 80%`) 요약
      - Margin Erosion (`Profit < 0` 또는 `Margin < 5% & Discount >= 20%`) 적자 Sub-Category (`Tables`, `Bookcases`, `Supplies`, `Machines` 등 JSON 실측 기준)
      - MoM Drop (`<= -15%`) 및 복합 위기(`multi_flag_critical`) Top 구간
   4. **핵심 영업 개선 전략 (4요소 매트릭스)**: 대상 · 원인 · 실행 액션 · 기대효과 표
   5. **데이터 신뢰성 및 검증 부록**: M1 인코딩·결측·이상치 처리 요약 및 `pytest -v` 통과 상태
3. `outputs/executive_report.html` 파일을 생성합니다. PDF 변환 도구(예: headless Chromium / WeasyPrint 등)가 환경에 설치되어 있는 경우 `outputs/executive_report.pdf`도 함께 출력하고, 미설치 시 브라우저 인쇄(`Print to PDF`)용 `@media print` CSS를 포함합니다.

## 엄격 규칙 (Guardrails)
- **수치 환각 금지**: HTML/PDF 내 모든 숫자와 라벨은 `outputs/analysis_summary.json`의 필드 값과 100% 일치해야 합니다.
- 보고서 생성 후 핵심 숫자 대조(총매출, 총이익, 저성과 건수)를 검증한 뒤 결과 파일 경로를 사용자에게 안내합니다.
