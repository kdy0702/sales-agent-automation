---
description: M1 데이터 검증 실행 — Superstore 매출 및 목표 CSV의 스키마, 인코딩, 결측치, 이상치를 검증합니다.
---

# /validate-sales — M1 데이터 검증 워크플로

## 목표
`src/ingestion.py`를 실행하여 입력 CSV 파일의 인코딩, 필수 컬럼 스키마, 날짜 파싱, 결측치(`NaN`), 음수/0 수량, 비정상 할인율(`0` 미만 또는 `1` 초과)을 검증하고 정제 결과 리포트를 요약합니다.

## 실행 절차
1. `data/monthly_targets.csv` 존재 여부를 확인합니다. 파일이 없으면 먼저 아래 명령으로 목표 파일을 생성합니다:
   ```bash
   python scripts/generate_targets.py
   ```
2. M1 검증 CLI를 실행합니다:
   ```bash
   python -m src.ingestion --sales "data/Sample - Superstore.csv" --targets "data/monthly_targets.csv"
   ```
   *(사용자가 별도 경로 인자를 전달한 경우 `--sales`, `--targets` 경로를 대체합니다.)*
3. 출력된 JSON 검증 리포트를 기반으로 아래 항목을 한국어로 보고합니다:
   - 사용된 인코딩 (`sales_report.encoding_used`, `targets_report.encoding_used`)
   - 전체 행 수 / 유효 행 수 / 제거 행 수 (`total_rows`, `valid_rows`, `dropped_rows`)
   - 제거 사유별 건수 (`drop_reasons`: `invalid_order_date`, `missing_values`, `non_positive_quantity`, `invalid_discount`)
   - 경고 목록 (`warnings`)

## 엄격 규칙 (Guardrails)
- **수치 환각 금지**: 반드시 `python -m src.ingestion` 실행 출력 JSON의 값만 인용합니다.
- 필수 컬럼 누락(`MissingRequiredColumnsError`) 발생 시 누락된 컬럼명과 복구 방법을 즉시 안내하고 파이프라인 진행을 중단합니다.
