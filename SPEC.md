# SPEC.md — 시스템 모듈 명세 및 입출력 스키마

## 1. 시스템 아키텍처 및 모듈 경계 (M1 ~ M5)

```text
[Raw CSVs]
  ├─ data/Sample - Superstore.csv
  └─ data/monthly_targets.csv
        │
        ▼
[M1: src/ingestion.py] ──► 정제된 DataFrame + Validation Report dict
        │
        ▼
[M2: src/analytics.py] ──► outputs/analysis_summary.json (표준 분석 JSON)
        │
        ├──► [M3: AI Strategy Engine (.claude/commands/propose-strategy.md)]
        │         └─► outputs/strategy_proposals.json (4요소 전략)
        │
        └──► [M4: Report & Dashboard (.claude/commands/generate-report.md / Streamlit)]
                  └─► outputs/executive_report.html / .pdf
        │
[M5: Orchestration & QA] ──► Claude Code Workflows (.claude/commands/) + pytest (tests/test_pipeline.py)
```

| 모듈 | 담당 파일 / 경로 | 책임 경계 (Scope) | 금지 사항 (Out of Scope) |
|---|---|---|---|
| **M1 (Ingestion & Validation)** | `src/ingestion.py` | CSV 인코딩 폴백 로드, 필수 컬럼 검증, 날짜/숫자 파싱, 결측치·이상치 방어 제거, 검증 리포트 생성 | KPI 집계, 저성과 판정, LLM 호출 |
| **M2 (Analytics Core)** | `src/analytics.py` | 월별/Region/Category/Sub-Category 집계, 3중 저성과 탐지, NaN-free JSON(`outputs/analysis_summary.json`) 저장 | 원시 CSV 직접 파싱 우회, 자연어 전략 창작 |
| **M3 (Strategy Generator)** | `.claude/commands/propose-strategy.md` (2차 Python/LLM 확장 예정) | `outputs/analysis_summary.json`만을 입력으로 받아 4요소(대상·원인·액션·기대효과) 전략 도출 | JSON 외 수치 추정·계산 변경 |
| **M4 (Report & Dashboard)** | `.claude/commands/generate-report.md` (2차 Streamlit/HTML 확장 예정) | 분석 JSON + 전략 결과를 시각화(Plotly/HTML/PDF/Streamlit)하여 경영진 보고서 출력 | 임의 지표 재계산 |
| **M5 (Workflow & QA)** | `.claude/commands/*.md`, `tests/test_pipeline.py` | 워크플로 오케스트레이션, 경계값/예외 회귀 테스트(`pytest -v`) | 테스트 생략·수치 하드코딩 |

---

## 2. 입출력 스키마

### 2.1 M1 검증 리포트 스키마 (`validation_report`)
```json
{
  "total_rows": 9994,
  "valid_rows": 9994,
  "dropped_rows": 0,
  "warnings": ["Sales CSV decoded using fallback encoding 'cp1252' instead of 'utf-8'."],
  "sales_report": {
    "source_file": "data/Sample - Superstore.csv",
    "encoding_used": "cp1252",
    "total_rows": 9994,
    "valid_rows": 9994,
    "dropped_rows": 0,
    "drop_reasons": {
      "invalid_order_date": 0,
      "missing_values": 0,
      "non_positive_quantity": 0,
      "invalid_discount": 0
    },
    "warnings": ["..."]
  },
  "targets_report": {
    "source_file": "data/monthly_targets.csv",
    "encoding_used": "utf-8",
    "total_rows": 576,
    "valid_rows": 576,
    "dropped_rows": 0,
    "drop_reasons": {
      "missing_values": 0,
      "negative_target_sales": 0,
      "duplicate_keys_merged": 0
    },
    "warnings": []
  }
}
```

### 2.2 M2 출력 JSON 스키마 (`outputs/analysis_summary.json`)
- `metadata`: `generated_at` (ISO-8601 UTC), `currency` (`"USD"`), `thresholds` (`target_achievement_min_pct`, `margin_erosion_profit_lt`, `margin_erosion_margin_lt_pct`, `margin_erosion_discount_gte_pct`, `mom_drop_lte_pct`)
- `validation_report`: M1 검증 리포트 객체
- `overall_kpi`: `total_sales`, `total_profit`, `overall_profit_margin_pct`, `avg_discount_pct`, `total_orders`, `total_quantity`, `total_target_sales`, `overall_achievement_rate_pct`, `date_range` (`start`, `end`, `months_count`)
- `monthly_trend[]`: `year_month`, `sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `target_sales`, `achievement_rate_pct`, `mom_growth_pct`, `order_count`, `quantity`, `is_target_miss`, `is_margin_erosion`, `is_mom_drop`
- `by_region[]`: `region`, `sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `order_count`, `quantity`, `sales_share_pct`, `target_sales`, `achievement_rate_pct`, `is_target_miss`, `is_margin_erosion`
- `by_category[]`: `category`, `sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `order_count`, `quantity`, `sales_share_pct`, `target_sales`, `achievement_rate_pct`, `is_target_miss`, `is_margin_erosion`
- `by_sub_category[]`: `category`, `sub_category`, `sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `order_count`, `quantity`, `sales_share_pct`, `is_margin_erosion` (이익 오름차순)
- `underperforming_segments`:
  - `target_miss[]`: `year_month`, `region`, `category`, `sales`, `target_sales`, `achievement_rate_pct`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `prev_sales`, `mom_growth_pct`, `order_count`, `quantity`, `flags[]`, `flag_count`
  - `margin_erosion`: `{ "by_sub_category": [...], "by_region_category_month": [...] }`
  - `mom_drop`: `{ "monthly_overall": [...], "by_region_category_month": [...] }`
  - `multi_flag_critical[]`: `flag_count >= 2` 세그먼트 목록 (`flag_count` 내림차순, `profit` 오름차순)
  - `summary_counts`: `target_miss_count`, `margin_erosion_sub_category_count`, `margin_erosion_segment_count`, `mom_drop_monthly_count`, `mom_drop_segment_count`, `multi_flag_critical_count`, `zero_target_skipped_count`

### 2.3 M3 전략 출력 스키마 (4요소 구조)
```json
{
  "generated_from": "outputs/analysis_summary.json",
  "strategies": [
    {
      "priority": 1,
      "target": { "scope": "Sub-Category | Region-Category-Month", "identifier": "..." },
      "evidence_metrics": { "sales": 0.0, "profit": 0.0, "profit_margin_pct": 0.0, "avg_discount_pct": 0.0 },
      "root_cause": "JSON 수치에 근거한 원인 진단",
      "action_plan": ["구체적 실행 항목 1", "구체적 실행 항목 2"],
      "expected_impact": "기준 지표 대비 목표 개선 범위 및 검증 방법"
    }
  ]
}
```

---

## 3. 예외 처리 및 방어 규칙

| 예외 상황 | 탐지 모듈 | 처리 정책 |
|---|---|---|
| 파일 미존재 | M1 | `FileNotFoundError` 명시적 발생 |
| CSV 인코딩 오류 (`utf-8` 실패) | M1 | `utf-8` → `utf-8-sig` → `cp1252` → `latin1` 순차 폴백, `warnings` 기록 |
| 필수 컬럼 누락 | M1 | `MissingRequiredColumnsError` 발생 및 누락 컬럼 목록 명시 |
| `Order Date` 파싱 불가 / 결측치(`NaN`) | M1 | 해당 행만 제거(`drop_reasons` 카운트), 경고 추가, 파이프라인 크래시 방지 |
| 비정상 수량(`<= 0`) / 할인율(`< 0` 또는 `> 1`) | M1 | 해당 행 제거 및 `drop_reasons`·`warnings` 기록 |
| 전처리 후 유효 데이터 0건 | M2 | 빈 집계 리스트와 `null` 비율로 안전 반환 (크래시 금지) |
| `Target_Sales == 0` / `Sales == 0` / `prev_sales == 0` | M2 | `ZeroDivisionError` 방어 (`None` → JSON `null`), `zero_target_skipped_count` 기록 |
| `NaN` / `Infinity` 직렬화 위험 | M2 | `_sanitize_for_json` 전처리 후 `json.dump(..., allow_nan=False)` 강제 |

---

## 4. 성공 기준 (KPI 4종)
상세 정의는 [`docs/PROBLEM_KPI.md`](docs/PROBLEM_KPI.md)를 따릅니다.
1. **월말 마감 리드타임 단축**: 수작업 수일 → **5분 이내** 자동 파이프라인 완료
2. **저성과 구간 탐지 정밀도**: 누락 0건, 3중 기준 **100% 결정론적 탐지** (경계값 pytest 검증)
3. **수치 환각률(Hallucination Rate)**: 보고서·전략 내 임의 생성/오류 수치 **0%**
4. **의사결정 실행 전환율**: 진단 대상 세그먼트 100%에 대해 **4요소(대상·원인·액션·기대효과) 전략 매핑**
