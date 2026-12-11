# TRD.md — 시스템 기술 설계 명세 및 입출력 스키마

> 구 [SPEC.md](../SPEC.md)를 대체·현행화한 공식 기술 설계 문서(Technical Requirements Document)입니다.

---

## 1. 시스템 아키텍처 및 모듈 경계 (M1 ~ M5 + GraphRAG)

```text
[Raw CSVs & Policy Knowledge]
  ├─ Data/Sample - Superstore.csv & Data/monthly_erp/sales_2017_01..12.csv
  ├─ Data/monthly_targets.csv (선택 · 미존재 시 M1 동적 산출)
  └─ knowledge_base/*.md (company_culture, discount_policy, regional_playbook, past_turnaround_cases)
        │
        ▼
[M1: src/ingestion.py]
  • utf-8 → utf-8-sig → cp1252 → latin1 인코딩 폴백 및 Linux 대소문자 경로 해석
  • 필수 컬럼 검증, 날짜/결측/수량(<=0)/할인율(<0|>1) 방어 정제
  • 다중/누적 업로드 병합 + 회계 안전 중복 제거(merge_and_deduplicate_sales)
        │
        ▼
[M2: src/analytics.py] ──► outputs/analysis_summary.json
  • 전사/월별/권역/카테고리/세부품목 KPI + 매출가중 할인율 + 단일월 임시목표 플래그
  • 3중 저성과 탐지 (Target Miss <80% / Margin Erosion / MoM Drop <=-15%)
  • 기준 마감월 듀얼 뷰(compute_monthly_closing_view), 적자 드릴다운, What-If 시뮬레이터
        │
        ├──► [M3-RAG & Graph: src/rag.py + src/graph_rag.py]
        │      • 2단계 NVIDIA RAG: nemotron-3.5-embed-1b + nemotron-3.5-rerank-1b (TF-IDF 폴백)
        │      • Neo4j Sales Knowledge Graph: OVERRIDES 규정 우선순위, 다중 홉 적자, CO_PURCHASED_WITH 번들
        │
        ├──► [M3: src/agent.py] ──► outputs/strategy_plan.json
        │      • Pre-LLM 세그먼트별 맞춤 RAG + GraphRAG 컨텍스트 주입
        │      • NVIDIA NIM (nemotron-3.5-lightning-30b-a3b → llama-3.3-70b-instruct) ↔ 오프라인 폴백
        │      • Pydantic v2 강제 + 한/영 역정규화 verify_grounding() + Policy Diff
        │
        ├──► [M4-1: src/report_generator.py] ──► executive_sales_report.html / .pdf
        │      • 마감월 동기화, 인라인 SVG & ReportLab 벡터 차트, <colgroup> 고정 폭 레이아웃
        │      • Playwright → WeasyPrint → xhtml2pdf → ReportLab 다단 폴백
        │
        ├──► [M4-2: src/app.py]
        │      • Streamlit 5-Tab 대시보드 (세션 격리, 필터-AI 디커플링, 드릴다운, What-If, 지식 그래프)
        │
        └──► [M5: src/pipeline.py & scripts/watch_inbox.py & tests/]
               • inbox/ 폴더 감시 무인 파이프라인, pytest 회귀 검증
```

| 모듈 | 담당 파일 / 경로 | 책임 경계 (Scope) | 금지 사항 (Out of Scope) |
|---|---|---|---|
| **M1 (Ingestion & Validation)** | `src/ingestion.py` | CSV 인코딩 폴백, 스키마·이상치 정제, 다중/누적 병합 및 중복 제거, 동적 목표 생성 | KPI 집계, 저성과 판정, LLM 호출 |
| **M2 (Analytics Core)** | `src/analytics.py` | 집계, 3중 저성과 탐지, 마감월 뷰, 가중 할인율, 적자 드릴다운, What-If 시뮬레이션 | LLM 호출, 자연어 전략 창작 |
| **M3-RAG (Policy Retrieval)** | `src/rag.py`, `src/localization.py` | PDF(`pdfplumber`)·MD/TXT 청킹(`[p.N]`), `rapidfuzz` 한/영 엔티티 정합, NVIDIA 2단계 임베딩·리랭킹, TF-IDF 폴백 | 원시 CSV 집계 변경 |
| **M3-Vector (Qdrant Hybrid)** | `src/vector_store.py` | Qdrant Cloud / `:memory:` 벡터 저장, `entity_ids` + `doc_id` payload 저장, 1-Hop GraphRAG 결합 | LLM 기반 CSV 수치 추론 |
| **M3-Graph (Knowledge Graph)** | `src/graph_rag.py` | `OVERRIDES` 규정 충돌 해소, `Region→State→SubCategory` 적자 경로, `CO_PURCHASED_WITH` 실측 번들 추출, Neo4j AuraDB `MERGE` 동기화 | 임의 번들 추측, DB 접속 실패 시 크래시 |
| **M3 (Strategy Agent)** | `src/agent.py` | Pre-LLM RAG/Graph 바인딩, 듀얼 모드 전략 생성, Pydantic v2 검증, 한/영 `verify_grounding` + 사내 내규 준수 검증(`verify_policy_compliance`) | JSON 외 수치 추정·계산 변경 |
| **M4 (Report, Dashboard & Chatbot)** | `src/report_generator.py`, `src/app.py`, `src/chatbot.py` | HTML/PDF(SVG·벡터·한글 CID 폴백), 세일즈 팀원 5-Tab UI + 5번 탭 폐쇄형 내규 챗봇(관리자 토글 시 6번 그래프 탭) | 공유 `outputs/` 웹 덮어쓰기, 임의 규정 창작 |
| **M5 (Orchestration & QA)** | `src/pipeline.py`, `scripts/*.py`, `tests/*.py` | CLI/폴더 감시 자동화, 벤치마크, `pytest -v` 회귀 검증 | 테스트 생략·수치 하드코딩 |

---

## 2. Neo4j Knowledge Graph 스키마 및 Hybrid GraphRAG 설계

### 2.1 노드 및 관계 정의
- **노드 레이블**:
  - `(:Region {name})` — 영업 권역 (`Central`, `East`, `South`, `West`)
  - `(:State {name, region})` — 주요 적자 주 (`Texas`, `Illinois` 등)
  - `(:Category {name})` — 대분류 (`Furniture`, `Office Supplies`, `Technology`)
  - `(:SubCategory {name, category, sales, profit, avg_discount_pct})` — 세부 품목
  - `(:PolicyClause {id, doc_name, section_title, max_discount_pct, priority})` — 사내 정책 조항
  - `(:CulturePrinciple {doc_name, title})` — 조직문화 3원칙 (`company_culture.md`)
- **관계 타입**:
  - `(:Region)-[:HAS_STATE]->(:State)`
  - `(:State)-[:LOSS_IN {sales, profit, avg_discount_pct, order_count}]->(:SubCategory)`
  - `(:SubCategory)-[:IN_CATEGORY]->(:Category)`
  - `(:SubCategory)-[:CO_PURCHASED_WITH {co_orders, partner_total_profit, partner_avg_profit}]->(:SubCategory)` — 동일 `Order ID` 내 실측 흑자 공동구매
  - `(:PolicyClause)-[:GOVERNS]->(:Category)`
  - `(:PolicyClause)-[:OVERRIDES {reason}]->(:PolicyClause)` — 예: `q4_profit_guideline.md (10%)` → `discount_policy.md (15%)`
  - `(:PolicyClause)-[:ALIGNED_WITH]->(:CulturePrinciple)`

### 2.2 듀얼 실행 모드 (`src/graph_rag.py`)
1. `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`가 설정되고 `sync_neo4j=True` 또는 연결 확인 시 Neo4j AuraDB에 idempotent `MERGE` 동기화 후 **`neo4j_live`** 모드로 동작합니다.
2. 환경변수 미설정 또는 네트워크/인증 실패 시 예외를 삼키고 즉시 **`in_memory_knowledge_graph`** 모드로 폴백해 LLM 컨텍스트와 Plotly 그래프 뷰를 동일하게 제공합니다.

---

## 3. 입출력 JSON 스키마 (M1 ~ M3)

### 3.1 M1 검증 리포트 스키마 (`validation_report`)
```json
{
  "total_rows": 9994,
  "valid_rows": 9994,
  "dropped_rows": 0,
  "warnings": ["Sales CSV decoded using fallback encoding 'cp1252' instead of 'utf-8'."],
  "sales_report": {
    "source_file": "Data/Sample - Superstore.csv",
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
    "source_file": "Data/monthly_targets.csv",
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

### 3.2 M2 출력 JSON 스키마 (`outputs/analysis_summary.json`)
- `metadata`: `generated_at` (ISO-8601 UTC), `currency` (`"USD"`), `targets_auto_generated`, `single_month_provisional_target`, `thresholds` (`target_achievement_min_pct`, `margin_erosion_profit_lt`, `margin_erosion_margin_lt_pct`, `margin_erosion_discount_gte_pct`, `mom_drop_lte_pct`)
- `validation_report`: M1 검증 리포트 객체
- `overall_kpi`: `total_sales`, `total_profit`, `overall_profit_margin_pct`, `avg_discount_pct`, `weighted_avg_discount_pct`, `total_orders`, `total_quantity`, `total_target_sales`, `overall_achievement_rate_pct`, `monthly_avg_sales`, `monthly_avg_profit`, `date_range` (`start`, `end`, `months_count`)
- `monthly_trend[]`: `year_month`, `sales`, `profit`, `profit_margin_pct`, `avg_discount_pct`, `weighted_avg_discount_pct`, `target_sales`, `achievement_rate_pct`, `mom_growth_pct`, `order_count`, `quantity`, `is_target_miss`, `is_margin_erosion`, `is_mom_drop`
- `by_region[]`, `by_category[]`, `by_region_category[]`, `by_sub_category[]`
- `underperforming_segments`:
  - `target_miss[]`, `margin_erosion` (`by_sub_category`, `by_region_category_month`), `mom_drop` (`monthly_overall`, `by_region_category_month`), `multi_flag_critical[]`, `summary_counts`

### 3.3 M3 전략 출력 스키마 (`outputs/strategy_plan.json`, Pydantic v2 `StrategyPlan`)
- `generated_at`, `execution_mode`, `engine_mode`, `model_name`, `fallback_reason`, `rag_mode`, `prompt_version` (`"v3"`), `overall_grounding_verified`, `verified_count`, `total_strategies`, `executive_diagnosis`
- `strategies[]`: `priority`, `target_segment`, `issue_type` (`Target Miss` | `Margin Erosion` | `MoM Drop`), `root_cause`, `action_plan` (`actions`, `recommended_discount_cap_pct`, `owner`, `expected_sales_recovery`, `expected_profit_recovery`, `expected_impact_summary`), `cited_metrics`, `policy_references[]`, `grounding_verified`, `grounding_details[]`

---

## 4. 예외 처리 및 방어 규칙

| 예외 상황 | 탐지 모듈 | 처리 정책 |
|---|---|---|
| 파일 미존재 | M1 | `FileNotFoundError` 명시적 발생 (대시보드는 웰컴 화면 안내로 폴백) |
| CSV 인코딩 오류 (`utf-8` 실패) | M1 | `utf-8` → `utf-8-sig` → `cp1252` → `latin1` 순차 폴백, `warnings` 기록 |
| 필수 컬럼 누락 | M1 | `MissingRequiredColumnsError` 발생 및 누락 컬럼 목록 명시 |
| `Order Date` 파싱 불가 / 결측치(`NaN`) | M1 | 해당 행만 제거(`drop_reasons` 카운트), 경고 추가, 파이프라인 크래시 방지 |
| 비정상 수량(`<= 0`) / 할인율(`< 0` 또는 `> 1`) | M1 | 해당 행 제거 및 `drop_reasons`·`warnings` 기록 |
| 다중 업로드 중 복수 행 주문(`Row ID` 부재) | M1 | `Order ID + Product ID + Sales + Quantity + Discount + Profit` 전체 일치 시에만 중복 제거 |
| 전처리 후 유효 데이터 0건 | M2 | 빈 집계 리스트와 `null` 비율로 안전 반환 (크래시 금지) |
| `Target_Sales == 0` / `Sales == 0` / `prev_sales == 0` | M2 | `ZeroDivisionError` 방어 (`None` → JSON `null`), `zero_target_skipped_count` 기록 |
| `NaN` / `Infinity` 직렬화 위험 | M2 | `_sanitize_for_json` 전처리 후 `json.dump(..., allow_nan=False)` 강제 |
| NVIDIA NIM / Neo4j 타임아웃·미연결 | M3 / Graph | 즉시 오프라인 규칙 엔진 / TF-IDF / 인메모리 지식 그래프로 폴백 (무중단 보장) |

---

## 5. 환경 변수 및 Secrets 설정

```toml
# .env 또는 Streamlit Cloud Settings -> Secrets
NVIDIA_API_KEY = "nvapi-..."

# Qdrant Cloud 연동 시 추가 (미설정 시 Qdrant :memory: 모드로 자동 실행)
QDRANT_URL = "https://xxxxxxxx-xxxx.aws.cloud.qdrant.io"
QDRANT_API_KEY = "your-qdrant-api-key"
QDRANT_COLLECTION = "sales_policy_chunks"

# Neo4j AuraDB Free 연동 시 추가 (미설정 시 인메모리 지식 그래프로 자동 작동)
NEO4J_URI = "neo4j+s://xxxxxxxx.databases.neo4j.io"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "your-auradb-password"
NEO4J_DATABASE = "neo4j"
```
