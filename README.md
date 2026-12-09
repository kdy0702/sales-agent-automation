# AI 영업성과 분석 에이전트 (Sales Performance Intelligence Agent)

> **Superstore 매출·목표 데이터를 Python(M1~M2)으로 100% 결정론적 검증·집계한 뒤, 환각 검증(`verify_grounding`)이 결합된 AI 전략 에이전트(M3)와 임원 보고서·인터랙티브 대시보드(M4)까지 한 번에 자동화하는 기업 월간 영업성과 분석 시스템입니다.**

---

## 1. 3줄 원클릭 실행 (Quickstart)

```bash
pip install -r requirements.txt
pytest -v
streamlit run src/app.py
```

---

## 2. 시스템 아키텍처

```text
[Raw CSVs: Sample - Superstore.csv + monthly_targets.csv]
        │
        ▼
[M1: src/ingestion.py]
  • utf-8 → cp1252 → latin1 인코딩 자동 폴백
  • 필수 컬럼 검증 + 날짜/결측/음수 수량/비정상 할인율 방어 정제
        │
        ▼
[M2: src/analytics.py] ──► outputs/analysis_summary.json
  • 월별/권역/카테고리/소분류/권역×카테고리 집계
  • 3중 저성과 탐지 (Target Miss <80% / Margin Erosion / MoM Drop <=-15%)
        │
        ├──► [M3: src/agent.py] ──► outputs/strategy_plan.json
        │      • 듀얼 모드: Anthropic·Gemini API(v3 프롬프트) ↔ 오프라인 규칙 기반 폴백
        │      • Pydantic v2 스키마 강제 + verify_grounding() 수치 환각 검증
        │
        ├──► [M4-1: src/report_generator.py] ──► outputs/executive_sales_report.html & .pdf
        │      • 경영진 5대 섹션 HTML + PDF 보고서 자동 생성 (Playwright/WeasyPrint/ReportLab 폴백)
        │
        ├──► [M4-2: src/app.py]
        │      • Streamlit + Plotly 4-Tab 인터랙티브 대시보드 (자동화 배너, CSV 업로드, PDF 다운로드)
        │
        └──► [통합 자동화: src/pipeline.py & scripts/watch_inbox.py]
               • inbox/ 폴더 CSV 투입 시 M1→M4 무인 실행, processed/·failed/ 자동 분류, 아카이브 PDF 저장
```

---

## 3. 루브릭별 산출물 위치

| 영역 / 루브릭 항목 | 산출물 경로 | 핵심 내용 |
|---|---|---|
| **프로젝트 헌법·규칙** | [CLAUDE.md](CLAUDE.md) | Superstore 스키마, 3중 저성과 판정 기준, 수치 환각 금지 규칙 |
| **모듈 명세·입출력 스키마** | [SPEC.md](SPEC.md) | M1~M5 경계, JSON 입출력 스키마, 예외 처리 정책 |
| **문제 정의 & To-Be KPI** | [docs/PROBLEM_KPI.md](docs/PROBLEM_KPI.md) | 월말 마감 4대 병목 및 정량 KPI 4종 |
| **프롬프트 진화 로그** | [docs/PROMPT_LOG.md](docs/PROMPT_LOG.md) | `v1 → v2 → v3` 진화 비교 및 디버깅·검증 이력 |
| **성능 벤치마크 증빙** | [docs/BENCHMARK.md](docs/BENCHMARK.md) | 수작업(6시간) 대비 M1~M4 자동화 실측 시간·단축률 |
| **팀 R&R 및 트러블슈팅** | [docs/CONTRIBUTION.md](docs/CONTRIBUTION.md) | M1~M5 R&R 매트릭스, PR·트러블슈팅(`TS-001`, `TS-002`) |
| **Claude Code 워크플로** | [.claude/commands/](.claude/commands/) | `validate-sales`, `analyze-sales`, `propose-strategy`, `generate-report` |
| **M1~M2 코어 코드** | [src/ingestion.py](src/ingestion.py), [src/analytics.py](src/analytics.py), [scripts/generate_targets.py](scripts/generate_targets.py) | 인코딩 폴백 검증, 목표치 생성(576행), 3중 저성과 분석 |
| **M3 전략 에이전트** | [src/agent.py](src/agent.py) | Pydantic v2 스키마, 듀얼 모드(LLM/오프라인), `verify_grounding` |
| **M4 보고서·대시보드** | [src/report_generator.py](src/report_generator.py), [src/app.py](src/app.py) | HTML + PDF 보고서 자동 변환, Streamlit + Plotly 4-Tab 대시보드 |
| **통합 파이프라인·폴더 감시** | [src/pipeline.py](src/pipeline.py), [scripts/watch_inbox.py](scripts/watch_inbox.py) | `run_full_pipeline` 원클릭 실행, `inbox/` 감시 데몬(`processed/`·`failed/` 격리) |
| **자동화 테스트 & 벤치마크** | [tests/test_pipeline.py](tests/test_pipeline.py), [tests/test_agent_and_report.py](tests/test_agent_and_report.py), [tests/test_automation.py](tests/test_automation.py), [scripts/run_benchmark.py](scripts/run_benchmark.py) | M1~M4 경계값·환각 검증·PDF·폴더 감시 회귀 테스트 |
| **실행 산출물** | [outputs/analysis_summary.json](outputs/analysis_summary.json), [outputs/strategy_plan.json](outputs/strategy_plan.json), [outputs/executive_sales_report.html](outputs/executive_sales_report.html), [outputs/executive_sales_report.pdf](outputs/executive_sales_report.pdf), [outputs/pipeline_status.json](outputs/pipeline_status.json) | M2 집계 JSON, M3 전략 JSON, M4 HTML/PDF 보고서 & 아카이브, 파이프라인 상태 |

---

## 4. 전체 CLI 파이프라인 개별 실행

```bash
# 1. 월간 목표 매출 데이터 생성 (data/monthly_targets.csv)
python scripts/generate_targets.py

# 2. M1 데이터 검증 + M2 분석 JSON 생성 (outputs/analysis_summary.json)
python -m src.analytics

# 3. M3 AI 영업 전략 생성 (오프라인 폴백 강제: --offline, API 키 설정 시 자동 온라인 호출)
python -m src.agent --offline

# 4. M4-1 임원 보고서 HTML & PDF 생성
python -m src.report_generator --pdf outputs/executive_sales_report.pdf

# 5. 통합 파이프라인 단독 실행 (M1→M4 일괄 실행 + 아카이브 PDF + pipeline_status.json)
python -m src.pipeline --input "data/Sample - Superstore.csv"

# 6. inbox/ 폴더 감시 자동화 데몬 실행 (CSV 투입 시 자동 분석·PDF 생성 후 processed/ 이동)
python scripts/watch_inbox.py          # 상시 폴링 감시 (2초 간격)
python scripts/watch_inbox.py --once   # 현재 inbox/ 파일 1회 처리 후 종료

# 7. 전체 파이프라인 벤치마크 측정 및 docs/BENCHMARK.md 갱신
python scripts/run_benchmark.py
```

- **듀얼 모드 안내**: `ANTHROPIC_API_KEY` 또는 `GEMINI_API_KEY` 환경변수가 설정되어 있으면 `src/agent.py`가 v3 프롬프트로 LLM을 호출하고, 키가 없거나 API 오류가 발생하면 자동으로 동일한 Pydantic 스키마의 오프라인 규칙 기반 전략 생성기로 폴백합니다.
