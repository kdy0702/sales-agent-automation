# Superstore Sales Pulse (Enterprise Sales Intelligence & Policy Copilot)

> **Superstore 매출·목표 데이터를 Python(M1~M2)으로 100% 결정론적 검증·집계한 뒤, 2단계 NVIDIA RAG + Neo4j Sales Knowledge Graph + 수치 환각 검증(`verify_grounding`)이 결합된 AI 전략 에이전트(M3)와 임원 보고서·5-Tab 대시보드(M4)까지 한 번에 자동화하는 기업 월간 영업성과 분석 시스템입니다.**

---

## 1. 3줄 원클릭 실행 (Quickstart)

```bash
pip install -r requirements.txt
pytest -v
streamlit run src/app.py
```

### 환경 변수 / Streamlit Secrets (선택)
- `NVIDIA_API_KEY`: NVIDIA Build NIM Live AI (`nemotron-3.5-lightning-30b-a3b`) 및 2단계 RAG (`nemotron-3.5-embed-1b` + `nemotron-3.5-rerank-1b`) 활성화 (미설정 시 오프라인 규칙·TF-IDF 자동 폴백)
- `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`: Neo4j AuraDB Free 실시간 지식 그래프 동기화 (미설정 시 인메모리 지식 그래프 자동 폴백)
- `QDRANT_URL`, `QDRANT_API_KEY` *(선택)*: Qdrant Cloud 벡터 DB 연동 (미설정 시 내장 Qdrant `:memory:` 하이브리드 모드로 자동 실행)

---

## 2. 시스템 아키텍처

```text
[Raw CSVs: Sample - Superstore.csv / monthly_erp/*.csv + monthly_targets.csv]
        │
        ▼
[M1: src/ingestion.py]
  • utf-8 → utf-8-sig → cp1252 → latin1 인코딩 폴백 + 다중/누적 월별 병합 & 중복 제거
  • 필수 컬럼 검증 + 날짜/결측/음수 수량/비정상 할인율 방어 정제
        │
        ▼
[M2: src/analytics.py] ──► outputs/analysis_summary.json
  • 3중 저성과 탐지 (목표 미달 <80% / 할인 수익성 악화 / 전월 대비 급락 <=-15%)
  • 기준 마감월 듀얼 뷰, 매출가중 할인율, 주·고객군·최대 적자 주문 드릴다운, What-If 시뮬레이터
        │
        ├──► [M3-RAG & Graph: src/rag.py + src/vector_store.py + src/graph_rag.py]
        │      • PDF/MD 정책 수집(pdfplumber [p.N] 청킹) + rapidfuzz 한/영 엔티티 정합
        │      • 2단계 NVIDIA RAG + Qdrant(Cloud/:memory:) entity_ids → Neo4j Hybrid GraphRAG
        │      • OVERRIDES 규정 우선순위, 다중 홉 적자, CO_PURCHASED_WITH 실측 번들
        │
        ├──► [M3: src/agent.py] ──► outputs/strategy_plan.json
        │      • NVIDIA NIM (Live AI) ↔ 오프라인 규칙 기반 폴백
        │      • Pydantic v2 스키마 강제 + 한/영 verify_grounding() 수치 환각 검증
        │
        ├──► [M4-1: src/report_generator.py] ──► outputs/executive_sales_report.html & .pdf
        │      • 경영진 5대 섹션 HTML + PDF (SVG·ReportLab 벡터 차트, 마감월 동기화)
        │
        ├──► [M4-2: src/app.py & src/chatbot.py]
        │      • Superstore Sales Pulse 4-Tab 워크스페이스 + 첫 화면 우측 상시 도킹 세일즈 어시스턴트 챗봇 (관리자 토글 시 지식 그래프 5번 탭)
        │      • Qdrant + Neo4j 백엔드 내규 가드레일(verify_policy_compliance) 및 임의 답변 차단 챗봇
        │
        └──► [통합 자동화: src/pipeline.py & scripts/watch_inbox.py]
               • inbox/ 폴더 CSV 투입 시 M1→M4 무인 실행, processed/·failed/ 자동 분류
```

---

## 3. 문서 및 산출물 위치 (루브릭 매핑)

| 영역 / 루브릭 항목 | 산출물 경로 | 핵심 내용 |
|---|---|---|
| **제품 요구사항 정의서 (PRD)** | [docs/PRD.md](docs/PRD.md) | 월말 마감 4대 병목, To-Be KPI 4종, 페르소나, 기능/비기능 요구사항 |
| **기술 설계 명세서 (TRD)** | [docs/TRD.md](docs/TRD.md) | M1~M5 모듈 경계, Neo4j Graph 스키마, 입출력 JSON 스키마, 예외 처리 |
| **프로젝트 헌법·규칙** | [CLAUDE.md](CLAUDE.md) | Superstore 스키마, 3중 저성과 판정 기준, 수치 환각 금지 규칙 |
| **프롬프트 진화 로그** | [docs/PROMPT_LOG.md](docs/PROMPT_LOG.md) | `v1 → v2 → v3` 진화 비교 및 디버깅·검증 이력 |
| **성능 벤치마크 증빙** | [docs/BENCHMARK.md](docs/BENCHMARK.md) | 수작업(6시간) 대비 M1~M4 자동화 실측 시간·단축률 |
| **팀 R&R 및 트러블슈팅** | [docs/CONTRIBUTION.md](docs/CONTRIBUTION.md) | M1~M5 R&R 매트릭스, PR·트러블슈팅(`TS-001`, `TS-002`) |
| **사내 정책·조직문화 KB** | [knowledge_base/](knowledge_base/), [demo_files/](demo_files/) | 조직문화·할인규정·권역플레이북·턴어라운드사례·번들가이드·반론스크립트·승인SOP·고객군가이드(8종) + Q4 PDF/MD 지침 |
| **Claude Code 워크플로** | [.claude/commands/](.claude/commands/) | `validate-sales`, `analyze-sales`, `propose-strategy`, `generate-report` |
| **M1~M2 코어 코드** | [src/ingestion.py](src/ingestion.py), [src/analytics.py](src/analytics.py), [scripts/generate_targets.py](scripts/generate_targets.py), [scripts/split_monthly_erp.py](scripts/split_monthly_erp.py) | 인코딩 폴백 검증, 월별 누적 병합, 목표치 생성, 3중 저성과·드릴다운·What-If |
| **M3 에이전트·RAG·Neo4j** | [src/agent.py](src/agent.py), [src/rag.py](src/rag.py), [src/vector_store.py](src/vector_store.py), [src/graph_rag.py](src/graph_rag.py) | PDF/MD RAG, Qdrant+Neo4j `entity_ids` Hybrid GraphRAG, `rapidfuzz` 엔티티 정합, `verify_grounding` |
| **M4 보고서·대시보드·챗봇** | [src/report_generator.py](src/report_generator.py), [src/app.py](src/app.py), [src/chatbot.py](src/chatbot.py) | HTML/PDF(한글 폰트 내장), Superstore Sales Pulse 4-Tab + 첫 화면 우측 상시 챗봇 |
| **통합 파이프라인·폴더 감시** | [src/pipeline.py](src/pipeline.py), [scripts/watch_inbox.py](scripts/watch_inbox.py) | `run_full_pipeline` 원클릭 실행, `inbox/` 감시 데몬 |
| **자동화 테스트 & 벤치마크** | [tests/test_pipeline.py](tests/test_pipeline.py), [tests/test_agent_and_report.py](tests/test_agent_and_report.py), [tests/test_automation.py](tests/test_automation.py), [tests/test_monthly_and_rag.py](tests/test_monthly_and_rag.py), [tests/test_p0_p3_upgrades.py](tests/test_p0_p3_upgrades.py), [tests/test_graph_rag_and_docs.py](tests/test_graph_rag_and_docs.py) | M1~M4·RAG·Neo4j·보고서 레이아웃 전체 회귀 테스트 |

---

## 4. 전체 CLI 파이프라인 개별 실행

```bash
# 1. 월간 목표 매출 데이터 생성 (Data/monthly_targets.csv) & 2017 월별 ERP 분할
python scripts/generate_targets.py
python scripts/split_monthly_erp.py

# 2. M1 데이터 검증 + M2 분석 JSON 생성 (outputs/analysis_summary.json)
python -m src.analytics

# 3. M3 AI 영업 전략 생성 (오프라인 폴백 강제: --offline)
python -m src.agent --offline

# 4. M4-1 임원 보고서 HTML & PDF 생성
python -m src.report_generator --pdf outputs/executive_sales_report.pdf

# 5. 통합 파이프라인 단독 실행 (M1→M4 일괄 실행 + 아카이브 PDF + pipeline_status.json)
python -m src.pipeline --input "Data/Sample - Superstore.csv"

# 6. inbox/ 폴더 감시 자동화 데몬 실행
python scripts/watch_inbox.py --once

# 7. 전체 파이프라인 벤치마크 측정 및 docs/BENCHMARK.md 갱신
python scripts/run_benchmark.py
```
