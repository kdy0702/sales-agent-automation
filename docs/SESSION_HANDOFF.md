# SESSION_HANDOFF — Superstore Sales Pulse 세션 인수인계 문서

> **목적**: 개발 PC에서 진행해 온 작업 맥락, 설계 철학, UI/UX 선호, 검증 상태를 시연용 노트북의 Antigravity(App/IDE/CLI) 세션으로 **끊김 없이(Seamless)** 이어받기 위한 공식 핸드오프 문서입니다.

---

## 1. 프로젝트 스냅샷 (Current Baseline)
- **서비스명**: **Superstore Sales Pulse** (Enterprise Sales Intelligence & Policy Copilot)
- **GitHub 원격 저장소**: `https://github.com/kdy0702/sales-agent-automation.git` (`main` 브랜치)
- **라이브 웹 배포**: `https://superstore-sales-agent.streamlit.app` (메인 엔트리포인트: `src/app.py`)
- **검증 상태**: `pytest -v` 기준 **65개 테스트 100% 통과** (`test_pipeline.py`, `test_agent_and_report.py`, `test_automation.py`, `test_monthly_and_rag.py`, `test_p0_p3_upgrades.py`, `test_graph_rag_and_docs.py`, `test_hybrid_pdf_qdrant_fuzz.py`, `test_sales_chatbot_and_kb.py`)

---

## 2. 구현 완료된 핵심 아키텍처 (M1 ~ M5 + Hybrid GraphRAG)
| 레이어 | 핵심 파일 | 구현 내용 |
|---|---|---|
| **M1 수집·정제** | [src/ingestion.py](../src/ingestion.py) | 인코딩 4단 폴백(`utf-8`→`utf-8-sig`→`cp1252`→`latin1`), Linux 대소문자 경로 해석, 1~12개월 다중·누적 병합 및 회계 안전 중복 제거(`merge_and_deduplicate_sales`), 목표 매출 미존재 시 이동평균 기반 동적 생성(`ensure_targets_for_sales`) |
| **M2 분석 코어** | [src/analytics.py](../src/analytics.py) | 3중 저성과 탐지(`Target Miss <80%`, `Margin Erosion`, `MoM Drop <=-15%`), `전체 기간 추이` vs `기준 마감월 선택` 듀얼 뷰, 매출 가중 평균 할인율, 주(`State`)·고객군·최대 적자 주문 드릴다운, 할인 상한 What-If 시뮬레이터 |
| **M3-RAG · 정합** | [src/rag.py](../src/rag.py)<br>[src/localization.py](../src/localization.py) | `pdfplumber` PDF 페이지(`p.N`) 청킹 및 `_DOC_CHUNKS_CACHE`, `rapidfuzz` + NFKD 한글 자모 분해 한/영 퍼지 엔티티 정합(`resolve_entity_alias`), NVIDIA 2단계 RAG(`nemotron-3.5-embed-1b` + `nemotron-3.5-rerank-1b` ↔ TF-IDF 폴백) |
| **M3-Vector** | [src/vector_store.py](../src/vector_store.py) | `PolicyVectorStore` 듀얼 모드(`QDRANT_URL` 시 Cloud / 미설정 시 `:memory:` ↔ 로컬 폴백), `entity_ids`·`doc_id` 네임스페이스 업서트 및 1-Hop Graph 결합(`hybrid_search_policy_and_graph`) |
| **M3-Graph** | [src/graph_rag.py](../src/graph_rag.py) | Neo4j AuraDB `MERGE` 동기화(`neo4j_live`) ↔ 인메모리 지식 그래프 폴백, `OVERRIDES`(Q4 10% > 기본 15%) 규정 충돌 해소, `Region→State→SubCategory` 다중 홉 적자 경로, `CO_PURCHASED_WITH` 실측 번들 추출 |
| **M3 AI 전략** | [src/agent.py](../src/agent.py) | NVIDIA NIM(`nemotron-3.5-lightning-30b-a3b` → `llama-3.3-70b-instruct` ↔ 오프라인 폴백), Pydantic v2 `StrategyPlan`, 이중 가드레일(`verify_grounding` + `verify_policy_compliance` 자동 할인상한 보정) |
| **M4 보고서·UI·챗봇** | [src/report_generator.py](../src/report_generator.py)<br>[src/app.py](../src/app.py)<br>[src/chatbot.py](../src/chatbot.py) | 1~2장 맞춤 한글 PDF/HTML 보고서(SVG·ReportLab 벡터 차트, CID 폰트 + `packages.txt` `fonts-nanum`), 4-Tab 워크스페이스 + 첫 화면 우측 상시 도킹 세일즈 어시스턴트 챗봇(Closed-Book 임의 답변 차단), 좌측 관리자 진단 배지 패널 |
| **M5 자동화** | [src/pipeline.py](../src/pipeline.py)<br>[scripts/watch_inbox.py](../scripts/watch_inbox.py) | 원클릭 통합 파이프라인 & `inbox/` 폴더 감시 데몬(`processed/`·`failed/` 자동 분류) |

---

## 3. 반드시 유지해야 할 UI/UX 및 기획 원칙 (Do Not Regress!)
다음은 여러 차례의 사용자 피드백을 거쳐 확정된 디자인·기획 규칙입니다. 추후 수정 시 **절대 임의로 되돌리지 마세요**:

1. **기획 철학 (조직문화 & 사일로 타파)**
   - 단순 수치 대시보드가 아니라, **세일즈 팀 간 사일로(Silo)화 방지 · 개인 노하우의 조직 학습(Organizational Learning) · 단기 출혈 할인을 배제하는 단일 방향성과 건강한 기업문화 구축**이 핵심 목적입니다.
   - `knowledge_base/` **8종 아카이브**(`company_culture.md`, `discount_policy.md`, `regional_playbook.md`, `past_turnaround_cases.md`, `bundle_and_pricing_guide.md`, `objection_handling_scripts.md`, `approval_and_contract_sop.md`, `customer_segment_guide.md`)와 `demo_files/q4_profit_guideline.pdf/.md`를 진실의 원천(Source of Truth)으로 사용합니다.
2. **실무자(세일즈 팀원) 화면 깔끔하게 유지 (Clutter 제거 완료)**
   - 초기 웰컴 화면의 `시작 안내(STEP 01~03)` 카드, 웰컴 업로더 하단의 길다란 `필수 컬럼` 노출(→ 업로더 `?` 도움말 툴팁으로 이동 완료), 챗봇 헤더의 서브타이틀과 우측 `사내 내규 코치` 태그 배지는 사용자 요청으로 **의도적으로 삭제**했습니다.
   - 상단 헤더의 중복 PDF/HTML 다운로드 버튼도 **4번 탭으로 일원화해 삭제**했습니다.
   - 일반 사용자 사이드바에는 **사내 규정 업로더를 노출하지 않고**, 읽기 전용 `적용 중인 사내 영업 아카이브` + `knowledge_base/` 경로 안내만 표시합니다. (임시 정책 테스트 업로더·지식 그래프 5번 탭·실시간 시스템 연동 상태 배지 패널은 좌측 **`🔧 관리자 · 시스템 진단 보기`** 토글 ON 시에만 표시)
3. **우측 상시 도킹 세일즈 챗봇 스타일**
   - 첫 화면부터 CSV 업로드 없이도 바로 질문 가능(`summary=None` 지원).
   - 챗봇 버블은 좁은 사이드 패널 비율에 맞춰 본문 `0.82rem`, 하단 여백(`padding: 0.78rem 0.92rem 0.95rem 0.92rem`), `#`/`##` 대형 제목 금지(`_normalize_chatbot_markdown`으로 `**굵은 소제목**` 변환), 브랜드 아바타(`🔷`/`👤`), 콤팩트한 `.chat-cite-pill` 출처 배지를 유지합니다.
4. **README 링크 미리보기 규칙**
   - `README.md` 첫 문단은 Streamlit Cloud 링크 미리보기(`og:description`)로 추출되므로 `>` 인용문이나 표 헤더가 오지 않도록 일반 문단을 유지하고 `루브릭` 표현은 넣지 않습니다.

---

## 4. 시연용 노트북 환경 세팅 & 발표 체크리스트

### A. 필수 로컬 파일 (Git 비추적)
- `.env` 파일은 `.gitignore` 대상이므로 GitHub에 포함되지 않습니다. 기존 PC의 `.env`를 시연용 노트북 프로젝트 루트에 복사하세요.
  - 포함 키 이름: `NVIDIA_API_KEY`, *(선택)* `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `QDRANT_URL`, `QDRANT_API_KEY`
  - **보안 원칙**: `.env` 값이나 API 키/비밀번호는 절대 코드·로그·문서·대화 출력에 노출하거나 Git에 커밋하지 마세요.
- Streamlit Cloud(`https://superstore-sales-agent.streamlit.app`) 웹 시연 시에는 Streamlit Cloud 대시보드의 `Settings → Secrets`에 위 키들이 등록되어 있는지 확인하세요.

### B. 시연용 내장 데이터 경로
- 월별 분할 CSV(12개): `data/monthly_erp/sales_2017_01.csv` ~ `sales_2017_12.csv`
- 전체 샘플 CSV: `data/Sample - Superstore.csv`
- Q4 특별 지침 PDF/MD(관리자 토글 테스트 업로드용): `demo_files/q4_profit_guideline.pdf`, `demo_files/q4_profit_guideline.md`

### C. 시연 전 빠른 점검 명령어
```powershell
pytest -v                 # 65 passed 확인 (약 16초 소요)
streamlit run src/app.py  # 로컬 백업 대시보드 실행 확인
```

---

## 5. 기술 참고 및 알려진 환경 제약
- **PDF 생성 우선순위**: Linux/Cloud 환경에서는 `ReportLab` 한글 CID 폰트(`HYSMyeongJo-Medium`, `wordWrap="CJK"`) 및 `packages.txt`(`fonts-nanum`)로 안정적 한글 PDF를 생성합니다.
- **성능 주의**: `src/rag.py`의 `_DOC_CHUNKS_CACHE`와 `src/vector_store.py`의 lazy `qdrant_client` 임포트 + `atexit` 종료 처리를 유지해야 `pytest`가 16초대로 빠르게 종료됩니다.
- **Neo4j AuraDB**: AuraDB Free 인스턴스가 일시 중지되었거나 사내망에서 Bolt(7687) 포트가 막힌 경우 자동으로 `in_memory_knowledge_graph` 모드로 안전하게 폴백하며 관리자 배지 패널에 사유가 표시됩니다.
