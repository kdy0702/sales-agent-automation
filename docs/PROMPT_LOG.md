# PROMPT_LOG.md — 프롬프트 설계 및 수정 이력

## 1. 기록 템플릿
신규 프롬프트·워크플로를 설계하거나 수정할 때마다 아래 형식으로 버전을 누적 기록합니다.

```markdown
### vX.Y (YYYY-MM-DD) — [변경 요약]
- **대상 파일**: `.claude/commands/...` 또는 `src/...`
- **설계 의도 (Goal)**:
- **핵심 제약 조건 (Guardrails)**:
- **발견된 이슈 / 디버깅 내역**:
- **수정 내용 및 검증 결과**:
```

---

## 2. 프롬프트 고도화 진화 (`v1` → `v2` → `v3`)

| 버전 | 프롬프트 전략 | 구조 및 입력 데이터 | 발생 문제 / 개선 포인트 | 실제 출력 예시 비교 (`Furniture > Tables` 기준) |
|---|---|---|---|---|
| **v1** | 단순 요약 프롬프트 | `"Superstore 매출 데이터를 요약하고 개선 전략을 제안해줘."` (원시 CSV/일반 텍스트 지시) | 수치 암산 오류·환각 발생, 추상적 일반론("마케팅을 강화하세요") 위주로 실행 불가 | `"가구 매출이 다소 저조하므로 프로모션과 영업을 강화할 필요가 있습니다."` *(실측 이익 `-$17,725.48`, 할인율 `26.13%` 누락)* |
| **v2** | JSON 스키마 강제 | 출력 JSON 키(`target`, `cause`, `action`) 지정, 일부 집계 요약 전달 | 출력 형식은 통일되었으나 수치 검증 부재로 목표달성률/할인 상한/기대 회복액이 임의 추정됨 | `{"target": "Tables", "cause": "할인이 높은 편임", "action": "할인 축소"}` *(Pydantic 타입·정량 기대효과·할인 상한·검증 플래그 부재)* |
| **v3** | **M2 Python JSON 주입 + 4요소 액션 플랜 + `verify_grounding` 환각 검증** | `outputs/analysis_summary.json` 정밀 슬라이스 주입 + Pydantic(`StrategyPlan`) 강제 + `verify_grounding()` 사후 검증 | 모든 수치(`sales`, `profit`, `avg_discount_pct` 등)와 구간명이 M2 JSON에 실재하는지 자동 검증(`grounding_verified: true/false`), API 미연결 시 동일 스키마 오프라인 폴백 | `target_segment: "Furniture > Tables (전체 기간 소분류)"`, `root_cause: "매출 $206,965.53 규모이나 평균 할인율 26.13%... 이익률 -8.56%, 총이익 -$17,725.48 기록"`, `recommended_discount_cap_pct: 10.0`, `grounding_verified: true` |

---

## 3. 변경 이력

### v1.0 (2026-12-09) — 1차 구축: 프로젝트 뼈대, M1/M2 코어, Claude Code 워크플로 및 회귀 테스트
- **대상 파일**:
  - `CLAUDE.md`, `SPEC.md`, `docs/PROBLEM_KPI.md`, `docs/CONTRIBUTION.md`
  - `.claude/commands/{validate-sales,analyze-sales,propose-strategy,generate-report}.md`
  - `scripts/generate_targets.py`, `src/ingestion.py`, `src/analytics.py`, `tests/test_pipeline.py`
- **설계 의도 (Goal)**:
  - Python(M1~M2)이 모든 수치 계산과 저성과 판정을 100% 결정론적으로 수행해 `outputs/analysis_summary.json`으로 내보내고, AI 에이전트(M3~M4 워크플로)는 이 JSON만을 인용해 해석·전략·보고서를 생성하도록 역할을 분리함.
- **핵심 제약 조건 (Guardrails)**:
  1. **Zero Hallucination**: 모든 에이전트 워크플로(`analyze-sales`, `propose-strategy`, `generate-report`)에 JSON 외 수치 생성/암산 금지 규칙 명시.
  2. **3중 저성과 판정 정밀화**: Target Miss(`< 80.0%`), Margin Erosion(`Profit < 0` 또는 `Profit_Margin < 5.0% and Discount >= 20.0%`), MoM Drop(`<= -15.0%`)에 `EPS = 1e-9` 경계 보정 적용.
  3. **JSON 직렬화 엄격성**: `NaN`/`Infinity`를 `None`(`null`)으로 정규화한 뒤 `allow_nan=False`로 저장.
- **발견된 이슈 / 디버깅 내역**:
  1. **원본 CSV 인코딩 이슈**: `Data/Sample - Superstore.csv`를 `utf-8`로 로드할 때 위치 2944의 `0xa0` 바이트로 `UnicodeDecodeError` 발생 → `cp1252` / `latin1` 폴백 체인(`ENCODINGS_FALLBACK`) 적용 및 경고 로깅으로 해결.
  2. **월별-권역-카테고리 그리드 결측**: 원본 데이터(9,994행)에 존재하는 `(Year-Month, Region, Category)` 조합은 576개(48개월 × 4 × 3) 중 573개이며 3개 조합은 매출이 0임 → `scripts/generate_targets.py`에서 전체 576개 Cartesian 그리드로 재색인(`reindex(..., fill_value=0.0)`)한 후 이동평균 계산.
  3. **빈 DataFrame 테스트 헬퍼 버그**: `tests/test_pipeline.py` 최초 실행 시 `test_empty_dataframe_safe_handling`에서 `_make_sales_df([])`가 컬럼 없는 빈 DataFrame을 만들어 `KeyError: 'Order Date'`로 1건 실패 → 빈 입력 시 명시적 컬럼 스키마를 초기화하고, 전량 불량 CSV의 M1→M2 연계 테스트까지 보강.
- **수정 내용 및 검증 결과**:
  - `scripts/generate_targets.py` 실행: 576행 생성 완료 (`data/monthly_targets.csv`, 총 목표 매출 `$2,416,035.28`).
  - `python -m src.analytics` 실행: `outputs/analysis_summary.json` 생성 완료 (총 매출 `$2,297,200.86`, 총 이익 `$286,397.02`, 이익률 `12.47%`, 목표 달성률 `95.08%`, `target_miss`: 270건, `margin_erosion` Sub-Category 4개 / 세그먼트 127건, `mom_drop` 월별 18건 / 세그먼트 235건, 복합 위기 `multi_flag_critical`: 219건).
  - `pytest -v` 실행 결과: **15/15 테스트 케이스 전원 통과**.

### v3.0 (2026-12-09) — 2차 구축: M3 전략 에이전트(`verify_grounding`), M4 보고서·대시보드 및 벤치마크 자동화
- **대상 파일**:
  - `src/analytics.py` (`by_region_category` 매트릭스 추가)
  - `src/agent.py`, `src/report_generator.py`, `src/app.py`
  - `scripts/run_benchmark.py`, `docs/BENCHMARK.md`, `README.md`, `tests/test_agent_and_report.py`
- **설계 의도 (Goal)**:
  - `propose-strategy.md`의 v3 구조를 코드(`build_v3_prompt`)로 구현하고, Pydantic 스키마(`StrategyPlan`)와 사후 환각 검증기(`verify_grounding`)를 결합하여 온라인 LLM 모드(`ANTHROPIC_API_KEY` / `GEMINI_API_KEY`)와 결정론적 오프라인 폴백 모드(`--offline`) 모두에서 100% 검증된 전략을 보장함.
- **핵심 제약 조건 (Guardrails)**:
  1. **이중 환각 차단**: `cited_metrics` 필드와 M2 레코드 간 오차 `0.05` 이내 일치 검증 + `root_cause` 문장 내 추출 수치가 실제 레코드/`overall_kpi`/정책 상수 외의 허구 수치인지 검증.
  2. **무중단 듀얼 실행**: API 키 미설정 또는 네트워크/파싱 예외 시 크래시 없이 오프라인 규칙 기반 전략으로 자동 폴백.
  3. **인쇄 대응 컨설팅 리포트**: `executive_sales_report.html`에 `@media print` A4 가로 레이아웃과 `허수 매출 (Phantom Revenue)` 진단 섹션 내장.
- **발견된 이슈 / 디버깅 내역**:
  1. **날짜 토큰 숫자 오인 방지**: `verify_grounding`에서 `2015-01` 같은 `YYYY-MM` 문자열이 `2015`와 `-1`로 잘못 추출될 수 있어 정규식으로 날짜 토큰과 음수 통화(`-$17,725.48`)를 선처리하도록 설계.
  2. **Streamlit import 시 부작용 차단**: pytest에서 `src/app.py`의 `load_uploaded_csv_safely`를 직접 테스트할 때 Streamlit UI가 실행되지 않도록 `main()`을 `if __name__ == "__main__":`으로 분리.
- **수정 내용 및 검증 결과**:
  - `python -m src.agent --offline`: `outputs/strategy_plan.json` 생성 (`verified=6/6`, `overall_grounding_verified=True`).
  - `python -m src.report_generator`: `outputs/executive_sales_report.html` 생성 (`@media print` 및 5대 필수 섹션 포함).
  - `python scripts/run_benchmark.py`: 전체 파이프라인 실측 완료 (`docs/BENCHMARK.md` 자동 기록).

### v3.1 (2026-12-09) — 통합 파이프라인(`src/pipeline.py`), PDF 자동 변환 및 `inbox/` 감시 자동화
- **대상 파일**: `src/pipeline.py`, `src/report_generator.py`, `scripts/watch_inbox.py`, `src/app.py`, `tests/test_automation.py`, `requirements.txt`, `README.md`
- **설계 의도 (Goal)**:
  - `inbox/` 폴더에 새 CSV 파일이 들어오면 M1→M2→M3→M4 전체 파이프라인을 무인 실행하여 HTML/PDF 및 타임스탬프 아카이브(`outputs/reports/`)를 생성하고, 성공/실패 파일을 `inbox/processed/`·`inbox/failed/`로 격리하며 대시보드에서 최신 자동 실행 상태와 PDF 다운로드를 즉시 확인할 수 있도록 통합함.
- **핵심 제약 조건 (Guardrails)**:
  1. **무중단 PDF 폴백 체인**: `playwright` → `weasyprint` → 시스템 헤드리스 Edge/Chrome(6초 타임아웃, 샌드박스 차단 시 세션 캐싱으로 즉시 건너뜀) → `xhtml2pdf` → `reportlab`(한글 `MalgunGothic` TTF 등록 pure-Python 폴백) 순으로 어떤 OS에서도 유효한 `%PDF`(>1KB) 생성을 보장.
  2. **데몬 격리 내구성**: 잘못된 CSV가 `inbox/`에 투입되어도 데몬이 종료되지 않고 `inbox/failed/<timestamp>_error.txt`에 상세 원인을 기록한 뒤 원본 CSV를 격리.
- **수정 내용 및 검증 결과**:
  - `pytest -v` 및 `python scripts/watch_inbox.py --once` 실측 검증 통과 (`outputs/executive_sales_report.pdf`, `outputs/pipeline_status.json`, `inbox/processed/` 생성 확인).
