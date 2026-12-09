# CONTRIBUTION.md — 팀 R&R 매트릭스 및 PR·트러블슈팅 기록

## 1. M1~M5 모듈별 R&R 매트릭스

| 모듈 | 모듈명 | 주요 산출물 | 담당자 (Owner) | 리뷰어 (Reviewer) | 현재 상태 |
|---|---|---|---|---|---|
| **M1** | Data Ingestion & Validation | `src/ingestion.py`, `scripts/generate_targets.py` | TBD (1차 구축 완료) | TBD | **완료 (1차)** |
| **M2** | Core Analytics & Anomaly Detection | `src/analytics.py`, `outputs/analysis_summary.json` | TBD (1차 구축 완료) | TBD | **완료 (1차)** |
| **M3** | AI Strategy Generator | `.claude/commands/propose-strategy.md` (향후 `src/strategy.py`) | TBD | TBD | **워크플로 정의 완료 (2차 코드 구현 예정)** |
| **M4** | Executive Report & Dashboard | `.claude/commands/generate-report.md` (향후 `app.py` / HTML·PDF 빌더) | TBD | TBD | **워크플로 정의 완료 (2차 UI 구현 예정)** |
| **M5** | Workflow, Docs & QA | `CLAUDE.md`, `SPEC.md`, `docs/*`, `.claude/commands/*`, `tests/test_pipeline.py` | TBD (1차 구축 완료) | TBD | **완료 (1차)** |

---

## 2. PR 기록 템플릿

| PR # | 날짜 | 작성자 | 대상 모듈 | 요약 (Summary) | 테스트 결과 (`pytest -v`) |
|---|---|---|---|---|---|
| `#001` | 2026-12-09 | AI Agent / Lead | M1, M2, M5 | 프로젝트 뼈대, 루브릭 문서, Claude 워크플로 4종, M1/M2 및 15개 pytest 구축 | `15 passed` |
| `#002` | YYYY-MM-DD | 이름 | M3 | (예) M3 전략 생성 파이프라인 및 JSON 검증 추가 | - |

---

## 3. 트러블슈팅 기록 템플릿 및 이력

### 기록 양식
```markdown
- **이슈 ID / 날짜**: TS-XXX (YYYY-MM-DD)
- **증상 (Symptom)**:
- **근본 원인 (Root Cause)**:
- **해결 방법 (Resolution)**:
- **재발 방지 (Prevention)**:
```

### 누적 이력
- **이슈 ID / 날짜**: TS-001 (2026-12-09)
  - **증상 (Symptom)**: `Sample - Superstore.csv`를 기본 `utf-8` 인코딩으로 읽을 때 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xa0 in position 2944` 발생.
  - **근본 원인 (Root Cause)**: 원본 Superstore CSV 내 제품명/문자열에 Windows-1252 기반 non-breaking space(`0xa0`) 등 비-UTF-8 문자가 포함됨.
  - **해결 방법 (Resolution)**: `src/ingestion.py`의 `load_csv_with_fallback()`에서 `utf-8` → `utf-8-sig` → `cp1252` → `latin1` 순차 폴백 로드 및 `warnings` 기록을 구현.
  - **재발 방지 (Prevention)**: `tests/test_pipeline.py`에 `cp1252`/`latin1` 폴백 회귀 테스트 2건 포함.

- **이슈 ID / 날짜**: TS-002 (2026-12-09)
  - **증상 (Symptom)**: 576개(`48 × 4 × 3`) 월·권역·카테고리 조합 중 실제 주문이 존재하는 조합이 573개뿐이어서, 단순 `groupby` 후 이동평균 산출 시 3개 공백 구간의 목표치 및 시계열 간격이 어긋날 위험 확인.
  - **근본 원인 (Root Cause)**: 특정 월/권역/카테고리에 주문이 0건인 달이 존재함.
  - **해결 방법 (Resolution)**: `scripts/generate_targets.py`에서 전체 576개 조합 `MultiIndex`로 `reindex(..., fill_value=0.0)` 후 `shift(1).rolling(3)` 계산, M2에서도 `targets_df`와 `outer` 조인 수행.
  - **재발 방지 (Prevention)**: `test_normal_load_superstore_and_targets`에서 생성된 목표 행 수가 정확히 576행인지 검증.
