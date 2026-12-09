# CLAUDE.md — AI 영업성과 분석 에이전트 (Superstore 기반)

## 1. 프로젝트 목적
본 프로젝트는 `data/Sample - Superstore.csv`와 월간 목표 매출(`data/monthly_targets.csv`)을 기반으로 기업의 월간 영업성과 검증, 핵심 KPI 집계, 저성과 구간 자동 탐지, 원인 진단 기반 영업 전략 도출, 그리고 경영진 보고서 생성을 자동화하는 **AI 영업성과 분석 에이전트**입니다.

핵심 아키텍처는 **결정론적 Python 연산(M1~M2)과 LLM 해석·전략 생성(M3~M4)의 엄격한 분리**를 원칙으로 합니다.

---

## 2. 데이터 스키마 및 컬럼 정의

### 2.1 `data/Sample - Superstore.csv` (원본 21개 컬럼)
> 참고: 원본 파일은 `utf-8` 디코딩 시 `0xa0` 바이트로 인해 실패하므로 `src/ingestion.py`에서 `cp1252` / `latin1` 폴백 로드를 수행합니다. (총 9,994행, 2014-01-03 ~ 2017-12-30)

| 컬럼명 | 타입 | 필수 여부(M1) | 설명 |
|---|---|---|---|
| `Row ID` | int | 선택 | 행 고유 번호 |
| `Order ID` | str | **필수** | 주문 식별자 (예: `CA-2016-152156`) |
| `Order Date` | date | **필수** | 주문 일자 (`MM/DD/YYYY` 등 날짜 파싱) |
| `Ship Date` | date | 선택 | 출고 일자 |
| `Ship Mode` | str | 선택 | 배송 등급 (`Standard Class`, `Second Class` 등) |
| `Customer ID` | str | 선택 | 고객 ID |
| `Customer Name` | str | 선택 | 고객명 |
| `Segment` | str | 선택 | 고객 세그먼트 (`Consumer`, `Corporate`, `Home Office`) |
| `Country` | str | 선택 | 국가 (`United States`) |
| `City` | str | 선택 | 도시 |
| `State` | str | 선택 | 주(State) |
| `Postal Code` | str/int | 선택 | 우편번호 |
| `Region` | str | **필수** | 영업 권역 (`Central`, `East`, `South`, `West`) |
| `Product ID` | str | 선택 | 상품 ID |
| `Category` | str | **필수** | 대분류 (`Furniture`, `Office Supplies`, `Technology`) |
| `Sub-Category` | str | **필수** | 소분류 (17개 품목군: `Tables`, `Bookcases`, `Machines` 등) |
| `Product Name` | str | 선택 | 상품명 |
| `Sales` | float | **필수** | 매출액 (USD) |
| `Quantity` | int/float | **필수** | 판매 수량 (`> 0` 필수) |
| `Discount` | float | **필수** | 할인율 (`0.0` ~ `1.0` 비율, 예: `0.2` = `20%`) |
| `Profit` | float | **필수** | 영업이익 (USD, 음수 가능) |

### 2.2 M1 파생 컬럼 및 `data/monthly_targets.csv`
- M1 파생 컬럼:
  - `Year-Month` (`str`, `YYYY-MM`): `Order Date` 기준 월 단위 키
  - `Profit_Margin` (`float | NaN`): `Sales > 0`일 때 `(Profit / Sales) * 100`
- `data/monthly_targets.csv` (576행 = 48개월 × 4 Region × 3 Category):
  - `Year-Month`, `Region`, `Category`, `Target_Sales`
  - 산출 규칙: 초기 3개월은 해당 `(Region, Category)` 전체 월평균 매출 × `1.05`, 4개월차 이후는 직전 3개월 이동평균 × `1.08`

---

## 3. 저성과 3중 판정 기준 (Triple Underperformance Criteria)
모든 판정은 `src/analytics.py`에서 부동소수점 오차 보정(`EPS = 1e-9`)을 적용해 결정론적으로 수행합니다.

1. **목표 미달 (Target Miss)**
   - 조건: `Target_Sales > 0`이고, `목표 달성률 = (Sales / Target_Sales) * 100 < 80.0%`
   - 경계값: `79.9%` → 저성과 플래깅(`True`), `80.0%` → 정상(`False`), `Target_Sales == 0` → `achievement_rate_pct = null`, 플래깅 제외(ZeroDivisionError 방어)
2. **마진 훼손 (Margin Erosion)**
   - 조건: `Profit < 0` (적자) **또는** (`Profit_Margin < 5.0%` **AND** `Avg_Discount >= 20.0%`, 즉 원시 할인율 `>= 0.20`)
   - 경계값: 이익률 `4.9%` + 할인율 `20.0%` → 플래깅(`True`), 이익률 `5.0%` + 할인율 `20.0%` → 정상(`False`), 이익률 `4.0%` + 할인율 `19.0%`(흑자) → 정상(`False`)
3. **전월 대비 급락 (MoM Drop)**
   - 조건: `prev_sales > 0`이고, `MoM 성장률 = ((Sales - prev_sales) / prev_sales) * 100 <= -15.0%`
   - 경계값: `-15.0%` → 플래깅(`True`), `-14.9%` → 정상(`False`)
4. **복합 위기 구간 (`multi_flag_critical`)**
   - `(Year-Month, Region, Category)` 단위에서 위 3개 플래그 중 **2개 이상** 동시 해당 시 고위험 구간으로 분류

---

## 4. 수치 환각 금지 규칙 (Zero Hallucination Policy)
- **절대 원칙**: 에이전트(LLM)는 **절대로 매출, 이익, 이익률, 할인율, 달성률, MoM 증감률, 건수를 암산하거나 추정하거나 기억에서 생성하지 않는다.**
- 모든 정량 수치는 반드시 Python 파이프라인(`src/ingestion.py`, `src/analytics.py`)이 계산하여 생성한 **`outputs/analysis_summary.json`**(또는 검증 리포트 JSON)의 값을 그대로 인용해야 한다.
- `outputs/analysis_summary.json`에 `null`로 기록된 지표(예: 첫 달의 `mom_growth_pct`, `Target_Sales == 0` 구간의 `achievement_rate_pct`)는 임의로 `0%`로 채우지 않고 `"N/A"` 또는 `"산출 불가"`로 표기한다.
- JSON에 존재하지 않는 세그먼트·원인·효과 수치를 지어내는 행위는 금지한다. 전략의 기대효과 역시 JSON의 기준 수치를 인용한 가정 범위로 명시한다.

---

## 5. 표준 실행 및 테스트 명령어
```powershell
# 1. 월간 목표 매출 데이터 생성 (data/monthly_targets.csv)
python scripts/generate_targets.py

# 2. M1 데이터 검증 리포트 단독 실행
python -m src.ingestion

# 3. M1 -> M2 전체 분석 파이프라인 실행 (outputs/analysis_summary.json 생성)
python -m src.analytics

# 4. 자동화 테스트 실행 (필수 검증)
pytest -v
```
