"""M3: AI Sales Strategy Agent with dual execution mode and grounding verification."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import requests
from pydantic import BaseModel, Field

from src.localization import (
    ko_category,
    ko_region,
    ko_sub_category,
    matches_identifier_in_text,
    normalize_entity_to_english,
)
from src.rag import (
    DEFAULT_KB_DIR,
    extract_numbers_from_chunks,
    extract_policy_discount_overrides,
    format_policy_citation,
    load_policy_chunks,
    retrieve_policies_batch,
    retrieve_relevant_policies,
)
from src.vector_store import get_active_vector_store_mode, hybrid_search_policy_and_graph

IssueType = Literal["Target Miss", "Margin Erosion", "MoM Drop"]
ExecutionMode = Literal[
    "online_nvidia_nim",
    "online_anthropic",
    "online_gemini",
    "offline_rule_based",
]

NVIDIA_NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
NVIDIA_FALLBACK_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "meta/llama-3.3-70b-instruct",
)
NVIDIA_TIMEOUT_SECONDS: float = 40.0

ENGINE_MODE_NVIDIA = "NVIDIA NIM (Live AI)"
ENGINE_MODE_OFFLINE = "오프라인 규칙 엔진 (데모 모드)"
ENGINE_MODE_ANTHROPIC = "Anthropic Claude (Live AI)"
ENGINE_MODE_GEMINI = "Google Gemini (Live AI)"

POLICY_CONSTANTS: set[float] = {0.0, 5.0, 15.0, -15.0, 20.0, 80.0, 100.0}
NUMERIC_FIELDS: tuple[str, ...] = (
    "sales",
    "profit",
    "profit_margin_pct",
    "avg_discount_pct",
    "target_sales",
    "achievement_rate_pct",
    "mom_growth_pct",
)


def _load_dotenv_once() -> None:
    """Populate os.environ from project-root .env without overriding existing vars."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv_once()


def get_api_key(env_name: str) -> str:
    """Resolve API key from environment variables or Streamlit secrets safely."""
    val = os.getenv(env_name, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        secret_val = st.secrets.get(env_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return ""


class ActionPlan(BaseModel):
    """Concrete, accountable action plan for an underperforming segment."""

    actions: list[str] = Field(..., min_length=1)
    recommended_discount_cap_pct: float = Field(..., ge=0.0, le=50.0)
    owner: str = Field(..., min_length=1)
    expected_sales_recovery: float = Field(..., ge=0.0)
    expected_profit_recovery: float = Field(..., ge=0.0)
    expected_impact_summary: str = Field(..., min_length=1)


class CitedMetrics(BaseModel):
    """Exact metrics cited from M2 analysis_summary.json."""

    sales: float
    profit: float
    profit_margin_pct: Optional[float] = None
    avg_discount_pct: float
    target_sales: Optional[float] = None
    achievement_rate_pct: Optional[float] = None
    mom_growth_pct: Optional[float] = None
    year_month: Optional[str] = None
    region: Optional[str] = None
    category: Optional[str] = None
    sub_category: Optional[str] = None


class StrategyItem(BaseModel):
    """4-element sales strategy item with grounding verification metadata."""

    priority: int = Field(..., ge=1)
    target_segment: str = Field(..., min_length=1)
    issue_type: IssueType
    root_cause: str = Field(..., min_length=1)
    action_plan: ActionPlan
    cited_metrics: CitedMetrics
    policy_references: list[str] = Field(default_factory=list)
    policy_compliant: bool = True
    policy_compliance_notes: list[str] = Field(default_factory=list)
    grounding_verified: bool = False
    grounding_details: list[str] = Field(default_factory=list)


class StrategyPlan(BaseModel):
    """Top-level M3 output schema persisted to outputs/strategy_plan.json."""

    generated_at: str
    execution_mode: ExecutionMode
    engine_mode: str = ENGINE_MODE_OFFLINE
    model_name: Optional[str] = None
    fallback_reason: Optional[str] = None
    rag_mode: str = "keyword_tfidf"
    vector_store_mode: str = "in_memory_fallback"
    prompt_version: str = "v3"
    source_summary_path: str
    overall_grounding_verified: bool
    overall_policy_compliant: bool = True
    verified_count: int = Field(..., ge=0)
    total_strategies: int = Field(..., ge=0)
    executive_diagnosis: str
    strategies: list[StrategyItem]


def _load_summary_dict(
    summary: dict[str, Any] | str | Path,
) -> tuple[dict[str, Any], str]:
    """Load analysis_summary.json if a path is passed, or return dict directly."""
    if isinstance(summary, dict):
        return summary, "in_memory_dict"
    path = Path(summary)
    if not path.exists():
        raise FileNotFoundError(f"Analysis summary JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, str(path)


def _extract_numbers_from_text(text: str) -> list[float]:
    """Extract numeric values from text while ignoring YYYY-MM calendar tokens."""
    # Remove YYYY-MM date strings (e.g. 2015-01) so '-01' is not parsed as -1.
    cleaned = re.sub(r"\b\d{4}-\d{2}(?:-\d{2})?\b", " ", text)
    # Normalize '-$1,234.56' and '$-1,234.56' into '-1234.56'.
    cleaned = cleaned.replace("-$", "-").replace("$-", "-").replace("$", "")
    matches = re.findall(r"(?<![A-Za-z0-9_.])(-?\d[\d,]*(?:\.\d+)?)", cleaned)
    values: list[float] = []
    for raw in matches:
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def _collect_candidate_records(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect all verifiable segment/summary records from M2 analysis_summary."""
    candidates: list[dict[str, Any]] = []
    under = summary.get("underperforming_segments", {})

    for rec in under.get("margin_erosion", {}).get("by_sub_category", []):
        candidates.append({"_kind": "sub_category", **rec})
    for rec in summary.get("by_sub_category", []):
        candidates.append({"_kind": "sub_category", **rec})

    for rec in under.get("multi_flag_critical", []):
        candidates.append({"_kind": "segment_month", **rec})
    for rec in under.get("target_miss", []):
        candidates.append({"_kind": "segment_month", **rec})
    for rec in under.get("margin_erosion", {}).get("by_region_category_month", []):
        candidates.append({"_kind": "segment_month", **rec})
    for rec in under.get("mom_drop", {}).get("by_region_category_month", []):
        candidates.append({"_kind": "segment_month", **rec})

    for rec in under.get("mom_drop", {}).get("monthly_overall", []):
        candidates.append({"_kind": "monthly", **rec})
    for rec in summary.get("monthly_trend", []):
        candidates.append({"_kind": "monthly", **rec})

    for rec in summary.get("by_region_category", []):
        candidates.append({"_kind": "region_category", **rec})
    for rec in summary.get("by_region", []):
        candidates.append({"_kind": "region", **rec})
    for rec in summary.get("by_category", []):
        candidates.append({"_kind": "category", **rec})

    return candidates


def _score_candidate_match(
    item: StrategyItem, rec: dict[str, Any]
) -> tuple[int, bool]:
    """Score how well a candidate M2 record matches a StrategyItem's identifiers."""
    cited = item.cited_metrics
    seg_lower = item.target_segment.lower()
    score = 0

    for id_key in ("year_month", "region", "category", "sub_category"):
        cited_val = getattr(cited, id_key)
        rec_val = rec.get(id_key)
        if cited_val is not None:
            if rec_val is None:
                if (
                    id_key == "sub_category"
                    and rec.get("_kind") == "segment_month"
                    and cited.year_month is not None
                    and cited.region is not None
                    and cited.category is not None
                    and not matches_identifier_in_text(str(cited_val), item.target_segment)
                ):
                    score -= 1
                    continue
                return -1, False
            if id_key == "year_month":
                if str(rec_val).strip().lower() != str(cited_val).strip().lower():
                    return -1, False
            else:
                norm_cited = (normalize_entity_to_english(str(cited_val)) or str(cited_val)).lower()
                norm_rec = (normalize_entity_to_english(str(rec_val)) or str(rec_val)).lower()
                if norm_cited != norm_rec:
                    return -1, False
            score += 4

    # Ensure at least one identifier in the candidate record appears in target_segment
    id_hits = 0
    for id_key in ("sub_category", "region", "category", "year_month"):
        rec_val = rec.get(id_key)
        if rec_val:
            if matches_identifier_in_text(str(rec_val), item.target_segment):
                id_hits += 1
                score += 2
            elif id_key == "sub_category" and rec.get("_kind") == "sub_category":
                return -1, False

    if id_hits == 0:
        return -1, False

    # Prefer closer sales/profit matches when multiple grains share identifiers
    if rec.get("sales") is not None and abs(float(rec["sales"]) - cited.sales) <= 0.05:
        score += 3
    if (
        rec.get("profit") is not None
        and abs(float(rec["profit"]) - cited.profit) <= 0.05
    ):
        score += 3

    return score, True


def verify_strategy_item_grounding(
    item: StrategyItem,
    analysis_summary: dict[str, Any],
    policy_allowed_numbers: set[float] | None = None,
) -> tuple[bool, list[str]]:
    """Verify a single StrategyItem against M2 analysis_summary.json."""
    reasons: list[str] = []
    candidates = _collect_candidate_records(analysis_summary)

    best_rec: dict[str, Any] | None = None
    best_score = -1
    for rec in candidates:
        score, compatible = _score_candidate_match(item, rec)
        if compatible and score > best_score:
            best_score = score
            best_rec = rec

    if best_rec is None:
        reasons.append(
            f"target_segment '{item.target_segment}' does not match any verified segment in analysis_summary.json."
        )
        return False, reasons

    # Verify required segment identifiers appear in target_segment
    for id_key in ("sub_category", "region", "category", "year_month"):
        rec_val = best_rec.get(id_key)
        if rec_val and not matches_identifier_in_text(str(rec_val), item.target_segment):
            reasons.append(
                f"target_segment '{item.target_segment}' omits matched identifier {id_key}='{rec_val}'."
            )

    # Verify all non-None cited_metrics values match the source record (with 0.5% rounding tolerance)
    optional_zero_null_fields = {"target_sales", "achievement_rate_pct", "mom_growth_pct"}
    for field in NUMERIC_FIELDS:
        cited_val = getattr(item.cited_metrics, field)
        if cited_val is None:
            continue
        source_val = best_rec.get(field)
        if source_val is None:
            if field in optional_zero_null_fields and abs(float(cited_val)) <= 0.05:
                continue
            reasons.append(
                f"cited_metrics.{field}={cited_val} has no source value in matched record (source is null)."
            )
            continue
        tol = max(0.05, abs(float(source_val)) * 0.005)
        if abs(float(cited_val) - float(source_val)) > tol:
            reasons.append(
                f"cited_metrics.{field}={cited_val} mismatches source value {source_val}."
            )

    # Collect allowed numeric values from matched record, overall_kpi, and cited RAG policies
    record_numbers: list[float] = []
    for field in (
        *NUMERIC_FIELDS,
        "order_count",
        "quantity",
        "prev_sales",
        "sales_share_pct",
        "weighted_avg_discount_pct",
        "flag_count",
    ):
        val = best_rec.get(field)
        if val is not None:
            fval = float(val)
            record_numbers.extend([fval, abs(fval)])

    overall_numbers: list[float] = []
    overall_kpi = analysis_summary.get("overall_kpi", {})
    for val in overall_kpi.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            overall_numbers.extend([fval, abs(fval)])

    # Also allow verified M2 sub-category numbers belonging to the same category (real M2 figures only)
    same_cat_sub_numbers: list[float] = []
    matched_cat = best_rec.get("category")
    if matched_cat:
        for sub_rec in (
            analysis_summary.get("underperforming_segments", {})
            .get("margin_erosion", {})
            .get("by_sub_category", [])
        ):
            if sub_rec.get("category") == matched_cat:
                for field in (*NUMERIC_FIELDS, "order_count", "quantity"):
                    sval = sub_rec.get(field)
                    if sval is not None:
                        fval = float(sval)
                        same_cat_sub_numbers.extend([fval, abs(fval)])

    allowed_numbers = (
        set(record_numbers)
        | set(overall_numbers)
        | set(same_cat_sub_numbers)
        | POLICY_CONSTANTS
        | (policy_allowed_numbers or set())
    )

    extracted = _extract_numbers_from_text(item.root_cause)

    def _matches_any(num: float, pool: set[float] | list[float]) -> bool:
        return any(
            abs(num - ref) <= max(0.05, abs(ref) * 0.005) for ref in pool
        )

    matched_record_count = sum(
        1 for num in extracted if _matches_any(num, record_numbers)
    )
    if matched_record_count < 2:
        reasons.append(
            "root_cause must cite at least 2 exact numeric figures from the matched analysis_summary record."
        )

    ungrounded: list[float] = []
    for num in extracted:
        if _matches_any(num, allowed_numbers):
            continue
        # Allow calendar years (2014..2030) and small ordinal integers (1..12)
        if num.is_integer() and (2014 <= num <= 2030 or 1 <= num <= 12):
            continue
        ungrounded.append(num)

    if ungrounded:
        reasons.append(
            f"root_cause contains ungrounded numeric figure(s) not in analysis_summary.json: {ungrounded}."
        )

    if reasons:
        return False, reasons

    return True, [
        f"M2 원본({best_rec.get('_kind')}) 대비 {matched_record_count}개 핵심 수치 일치 확인 "
        f"(매출 ${float(best_rec.get('sales') or 0):,.2f} · 영업이익 ${float(best_rec.get('profit') or 0):,.2f})"
    ]


def verify_grounding(
    plan: StrategyPlan,
    analysis_summary: dict[str, Any],
    policy_allowed_numbers: set[float] | None = None,
) -> StrategyPlan:
    """Verify every strategy in StrategyPlan against M2 analysis_summary.json."""
    verified_count = 0
    updated_strategies: list[StrategyItem] = []

    for item in plan.strategies:
        ok, details = verify_strategy_item_grounding(
            item,
            analysis_summary,
            policy_allowed_numbers=policy_allowed_numbers,
        )
        if ok:
            verified_count += 1
        updated_strategies.append(
            item.model_copy(
                update={"grounding_verified": ok, "grounding_details": details}
            )
        )

    total = len(updated_strategies)
    return plan.model_copy(
        update={
            "strategies": updated_strategies,
            "verified_count": verified_count,
            "total_strategies": total,
            "overall_grounding_verified": (total > 0 and verified_count == total),
        }
    )


def _select_focus_segments(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """Select top underperforming segment labels and search queries for Pre-LLM RAG."""
    under = summary.get("underperforming_segments", {})
    focus: list[tuple[str, str]] = []
    for sub in under.get("margin_erosion", {}).get("by_sub_category", [])[:2]:
        cat_ko = ko_category(sub.get("category"))
        sub_ko = ko_sub_category(sub.get("sub_category"))
        label = f"{cat_ko} > {sub_ko}"
        query = f"{label} {sub.get('category')} {sub.get('sub_category')} 할인 상한 적자 조직문화 번들"
        focus.append((label, query))

    for rec in under.get("multi_flag_critical", [])[:2]:
        reg_ko = ko_region(rec.get("region"))
        cat_ko = ko_category(rec.get("category"))
        label = f"{rec.get('year_month')} | {reg_ko} > {cat_ko}"
        query = f"{label} {rec.get('region')} {rec.get('category')} 목표 미달 할인 수익성 악화"
        focus.append((label, query))

    for rec in under.get("mom_drop", {}).get("by_region_category_month", [])[:1]:
        reg_ko = ko_region(rec.get("region"))
        cat_ko = ko_category(rec.get("category"))
        label = f"{rec.get('year_month')} | {reg_ko} > {cat_ko} (급락)"
        query = f"{label} {rec.get('region')} {rec.get('category')} 전월 대비 급락 장기 공급 계약"
        focus.append((label, query))

    return focus


def build_v3_prompt(
    summary: dict[str, Any],
    policy_context: str = "",
) -> str:
    """Construct a compact v3 Zero-Hallucination strategy generation prompt."""
    under = summary.get("underperforming_segments", {})
    payload = {
        "overall_kpi": summary.get("overall_kpi", {}),
        "margin_erosion_by_sub_category": under.get("margin_erosion", {}).get(
            "by_sub_category", []
        )[:4],
        "top_multi_flag_critical": under.get("multi_flag_critical", [])[:3],
        "top_target_miss": under.get("target_miss", [])[:3],
        "top_mom_drop_segments": under.get("mom_drop", {}).get(
            "by_region_category_month", []
        )[:3],
    }
    json_template = {
        "executive_diagnosis": "전체 매출·영업이익·목표달성률·할인 리스크 핵심 진단 (한국어)",
        "strategies": [
            {
                "priority": 1,
                "target_segment": "매칭된 구간명 (예: 가구 > 테이블 또는 2015-01 | 동부 > IT 기기)",
                "issue_type": "Margin Erosion | Target Miss | MoM Drop",
                "root_cause": "입력 JSON의 정확한 수치 2개 이상 인용한 원인 분석 (한국어)",
                "action_plan": {
                    "actions": ["구체 실행 액션 1", "구체 실행 액션 2"],
                    "recommended_discount_cap_pct": 15.0,
                    "owner": "담당 부서/팀",
                    "expected_sales_recovery": 10000.0,
                    "expected_profit_recovery": 5000.0,
                    "expected_impact_summary": "기대 효과 요약 (한국어)",
                },
                "cited_metrics": {
                    "sales": 0.0,
                    "profit": 0.0,
                    "profit_margin_pct": 0.0,
                    "avg_discount_pct": 0.0,
                    "target_sales": None,
                    "achievement_rate_pct": None,
                    "mom_growth_pct": None,
                    "year_month": None,
                    "region": "Central (원본 영문 키 유지 또는 null)",
                    "category": "Furniture (원본 영문 키 유지)",
                    "sub_category": "Tables (해당 시 원본 영문 키, 아니면 null)",
                },
            }
        ],
    }
    policy_block = (
        f"\n참고 사내 조직문화·영업 정책 및 턴어라운드 사례 (반드시 recommended_discount_cap_pct 및 한국어 실행 과제에 반영):\n{policy_context}\n"
        if policy_context
        else ""
    )
    return (
        "당신은 B2B/리테일 영업 성과 진단 수석 컨설턴트입니다.\n"
        "아래 M2 Python 계산 JSON과 사내 정책 문서를 근거로 우선순위 3~5개의 영업 전략을 생성하세요.\n"
        "가능하면 Margin Erosion, Target Miss, MoM Drop 유형을 균형 있게 포함하고 순수 JSON만 출력하세요.\n"
        "규칙:\n"
        "1. 수치 환각 절대 금지: root_cause와 cited_metrics에는 입력 JSON에 실재하는 정확한 수치만 인용하세요.\n"
        "2. target_segment에는 매칭된 구간명(예: '가구 > 테이블', '2017-12 | 중부 > 가구')을 반드시 포함하고, "
        "cited_metrics의 region/category/sub_category는 입력 JSON의 영문 키 그대로(월별 권역·카테고리 구간이면 sub_category는 반드시 null) 기입하세요.\n"
        "3. issue_type은 'Margin Erosion', 'Target Miss', 'MoM Drop' 중 하나만 사용하며, "
        "root_cause 문장에는 avg_discount_pct·mom_growth_pct·flag_count 같은 영문 변수명 대신 자연스러운 한국어를 사용하세요.\n"
        "4. action_plan의 recommended_discount_cap_pct는 사내 지침 상한(기본 가구 15%/사무용품 20%/IT 기기 18%, 특별 지침 발령 시 더 낮은 상한 우선 적용)을 절대 초과할 수 없으며, "
        "모든 권장 실행 과제와 번들 조합·승인 절차는 반드시 아래 제공된 사내 아카이브 문서와 지식 그래프 실측 번들에 근거해 작성하세요(사내 규정에 없는 임의 제도·승인권자 창작 금지).\n"
        f"{policy_block}"
        f"5. 출력 JSON 구조 예시 (주석/설명 없이 순수 JSON 객체만 출력):\n"
        f"{json.dumps(json_template, ensure_ascii=False)}\n\n"
        f"입력 M2 분석 JSON:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM response text (stripping <think> and fences)."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _call_nvidia_nim_api(
    prompt: str,
    api_key: str,
    timeout: float = NVIDIA_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], str]:
    """Call NVIDIA NIM OpenAI-compatible endpoint with model fallback and timeout."""
    from openai import OpenAI

    client = OpenAI(
        base_url=NVIDIA_NIM_BASE_URL,
        api_key=api_key,
        timeout=timeout,
        max_retries=0,
    )

    preferred = os.getenv("NVIDIA_MODEL", "").strip()
    candidates: list[str] = []
    for cand in (preferred, *NVIDIA_FALLBACK_MODELS):
        if cand and cand not in candidates:
            candidates.append(cand)

    errors: list[str] = []
    for model_id in candidates:
        try:
            request_kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "당신은 한국어 B2B/리테일 영업성과 분석 수석 컨설턴트입니다. "
                            "반드시 한국어로 자연스럽게 작성하고, 입력 JSON에 있는 수치만 인용하며 "
                            "요청된 순수 JSON 스키마만 출력하세요."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 2400,
                "timeout": timeout,
            }
            if "nemotron" in model_id.lower():
                request_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            completion = client.chat.completions.create(**request_kwargs)
            content = completion.choices[0].message.content or ""
            return _extract_json_object(content), model_id
        except Exception as exc:
            err_brief = f"{type(exc).__name__}: {str(exc)[:120]}"
            errors.append(f"{model_id} ({err_brief})")
            continue

    raise RuntimeError(" ; ".join(errors))


def _call_anthropic_api(prompt: str, api_key: str) -> dict[str, Any]:
    """Call Anthropic Messages API and parse JSON response."""
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 3000,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    text_blocks = [
        blk.get("text", "")
        for blk in data.get("content", [])
        if blk.get("type") == "text"
    ]
    return _extract_json_object("\n".join(text_blocks))


def _call_gemini_api(prompt: str, api_key: str) -> dict[str, Any]:
    """Call Google Gemini generateContent REST API and parse JSON response."""
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    resp = requests.post(
        url,
        headers={"content-type": "application/json"},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    combined = "\n".join(p.get("text", "") for p in parts)
    return _extract_json_object(combined)


def _fmt_money(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


def _build_subcat_margin_strategy(
    rec: dict[str, Any], priority: int
) -> StrategyItem:
    cat = rec["category"]
    subcat = rec["sub_category"]
    cat_ko = ko_category(cat)
    subcat_ko = ko_sub_category(subcat)
    sales = float(rec["sales"])
    profit = float(rec["profit"])
    margin = rec.get("profit_margin_pct")
    discount = float(rec["avg_discount_pct"])

    cap = 10.0 if discount >= 25.0 else 12.0
    if profit < 0:
        expected_profit = round(abs(profit) + sales * 0.03, 2)
    else:
        expected_profit = round(sales * 0.04, 2)
    expected_sales = round(sales * 0.05, 2)

    margin_str = f"{margin}%" if margin is not None else "산출 불가"
    root_cause = (
        f"[{cat_ko} > {subcat_ko}] 매출액은 {_fmt_money(sales)} 규모이나 평균 할인율 {discount}%의 "
        f"과도한 할인(기준 20% 이상)으로 영업이익률 {margin_str}, 영업이익 {_fmt_money(profit)}을 "
        f"기록한 전형적인 허수 매출 (고할인 적자) 구간입니다."
    )
    action_plan = ActionPlan(
        actions=[
            f"{subcat_ko} 품목 평균 할인율 상한선({cap}%) 설정 및 20% 초과 할인 시 영업본부장 사전 승인제 도입",
            f"단품 저가 할인 중단 및 고수익 연관 품목 묶음 판매(의자·IT 액세서리 패키지) 전환",
            "원가·물류비 비중이 높은 저수익 품목 판매 축소 및 최소 주문 수량 상향",
        ],
        recommended_discount_cap_pct=cap,
        owner=f"{cat_ko} 상품기획팀 · 영업기획팀",
        expected_sales_recovery=expected_sales,
        expected_profit_recovery=expected_profit,
        expected_impact_summary=(
            f"할인율 {cap}% 이하 통제 시 연간 영업이익 약 {_fmt_money(expected_profit)} 개선 "
            f"(적자 해소 및 영업이익률 5% 이상 정상화 목표)"
        ),
    )
    return StrategyItem(
        priority=priority,
        target_segment=f"{cat_ko} > {subcat_ko} (전체 기간 세부 품목)",
        issue_type="Margin Erosion",
        root_cause=root_cause,
        action_plan=action_plan,
        cited_metrics=CitedMetrics(
            sales=sales,
            profit=profit,
            profit_margin_pct=margin,
            avg_discount_pct=discount,
            category=cat,
            sub_category=subcat,
        ),
    )


def _build_segment_strategy(
    rec: dict[str, Any],
    issue_type: IssueType,
    priority: int,
) -> StrategyItem:
    ym = str(rec["year_month"])
    reg = str(rec["region"])
    cat = str(rec["category"])
    reg_ko = ko_region(reg)
    cat_ko = ko_category(cat)
    sales = float(rec["sales"])
    profit = float(rec["profit"])
    margin = rec.get("profit_margin_pct")
    discount = float(rec.get("avg_discount_pct", 0.0))
    target_sales = rec.get("target_sales")
    ach = rec.get("achievement_rate_pct")
    mom = rec.get("mom_growth_pct")
    prev_sales = rec.get("prev_sales")

    margin_str = f"{margin}%" if margin is not None else "산출 불가"
    target_str = _fmt_money(float(target_sales)) if target_sales is not None else "산출 불가"
    ach_str = f"{ach}%" if ach is not None else "산출 불가"
    mom_str = f"{mom}%" if mom is not None else "산출 불가"
    prev_str = _fmt_money(float(prev_sales)) if prev_sales is not None else "산출 불가"

    if issue_type == "Target Miss":
        gap = max(0.0, (float(target_sales) - sales) if target_sales is not None else sales * 0.2)
        expected_sales = round(gap * 0.6, 2)
        expected_profit = round(
            max(abs(profit) * 0.8 if profit < 0 else 0.0, expected_sales * 0.10), 2
        )
        cap = 15.0
        root_cause = (
            f"[{ym} | {reg_ko} · {cat_ko}] 목표 매출 {target_str} 대비 실제 매출액 {_fmt_money(sales)}로 "
            f"목표 달성률 {ach_str}(기준 80% 미만)에 그쳤으며, 평균 할인율 {discount}% 적용 결과 "
            f"영업이익 {_fmt_money(profit)}(영업이익률 {margin_str})로 수익성과 물량이 동반 부진했습니다."
        )
        actions = [
            f"{reg_ko} 권역 {cat_ko} 핵심 휴면·이탈 고객 대상 재공략 영업 점검 및 주간 진척률 관리",
            f"할인율 상한 {cap}% 내 성과 연동 인센티브(수량 조건부 장려금)로 목표 80% 이상 회복 유도",
            f"차월 목표 대비 부족분({_fmt_money(gap)}) 만회를 위한 조기 발주 프로모션 집중 배치",
        ]
    elif issue_type == "MoM Drop":
        drop_gap = max(0.0, (float(prev_sales) - sales) if prev_sales is not None else sales * 0.25)
        expected_sales = round(drop_gap * 0.5, 2)
        expected_profit = round(max(expected_sales * 0.12, abs(profit) * 0.5), 2)
        cap = 12.0
        root_cause = (
            f"[{ym} | {reg_ko} · {cat_ko}] 전월 매출액 {prev_str}에서 당월 {_fmt_money(sales)}로 "
            f"전월 대비 증감률 {mom_str}(기준 -15% 이하) 급락이 발생했고, 목표 달성률 {ach_str}, "
            f"영업이익 {_fmt_money(profit)}(영업이익률 {margin_str}, 평균 할인율 {discount}%)로 급격히 위축되었습니다."
        )
        actions = [
            f"{reg_ko} 권역 {cat_ko} 전월 대비 수주 급감({mom_str}) 원인 거래처별 이탈 여부 즉시 점검 및 복구",
            f"월초 조기 수주 물량 30% 선확보로 월말 급락 방지 및 평균 할인율 {cap}% 이내 방어",
            "반복 비수기 구간에 대한 선제적 연간 장기 공급 계약 전환 추진",
        ]
    else:  # Margin Erosion
        cap = 10.0 if discount >= 25.0 else 15.0
        expected_sales = round(sales * 0.10, 2)
        expected_profit = round(
            (abs(profit) + sales * 0.05) if profit < 0 else sales * 0.05, 2
        )
        root_cause = (
            f"[{ym} | {reg_ko} · {cat_ko}] 매출액 {_fmt_money(sales)}(목표 달성률 {ach_str}) 대비 "
            f"평균 할인율 {discount}% 과다 집행으로 영업이익 {_fmt_money(profit)}, "
            f"영업이익률 {margin_str}의 심각한 할인 수익성 악화가 발생했습니다."
        )
        actions = [
            f"{reg_ko} 권역 {cat_ko} 영업담당 임의 할인 전결권 축소 및 할인율 상한 {cap}% 준수 강제",
            "적자 유발 주문 건의 물류·할인 구조 재점검 및 고수익 제품군 연관 교차판매 의무화",
        ]

    return StrategyItem(
        priority=priority,
        target_segment=f"{ym} | {reg_ko} > {cat_ko}",
        issue_type=issue_type,
        root_cause=root_cause,
        action_plan=ActionPlan(
            actions=actions,
            recommended_discount_cap_pct=cap,
            owner=f"{reg_ko} 권역 영업팀 · {cat_ko} 카테고리 담당",
            expected_sales_recovery=expected_sales,
            expected_profit_recovery=expected_profit,
            expected_impact_summary=(
                f"차월 매출액 +{_fmt_money(expected_sales)} 및 영업이익 +{_fmt_money(expected_profit)} 회복 기대"
            ),
        ),
        cited_metrics=CitedMetrics(
            sales=sales,
            profit=profit,
            profit_margin_pct=margin,
            avg_discount_pct=discount,
            target_sales=float(target_sales) if target_sales is not None else None,
            achievement_rate_pct=ach,
            mom_growth_pct=mom,
            year_month=ym,
            region=reg,
            category=cat,
        ),
    )


def _apply_policy_overrides_to_strategies(
    strategies: list[StrategyItem],
    overrides: dict[str, tuple[float, str]],
) -> list[StrategyItem]:
    """Tighten offline strategy discount caps when uploaded policy docs impose stricter limits."""
    if not overrides:
        return strategies
    updated: list[StrategyItem] = []
    for item in strategies:
        cat = normalize_entity_to_english(item.cited_metrics.category)
        if cat and cat in overrides:
            max_cap, doc_name = overrides[cat]
            cur_cap = item.action_plan.recommended_discount_cap_pct
            if max_cap < cur_cap:
                new_actions = [
                    f"[{doc_name}] {ko_category(cat)} 할인 상한 {max_cap:.1f}% 이하 엄수 및 고수익 번들 패키지 전환",
                    *item.action_plan.actions,
                ]
                new_ap = item.action_plan.model_copy(
                    update={
                        "recommended_discount_cap_pct": max_cap,
                        "actions": new_actions[:4],
                        "expected_impact_summary": (
                            f"신규 정책({doc_name}) 기준 할인 상한 {max_cap:.1f}% 적용 시 "
                            f"영업이익 약 +{_fmt_money(item.action_plan.expected_profit_recovery)} 개선 기대"
                        ),
                    }
                )
                updated.append(item.model_copy(update={"action_plan": new_ap}))
                continue
        updated.append(item)
    return updated


def _generate_offline_strategies(
    summary: dict[str, Any],
    source_summary_path: str,
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
) -> StrategyPlan:
    """Deterministically generate grounded 4-element strategies without an LLM API."""
    under = summary.get("underperforming_segments", {})
    subcat_erosions = under.get("margin_erosion", {}).get("by_sub_category", [])
    multi_critical = under.get("multi_flag_critical", [])
    target_misses = under.get("target_miss", [])
    mom_drops = under.get("mom_drop", {}).get("by_region_category_month", [])
    seg_erosions = under.get("margin_erosion", {}).get(
        "by_region_category_month", []
    )

    strategies: list[StrategyItem] = []
    seen_segments: set[tuple[str, str, str]] = set()
    priority = 1

    # 1. Top Margin Erosion Sub-Categories (Tables, Bookcases, Machines, etc.)
    for sub in subcat_erosions[:3]:
        strategies.append(_build_subcat_margin_strategy(sub, priority=priority))
        priority += 1

    # 2. Top Target Miss (prefer non-zero sales multi-flag critical, else first target_miss)
    miss_candidates = [
        r for r in multi_critical if "target_miss" in r.get("flags", []) and r["sales"] > 0
    ] or [r for r in target_misses if r["sales"] > 0] or target_misses
    if miss_candidates:
        rec = miss_candidates[0]
        seen_segments.add((rec["year_month"], rec["region"], rec["category"]))
        strategies.append(
            _build_segment_strategy(rec, issue_type="Target Miss", priority=priority)
        )
        priority += 1

    # 3. Top MoM Drop (prefer non-zero sales unseen segment)
    mom_candidates = [
        r
        for r in mom_drops
        if r["sales"] > 0
        and (r["year_month"], r["region"], r["category"]) not in seen_segments
    ] or [
        r
        for r in mom_drops
        if (r["year_month"], r["region"], r["category"]) not in seen_segments
    ] or mom_drops
    if mom_candidates:
        rec = mom_candidates[0]
        seen_segments.add((rec["year_month"], rec["region"], rec["category"]))
        strategies.append(
            _build_segment_strategy(rec, issue_type="MoM Drop", priority=priority)
        )
        priority += 1

    # 4. Worst monthly Margin Erosion segment not yet covered
    seg_erosion_candidates = [
        r
        for r in seg_erosions
        if (r["year_month"], r["region"], r["category"]) not in seen_segments
    ]
    if seg_erosion_candidates:
        rec = seg_erosion_candidates[0]
        seen_segments.add((rec["year_month"], rec["region"], rec["category"]))
        strategies.append(
            _build_segment_strategy(rec, issue_type="Margin Erosion", priority=priority)
        )
        priority += 1

    # Fallback if summary had minimal data (e.g., synthetic unit tests)
    if not strategies:
        for reg in summary.get("by_region", [])[:1]:
            reg_ko = ko_region(reg["region"])
            sales = float(reg["sales"])
            profit = float(reg["profit"])
            margin = reg.get("profit_margin_pct")
            discount = float(reg["avg_discount_pct"])
            strategies.append(
                StrategyItem(
                    priority=1,
                    target_segment=f"{reg_ko} 권역 전체",
                    issue_type="Target Miss",
                    root_cause=(
                        f"[{reg_ko}] 매출액 {_fmt_money(sales)}, 영업이익 {_fmt_money(profit)}, "
                        f"영업이익률 {margin}% 수준으로 권역별 수익 구조 점검이 필요합니다."
                    ),
                    action_plan=ActionPlan(
                        actions=["권역 내 핵심 품목 할인율 관리 및 영업 파이프라인 재정비"],
                        recommended_discount_cap_pct=15.0,
                        owner=f"{reg_ko} 권역 영업팀",
                        expected_sales_recovery=round(sales * 0.05, 2),
                        expected_profit_recovery=round(max(sales * 0.02, 0.0), 2),
                        expected_impact_summary="권역 영업 효율 5% 개선 기대",
                    ),
                    cited_metrics=CitedMetrics(
                        sales=sales,
                        profit=profit,
                        profit_margin_pct=margin,
                        avg_discount_pct=discount,
                        target_sales=reg.get("target_sales"),
                        achievement_rate_pct=reg.get("achievement_rate_pct"),
                        region=reg["region"],
                    ),
                )
            )

    overrides = extract_policy_discount_overrides(extra_policy_docs)
    strategies = _apply_policy_overrides_to_strategies(strategies, overrides)

    kpi = summary.get("overall_kpi", {})
    counts = under.get("summary_counts", {})
    margin_val = kpi.get("overall_profit_margin_pct")
    margin_text = f"{margin_val}%" if margin_val is not None else "산출 불가"
    ach_val = kpi.get("overall_achievement_rate_pct")
    ach_text = (
        f"목표 달성률 {ach_val}%"
        if ach_val is not None
        else "목표 미설정(달성률 산출 불가)"
    )
    exec_diag = (
        f"전사 누적 매출액 {_fmt_money(float(kpi.get('total_sales', 0.0)))}, "
        f"총 영업이익 {_fmt_money(float(kpi.get('total_profit', 0.0)))}("
        f"영업이익률 {margin_text}), {ach_text}로 외형 대비 할인 과다("
        f"평균 할인율 {kpi.get('avg_discount_pct')}%)에 따른 수익성 누수가 핵심 위험 요인입니다. "
        f"3중 저성과 탐지 결과 목표 미달 {counts.get('target_miss_count', 0)}건, "
        f"할인 수익성 악화 세부 품목 {counts.get('margin_erosion_sub_category_count', 0)}개·"
        f"월별 구간 {counts.get('margin_erosion_segment_count', 0)}건, "
        f"복합 위기 구간 {counts.get('multi_flag_critical_count', 0)}건이 식별되었습니다."
    )

    return StrategyPlan(
        generated_at=datetime.now(timezone.utc).isoformat(),
        execution_mode="offline_rule_based",
        engine_mode=ENGINE_MODE_OFFLINE,
        model_name=None,
        prompt_version="v3",
        source_summary_path=source_summary_path,
        overall_grounding_verified=False,
        verified_count=0,
        total_strategies=len(strategies),
        executive_diagnosis=exec_diag,
        strategies=strategies,
    )


def _parse_float(value: Any, default: float) -> float:
    """Safely parse numeric LLM values (including strings like '15%' or '$1,200')."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^0-9.\-]", "", value)
        if cleaned and cleaned not in ("-", ".", "-."):
            try:
                return float(cleaned)
            except ValueError:
                pass
    return default


def _normalize_llm_plan_payload(
    raw_json: dict[str, Any],
    execution_mode: ExecutionMode,
    engine_mode: str,
    source_label: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Ensure required top-level metadata and item action_plan fields conform to schema."""
    raw_strategies = raw_json.get("strategies") or []
    if isinstance(raw_strategies, list):
        for idx, item in enumerate(raw_strategies, start=1):
            if not isinstance(item, dict):
                continue
            item.setdefault("priority", idx)
            ap = item.get("action_plan")
            if not isinstance(ap, dict):
                ap = {}
                item["action_plan"] = ap
            actions = ap.get("actions")
            if isinstance(actions, str):
                ap["actions"] = [actions.strip()] if actions.strip() else []
            elif isinstance(actions, list):
                ap["actions"] = [str(a).strip() for a in actions if str(a).strip()]
            else:
                ap["actions"] = []
            if not ap["actions"]:
                ap["actions"] = ["할인 상한 적용 및 수익성 중심 영업 관리 강화"]

            cap = _parse_float(ap.get("recommended_discount_cap_pct"), 15.0)
            ap["recommended_discount_cap_pct"] = max(0.0, min(50.0, cap))
            ap["expected_sales_recovery"] = max(
                0.0, _parse_float(ap.get("expected_sales_recovery"), 0.0)
            )
            ap["expected_profit_recovery"] = max(
                0.0, _parse_float(ap.get("expected_profit_recovery"), 0.0)
            )
            if not str(ap.get("owner") or "").strip():
                ap["owner"] = "영업기획팀"
            if not str(ap.get("expected_impact_summary") or "").strip():
                ap["expected_impact_summary"] = "할인 통제 및 수익성 정상화 기대"

            cm = item.get("cited_metrics")
            if isinstance(cm, dict):
                for num_field in NUMERIC_FIELDS:
                    if num_field in cm and cm[num_field] is not None:
                        cm[num_field] = _parse_float(cm[num_field], 0.0)
                for id_key in ("region", "category", "sub_category"):
                    raw_id = cm.get(id_key)
                    if raw_id is not None:
                        norm = normalize_entity_to_english(str(raw_id))
                        cm[id_key] = norm if norm else None
                ym_val = cm.get("year_month")
                if ym_val is not None and not str(ym_val).strip():
                    cm["year_month"] = None

    if not str(raw_json.get("executive_diagnosis") or "").strip():
        raw_json["executive_diagnosis"] = "AI 기반 영업 성과 및 저성과 구간 진단 결과입니다."

    raw_json["execution_mode"] = execution_mode
    raw_json["engine_mode"] = engine_mode
    raw_json["model_name"] = model_name
    raw_json["prompt_version"] = "v3"
    raw_json["source_summary_path"] = source_label
    raw_json.setdefault("generated_at", datetime.now(timezone.utc).isoformat())
    raw_json["overall_grounding_verified"] = False
    raw_json["verified_count"] = 0
    raw_json["total_strategies"] = len(raw_strategies)
    return raw_json


def _attach_policy_citations(
    plan: StrategyPlan,
    kb_dir: str | Path,
    extra_policy_docs: Sequence[tuple[str, str]] | None,
    offline: bool,
) -> StrategyPlan:
    """Attach top-3 deduplicated policy/culture references to each StrategyItem via batch RAG."""
    if not plan.strategies:
        return plan

    queries: list[str] = []
    for item in plan.strategies:
        issue_ko = (
            "할인 수익성 악화 적자 상한 출혈 할인 지양"
            if item.issue_type == "Margin Erosion"
            else (
                "목표 미달 달성률 장기 고객 신뢰"
                if item.issue_type == "Target Miss"
                else "전월 대비 급락 변동성 데이터 기반 피드백"
            )
        )
        queries.append(
            f"{item.target_segment} {issue_ko} {item.root_cause} 조직문화 할인 원칙"
        )

    batch_results = retrieve_policies_batch(
        queries=queries,
        kb_dir=kb_dir,
        extra_docs=extra_policy_docs,
        top_k=6,
        offline=offline,
    )

    updated_items: list[StrategyItem] = []
    rag_mode = "keyword_tfidf"
    for item, chunks in zip(plan.strategies, batch_results):
        if chunks:
            rag_mode = chunks[0].retrieval_mode

        seen_docs: set[str] = set()
        selected_chunks = []
        for c in chunks:
            if c.doc_name not in seen_docs:
                seen_docs.add(c.doc_name)
                selected_chunks.append(c)
            if len(selected_chunks) >= 3:
                break

        citations = [format_policy_citation(c) for c in selected_chunks]
        updated_items.append(
            item.model_copy(update={"policy_references": citations})
        )

    return plan.model_copy(update={"strategies": updated_items, "rag_mode": rag_mode})


def verify_policy_compliance(
    plan: StrategyPlan,
    graph_data: dict[str, Any] | None = None,
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
) -> StrategyPlan:
    """Enforce company archive discount caps and non-empty policy backing on every strategy."""
    effective_caps: dict[str, tuple[float, str]] = {
        "Furniture": (15.0, "discount_policy.md · 제1조"),
        "Office Supplies": (20.0, "discount_policy.md · 제2조"),
        "Technology": (18.0, "discount_policy.md · 제3조"),
    }

    if graph_data:
        for rule in graph_data.get("policy_governance", {}).get("rules", []):
            cat = str(rule.get("category", ""))
            eff_cap = rule.get("effective_cap_pct")
            eff_doc = str(rule.get("effective_doc") or "")
            if cat in effective_caps and eff_cap is not None:
                if float(eff_cap) < effective_caps[cat][0]:
                    effective_caps[cat] = (float(eff_cap), eff_doc)

    for cat, (ov_cap, ov_doc) in extract_policy_discount_overrides(extra_policy_docs).items():
        if cat in effective_caps and float(ov_cap) < effective_caps[cat][0]:
            effective_caps[cat] = (float(ov_cap), ov_doc)

    updated_items: list[StrategyItem] = []
    for item in plan.strategies:
        notes: list[str] = []
        compliant = True
        new_item = item

        cat = normalize_entity_to_english(item.cited_metrics.category)
        if cat and cat in effective_caps:
            max_cap, cap_doc = effective_caps[cat]
            proposed_cap = float(item.action_plan.recommended_discount_cap_pct)
            if proposed_cap > max_cap + 0.01:
                enforced_action = (
                    f"[사내 규정 자동 보정 · {cap_doc}] {ko_category(cat)} 허용 상한 {max_cap:.1f}% 준수 "
                    f"(초과 제안 {proposed_cap:.1f}% → {max_cap:.1f}% 조정)"
                )
                new_actions = [enforced_action, *item.action_plan.actions][:4]
                new_ap = item.action_plan.model_copy(
                    update={
                        "recommended_discount_cap_pct": max_cap,
                        "actions": new_actions,
                    }
                )
                new_item = item.model_copy(update={"action_plan": new_ap})
                notes.append(
                    f"할인 상한 자동 보정: {ko_category(cat)} 유효 상한 {max_cap:.1f}% ({cap_doc}) 초과 방지"
                )
            else:
                notes.append(
                    f"{ko_category(cat)} 유효 할인 상한 {max_cap:.1f}% 준수 확인 ({cap_doc})"
                )

        if not new_item.policy_references:
            compliant = False
            notes.append("연결된 사내 아카이브 근거 문서가 없어 재확인이 필요합니다.")
        else:
            notes.append(f"사내 아카이브 근거 {len(new_item.policy_references)}건 검증 완료")

        updated_items.append(
            new_item.model_copy(
                update={
                    "policy_compliant": compliant,
                    "policy_compliance_notes": notes,
                }
            )
        )

    all_compliant = bool(updated_items) and all(s.policy_compliant for s in updated_items)
    return plan.model_copy(
        update={
            "strategies": updated_items,
            "overall_policy_compliant": all_compliant,
        }
    )


def compute_policy_strategy_diff(
    prev_plan: StrategyPlan | None,
    new_plan: StrategyPlan,
    extra_doc_names: Sequence[str] = (),
) -> list[str]:
    """Summarize concrete strategy changes caused by newly added policy/culture docs."""
    notes: list[str] = []
    if extra_doc_names:
        cited_extra = [
            name
            for name in extra_doc_names
            if any(name in ref for s in new_plan.strategies for ref in s.policy_references)
        ]
        if cited_extra:
            notes.append(
                f"추가 정책 문서({', '.join(cited_extra)})가 전략 근거에 반영되었습니다."
            )

    if prev_plan is not None and prev_plan.strategies and new_plan.strategies:
        prev_caps = [s.action_plan.recommended_discount_cap_pct for s in prev_plan.strategies]
        new_caps = [s.action_plan.recommended_discount_cap_pct for s in new_plan.strategies]
        prev_min, new_min = min(prev_caps), min(new_caps)
        prev_avg = round(sum(prev_caps) / len(prev_caps), 1)
        new_avg = round(sum(new_caps) / len(new_caps), 1)
        if new_min < prev_min - 0.1 or new_avg < prev_avg - 0.1:
            notes.append(
                f"권장 할인 상한 기준 강화: 최소 상한 {prev_min:.1f}% → {new_min:.1f}% (평균 {prev_avg:.1f}% → {new_avg:.1f}%)"
            )
    return notes


def generate_strategy_plan(
    summary: dict[str, Any] | str | Path = "outputs/analysis_summary.json",
    output_path: str | Path | None = "outputs/strategy_plan.json",
    offline: bool = False,
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
    kb_dir: str | Path = DEFAULT_KB_DIR,
    graph_context: str = "",
    graph_data: dict[str, Any] | None = None,
) -> StrategyPlan:
    """Generate and grounding-verify M3 sales strategy plan (Pre-LLM Hybrid GraphRAG + NVIDIA NIM)."""
    summary_dict, source_label = _load_summary_dict(summary)
    plan: StrategyPlan | None = None
    fallback_reasons: list[str] = []
    policy_allowed_numbers: set[float] = set()
    active_vector_mode = get_active_vector_store_mode()

    if not offline:
        nvidia_key = get_api_key("NVIDIA_API_KEY")
        anthropic_key = get_api_key("ANTHROPIC_API_KEY")
        gemini_key = get_api_key("GEMINI_API_KEY")

        focus_segments = _select_focus_segments(summary_dict)
        queries = [
            "조직문화 출혈 할인 지양 장기 신뢰 연말 성수기 가구 할인 상한 적자 턴어라운드",
            *[q for _, q in focus_segments],
        ]
        batch_chunks = retrieve_policies_batch(
            queries=queries,
            kb_dir=kb_dir,
            extra_docs=extra_policy_docs,
            top_k=3,
            offline=False,
        )

        combined_context_chunks = list(batch_chunks[0]) if batch_chunks else []
        context_lines: list[str] = []
        if combined_context_chunks:
            context_lines.append("[전사 공통 지침]")
            for c in combined_context_chunks:
                context_lines.append(f"- [{format_policy_citation(c)}] {c.text}")

        for (seg_label, _), seg_chunks in zip(focus_segments, batch_chunks[1:]):
            if seg_chunks:
                context_lines.append(f"\n[구간별 맞춤 정책 - {seg_label}]")
                for c in seg_chunks[:2]:
                    context_lines.append(f"- [{format_policy_citation(c)}] {c.text}")
                    combined_context_chunks.append(c)

        if graph_data is not None:
            try:
                hybrid_res = hybrid_search_policy_and_graph(
                    query=" ".join(queries[:2]),
                    kb_dir=kb_dir,
                    extra_docs=extra_policy_docs,
                    graph_data=graph_data,
                    top_k=3,
                    offline=False,
                    use_neo4j=True,
                )
                active_vector_mode = str(hybrid_res.get("vector_mode") or active_vector_mode)
                if hybrid_res.get("formatted_context"):
                    context_lines.append("\n[Qdrant entity_ids → 지식 그래프 하이브리드 연결 근거]")
                    context_lines.append(str(hybrid_res["formatted_context"]))
                combined_context_chunks.extend(hybrid_res.get("chunks") or [])
            except Exception:
                pass

        if extra_policy_docs:
            existing_keys = {(c.doc_name, c.section_title) for c in combined_context_chunks}
            extra_only_chunks = load_policy_chunks(
                kb_dir=Path("__nonexistent_kb__"),
                extra_docs=extra_policy_docs,
            )
            extra_lines = []
            for ec in extra_only_chunks:
                if (ec.doc_name, ec.section_title) not in existing_keys:
                    combined_context_chunks.append(ec)
                    existing_keys.add((ec.doc_name, ec.section_title))
                extra_lines.append(f"- [{format_policy_citation(ec)}] {ec.text}")
            if extra_lines:
                context_lines.append("\n[추가 업로드 특별 지침 (최우선 적용)]")
                context_lines.extend(extra_lines)

        if graph_context:
            context_lines.append("\n[지식 그래프 기반 다중 홉 원인 · 규정 우선순위 · 실측 번들 근거]")
            context_lines.append(graph_context)

        policy_allowed_numbers = extract_numbers_from_chunks(combined_context_chunks)
        if graph_context:
            policy_allowed_numbers |= {abs(n) for n in _extract_numbers_from_text(graph_context)} | set(_extract_numbers_from_text(graph_context))
        policy_context = "\n".join(context_lines)
        prompt = build_v3_prompt(summary_dict, policy_context=policy_context)

        if nvidia_key:
            try:
                raw_json, used_model = _call_nvidia_nim_api(prompt, nvidia_key)
                normalized = _normalize_llm_plan_payload(
                    raw_json,
                    execution_mode="online_nvidia_nim",
                    engine_mode=ENGINE_MODE_NVIDIA,
                    source_label=source_label,
                    model_name=used_model,
                )
                plan = StrategyPlan.model_validate(normalized)
            except Exception as exc:
                fallback_reasons.append(f"NVIDIA NIM 호출 실패: {str(exc)[:180]}")
                plan = None

        if plan is None and anthropic_key:
            try:
                raw_json = _call_anthropic_api(prompt, anthropic_key)
                normalized = _normalize_llm_plan_payload(
                    raw_json,
                    execution_mode="online_anthropic",
                    engine_mode=ENGINE_MODE_ANTHROPIC,
                    source_label=source_label,
                )
                plan = StrategyPlan.model_validate(normalized)
            except Exception as exc:
                fallback_reasons.append(f"Anthropic 호출 실패: {str(exc)[:120]}")
                plan = None

        if plan is None and gemini_key:
            try:
                raw_json = _call_gemini_api(prompt, gemini_key)
                normalized = _normalize_llm_plan_payload(
                    raw_json,
                    execution_mode="online_gemini",
                    engine_mode=ENGINE_MODE_GEMINI,
                    source_label=source_label,
                )
                plan = StrategyPlan.model_validate(normalized)
            except Exception as exc:
                fallback_reasons.append(f"Gemini 호출 실패: {str(exc)[:120]}")
                plan = None

    if plan is None:
        plan = _generate_offline_strategies(
            summary_dict,
            source_summary_path=source_label,
            extra_policy_docs=extra_policy_docs,
        )
        if fallback_reasons:
            plan = plan.model_copy(
                update={"fallback_reason": " | ".join(fallback_reasons)}
            )
        # Ensure offline numbers from extra docs don't trigger false alarms either
        all_kb_chunks = load_policy_chunks(kb_dir=kb_dir, extra_docs=extra_policy_docs)
        policy_allowed_numbers = extract_numbers_from_chunks(all_kb_chunks)

    verified_plan = verify_grounding(
        plan,
        summary_dict,
        policy_allowed_numbers=policy_allowed_numbers,
    )
    cited_plan = _attach_policy_citations(
        verified_plan,
        kb_dir=kb_dir,
        extra_policy_docs=extra_policy_docs,
        offline=offline,
    ).model_copy(update={"vector_store_mode": active_vector_mode})
    final_plan = verify_policy_compliance(
        cited_plan,
        graph_data=graph_data,
        extra_policy_docs=extra_policy_docs,
    )

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            final_plan.model_dump_json(indent=2),
            encoding="utf-8",
        )

    return final_plan


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M3: Generate grounding-verified sales strategies from analysis_summary.json."
    )
    parser.add_argument(
        "--input",
        default="outputs/analysis_summary.json",
        help="Input M2 analysis_summary.json path.",
    )
    parser.add_argument(
        "--output",
        default="outputs/strategy_plan.json",
        help="Output strategy_plan.json path.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline rule-based strategy generation.",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    result = generate_strategy_plan(
        summary=args.input,
        output_path=args.output,
        offline=args.offline,
    )
    print(
        f"Saved strategy plan -> {args.output} | mode={result.execution_mode} | "
        f"verified={result.verified_count}/{result.total_strategies} "
        f"(overall={result.overall_grounding_verified})"
    )
