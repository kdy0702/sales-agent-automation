"""Shared Korean business terminology mappings for UI, strategy, and reports."""

from __future__ import annotations

import re

REGION_KO: dict[str, str] = {
    "West": "서부",
    "East": "동부",
    "Central": "중부",
    "South": "남부",
}

CATEGORY_KO: dict[str, str] = {
    "Furniture": "가구",
    "Office Supplies": "사무용품",
    "Technology": "IT 기기",
}

SUB_CATEGORY_KO: dict[str, str] = {
    "Tables": "테이블",
    "Bookcases": "책장",
    "Chairs": "의자",
    "Furnishings": "인테리어 소품",
    "Supplies": "사무 소모품",
    "Paper": "용지",
    "Binders": "바인더",
    "Storage": "수납용품",
    "Appliances": "사무 가전",
    "Art": "미술·문구",
    "Envelopes": "봉투",
    "Fasteners": "고정용품",
    "Labels": "라벨",
    "Machines": "사무기기",
    "Phones": "스마트폰·통신기기",
    "Accessories": "IT 액세서리",
    "Copiers": "복사기",
}

ISSUE_TYPE_KO: dict[str, str] = {
    "Target Miss": "목표 미달",
    "Margin Erosion": "할인 수익성 악화",
    "MoM Drop": "전월 대비 급락",
}

FLAG_KO: dict[str, str] = {
    "target_miss": "목표 미달",
    "margin_erosion": "할인 수익성 악화",
    "mom_drop": "전월 대비 급락",
}

EXECUTION_MODE_KO: dict[str, str] = {
    "online_nvidia_nim": "NVIDIA NIM (Live AI)",
    "offline_rule_based": "오프라인 규칙 엔진 (데모 모드)",
    "online_anthropic": "Anthropic Claude (Live AI)",
    "online_gemini": "Google Gemini (Live AI)",
}

_ALL_ENTITY_KO: dict[str, str] = {
    **REGION_KO,
    **CATEGORY_KO,
    **SUB_CATEGORY_KO,
}

_KO_TO_ENG: dict[str, str] = {
    **{eng.lower(): eng for eng in _ALL_ENTITY_KO},
    **{kor.lower(): eng for eng, kor in _ALL_ENTITY_KO.items()},
    "it기기": "Technology",
    "it 기기": "Technology",
    "테크": "Technology",
    "사무용품": "Office Supplies",
    "서부 권역": "West",
    "동부 권역": "East",
    "중부 권역": "Central",
    "남부 권역": "South",
    "서부권역": "West",
    "동부권역": "East",
    "중부권역": "Central",
    "남부권역": "South",
    "사무 소모품": "Supplies",
    "소모품": "Supplies",
}


def normalize_entity_to_english(value: str | None) -> str | None:
    """Normalize Korean or English Region/Category/Sub-Category back to canonical English key."""
    if value is None:
        return None
    stripped = str(value).strip()
    if not stripped:
        return None
    lowered = stripped.lower()
    if lowered in _KO_TO_ENG:
        return _KO_TO_ENG[lowered]
    for alias, eng in _KO_TO_ENG.items():
        if len(alias) >= 2 and alias in lowered and not any("a" <= ch <= "z" for ch in lowered):
            return eng
    return stripped


def ko_region(value: str | None) -> str:
    """Translate Superstore Region name to Korean."""
    if not value:
        return "전체"
    return REGION_KO.get(value, value)


def ko_category(value: str | None) -> str:
    """Translate Superstore Category name to Korean."""
    if not value:
        return "전체"
    return CATEGORY_KO.get(value, value)


def ko_sub_category(value: str | None) -> str:
    """Translate Superstore Sub-Category name to Korean."""
    if not value:
        return "전체"
    return SUB_CATEGORY_KO.get(value, value)


def ko_issue_type(value: str | None) -> str:
    """Translate M3 issue_type to natural Korean business term."""
    if not value:
        return "기타"
    return ISSUE_TYPE_KO.get(value, value)


def ko_flag(value: str | None) -> str:
    """Translate M2 underperformance flag to Korean."""
    if not value:
        return "정상"
    return FLAG_KO.get(value, value)


def ko_execution_mode(value: str | None) -> str:
    """Translate execution_mode identifier to Korean display label."""
    if not value:
        return "자동 분석"
    return EXECUTION_MODE_KO.get(value, value)


def matches_identifier_in_text(raw_value: str, text: str) -> bool:
    """Check if raw_value or its Korean equivalent appears in text."""
    text_lower = text.lower()
    if raw_value.lower() in text_lower:
        return True
    ko_val = _ALL_ENTITY_KO.get(raw_value)
    if ko_val and ko_val.lower() in text_lower:
        return True
    return False


_RAW_METRIC_KO: dict[str, str] = {
    "weighted_avg_discount_pct": "매출가중 평균 할인율",
    "avg_discount_pct": "평균 할인율",
    "profit_margin_pct": "영업이익률",
    "achievement_rate_pct": "목표 달성률",
    "mom_growth_pct": "전월 대비 증감률",
    "mom_drop": "전월 대비 급락",
    "target_miss": "목표 미달",
    "margin_erosion": "할인 수익성 악화",
}


def localize_segment_text(text: str) -> str:
    """Replace any remaining raw English Region/Category/Sub-Category or metric tokens with Korean."""
    result = text
    for raw_key, kor in sorted(_RAW_METRIC_KO.items(), key=lambda kv: -len(kv[0])):
        result = re.sub(rf"\b{re.escape(raw_key)}\b", kor, result, flags=re.IGNORECASE)
    for eng, kor in sorted(_ALL_ENTITY_KO.items(), key=lambda kv: -len(kv[0])):
        result = re.sub(rf"\b{re.escape(eng)}\b", kor, result)
    for eng, kor in ISSUE_TYPE_KO.items():
        result = re.sub(rf"\b{re.escape(eng)}\b", kor, result)
    # Collapse duplicate parentheticals created after translation, e.g. '의자(의자)' -> '의자'
    result = re.sub(r"([가-힣A-Za-z0-9]+)\(\1\)", r"\1", result)
    return result
