"""Shared Korean business terminology mappings and rapidfuzz entity resolution."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Sequence

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover - pure-Python difflib fallback
    _rf_fuzz = None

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
    "테크놀로지": "Technology",
    "사무용품": "Office Supplies",
    "오피스용품": "Office Supplies",
    "오피스": "Office Supplies",
    "가구류": "Furniture",
    "테이블류": "Tables",
    "책장류": "Bookcases",
    "의자류": "Chairs",
    "액세서리": "Accessories",
    "스마트폰": "Phones",
    "통신기기": "Phones",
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

_KO_SUFFIXES: tuple[str, ...] = (
    "카테고리",
    "세부품목",
    "권역팀",
    "영업팀",
    "제품군",
    "권역",
    "지역",
    "품목",
    "제품",
    "부문",
    "류",
    "군",
)


def _fuzz_ratio(a: str, b: str) -> float:
    """Compute 0..100 similarity via rapidfuzz (NFKD Jamo-normalized for Hangul typos)."""
    norm_a = unicodedata.normalize("NFKD", a)
    norm_b = unicodedata.normalize("NFKD", b)
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(norm_a, norm_b))
    return round(SequenceMatcher(None, norm_a, norm_b).ratio() * 100.0, 2)


def _strip_entity_suffix(text: str) -> str:
    cleaned = text.strip()
    for suf in _KO_SUFFIXES:
        if len(cleaned) > len(suf) + 1 and cleaned.endswith(suf):
            return cleaned[: -len(suf)].strip()
    return cleaned


def resolve_entity_alias(
    value: str | None,
    threshold: float = 82.0,
) -> tuple[str | None, float, str]:
    """Resolve Korean/English/typo entity text to canonical Superstore English key.

    Returns (resolved_key, similarity_score, method).
    """
    if value is None:
        return None, 0.0, "unmatched"
    stripped = str(value).strip()
    if not stripped:
        return None, 0.0, "unmatched"

    lowered = stripped.lower()
    if lowered in _KO_TO_ENG:
        return _KO_TO_ENG[lowered], 100.0, "exact"

    suffix_trimmed = _strip_entity_suffix(stripped)
    trimmed_lower = suffix_trimmed.lower()
    if trimmed_lower in _KO_TO_ENG:
        return _KO_TO_ENG[trimmed_lower], 98.0, "suffix_exact"

    for alias, eng in _KO_TO_ENG.items():
        if len(alias) >= 2 and alias in lowered and not any("a" <= ch <= "z" for ch in lowered):
            return eng, 95.0, "substring"

    # Fuzzy match via rapidfuzz.fuzz.ratio (or difflib fallback)
    probe = trimmed_lower if len(trimmed_lower) >= 2 else lowered
    if len(probe) >= 2:
        probe_is_ascii = probe.isascii()
        best_score = 0.0
        best_eng: str | None = None
        for alias, eng in _KO_TO_ENG.items():
            # Avoid noisy cross-script false matches (e.g. short English vs Korean)
            if probe_is_ascii != alias.isascii():
                continue
            score = _fuzz_ratio(probe, alias)
            if score > best_score:
                best_score = score
                best_eng = eng
        if best_eng is not None and best_score >= threshold:
            method = "fuzzy_rapidfuzz" if _rf_fuzz is not None else "fuzzy_difflib"
            return best_eng, round(best_score, 2), method

    return stripped, 0.0, "unmatched"


def normalize_entity_to_english(
    value: str | None,
    fuzzy_threshold: float = 82.0,
) -> str | None:
    """Normalize Korean or English Region/Category/Sub-Category back to canonical English key."""
    resolved, _, _ = resolve_entity_alias(value, threshold=fuzzy_threshold)
    return resolved


def canonical_entity_id(english_key: str) -> str | None:
    """Map canonical English Region/Category/Sub-Category to Graph entity ID."""
    if english_key in REGION_KO:
        return f"region:{english_key}"
    if english_key in CATEGORY_KO:
        return f"category:{english_key}"
    if english_key in SUB_CATEGORY_KO:
        return f"sub:{english_key}"
    return None


def get_entity_aliases(canonical_english: str) -> list[str]:
    """Return known bilingual aliases for a canonical Superstore entity key."""
    aliases: list[str] = [canonical_english]
    ko_val = _ALL_ENTITY_KO.get(canonical_english)
    if ko_val and ko_val not in aliases:
        aliases.append(ko_val)
    for alias, eng in _KO_TO_ENG.items():
        if eng == canonical_english and alias not in [a.lower() for a in aliases]:
            aliases.append(alias)
    return aliases


def extract_canonical_entity_ids(
    text: str,
    fuzzy_threshold: float = 84.0,
) -> list[str]:
    """Extract sorted canonical Graph entity_ids ('region:*', 'category:*', 'sub:*') from free text."""
    if not text or not text.strip():
        return []

    found_ids: set[str] = set()
    lowered = text.lower()

    # 1. Exact phrase/substring hits
    for alias, eng in _KO_TO_ENG.items():
        if alias.isascii():
            if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}\b", lowered):
                cid = canonical_entity_id(eng)
                if cid:
                    found_ids.add(cid)
        else:
            if len(alias) >= 2 and alias in lowered:
                cid = canonical_entity_id(eng)
                if cid:
                    found_ids.add(cid)

    # 2. Token + bigram rapidfuzz resolution (handles typos/suffixes like '테이불', '중부권역', 'Bookcase')
    raw_tokens = re.findall(r"[가-힣a-zA-Z0-9]+", text)
    candidates = list(raw_tokens)
    for i in range(len(raw_tokens) - 1):
        candidates.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")

    for tok in candidates:
        if len(tok) < 2:
            continue
        eng, score, method = resolve_entity_alias(tok, threshold=fuzzy_threshold)
        if eng and method != "unmatched" and score >= fuzzy_threshold:
            cid = canonical_entity_id(eng)
            if cid:
                found_ids.add(cid)

    return sorted(found_ids)


def merge_fuzzy_entity_names(
    names: Sequence[str],
    threshold: float = 85.0,
) -> dict[str, dict[str, Any]]:
    """Cluster duplicate/alias entity mentions via rapidfuzz (threshold >= 85) with canonical_id + aliases."""
    merged: dict[str, dict[str, Any]] = {}

    for raw_name in names:
        clean = str(raw_name).strip()
        if not clean:
            continue

        eng, score, method = resolve_entity_alias(clean, threshold=threshold)
        if eng and method != "unmatched":
            cid = canonical_entity_id(eng) or f"entity:{eng.lower()}"
            ko_name = _ALL_ENTITY_KO.get(eng, eng)
            entry = merged.setdefault(
                cid,
                {
                    "canonical_id": cid,
                    "canonical_name": ko_name,
                    "canonical_english": eng,
                    "aliases": [],
                },
            )
            if clean not in entry["aliases"]:
                entry["aliases"].append(clean)
            if eng not in entry["aliases"]:
                entry["aliases"].append(eng)
            if ko_name not in entry["aliases"]:
                entry["aliases"].append(ko_name)
            continue

        # Free-text entity clustering (no Superstore exact/fuzzy dictionary hit)
        matched_cid: str | None = None
        compact_clean = re.sub(r"\s+", "", clean.lower())
        for cid, entry in merged.items():
            for existing_alias in [entry["canonical_name"], *entry["aliases"]]:
                compact_exist = re.sub(r"\s+", "", str(existing_alias).lower())
                if _fuzz_ratio(compact_clean, compact_exist) >= threshold:
                    matched_cid = cid
                    break
            if matched_cid is not None:
                break

        if matched_cid is not None:
            if clean not in merged[matched_cid]["aliases"]:
                merged[matched_cid]["aliases"].append(clean)
        else:
            slug = re.sub(r"[^a-z0-9가-힣]+", "_", clean.lower()).strip("_") or "entity"
            cid = f"entity:{slug}"
            merged[cid] = {
                "canonical_id": cid,
                "canonical_name": clean,
                "canonical_english": None,
                "aliases": [clean],
            }

    return merged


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
    "flag_count": "저성과 경고 항목 수",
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
