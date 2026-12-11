"""Sales-Rep Assistant Chatbot grounded strictly in company archive policies & live M2 metrics."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Sequence

from src.agent import NVIDIA_FALLBACK_MODELS, NVIDIA_NIM_BASE_URL, get_api_key
from src.localization import extract_canonical_entity_ids, ko_category, ko_region, ko_sub_category
from src.rag import DEFAULT_KB_DIR, PolicyChunk, extract_policy_discount_overrides, format_policy_citation
from src.vector_store import hybrid_search_policy_and_graph

SALES_REP_QUICK_QUESTIONS: list[str] = [
    "중부 고객이 테이블 22% 할인 요구하는데 가능해? 승인 절차 알려줘",
    "테이블 단품 할인 대신 어떤 상품과 묶어서 제안하면 좋을까?",
    "경쟁사가 25% 싸게 준다는데 가격 저항 대응 멘트 알려줘",
    "우리 회사 출혈 할인 원칙과 직급별 할인 전결권 기준이 뭐야?",
]

_IN_SCOPE_TERMS: tuple[str, ...] = (
    "영업",
    "세일즈",
    "매출",
    "이익",
    "마진",
    "할인",
    "상한",
    "전결",
    "결재",
    "본부장",
    "번들",
    "묶음",
    "패키지",
    "견적",
    "제안",
    "고객",
    "거래처",
    "계약",
    "리베이트",
    "장려금",
    "권역",
    "실적",
    "목표",
    "달성",
    "적자",
    "허수",
    "급락",
    "턴어라운드",
    "성공사례",
    "출혈",
    "밀어내기",
    "조직문화",
    "영업문화",
    "반론",
    "저항",
    "멘트",
    "스크립트",
    "경쟁사",
    "moq",
    "배송비",
    "운임",
    "수주",
    "보류",
    "hold",
    "휴면",
    "이탈",
    "플레이북",
    "인센티브",
    "가구",
    "테이블",
    "책장",
    "의자",
    "사무용품",
    "소모품",
    "바인더",
    "용지",
    "수납",
    "사무기기",
    "복사기",
    "서부",
    "동부",
    "중부",
    "남부",
    "texas",
    "illinois",
    "q4",
    "성수기",
    "lta",
)

_OUT_OF_SCOPE_HINTS: tuple[str, ...] = (
    "출장비",
    "숙박비",
    "항공권",
    "법인카드",
    "식대",
    "야근수당",
    "연차",
    "반차",
    "휴가",
    "병가",
    "경조사",
    "복리후생",
    "주차",
    "기숙사",
    "날씨",
    "주가",
    "코스피",
    "환율",
    "레시피",
    "맛집",
)


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned


def _normalize_chatbot_markdown(text: str) -> str:
    """Downgrade oversized # headings to bold lines so narrow chat panes stay proportionate."""
    normalized = re.sub(r"(?m)^\s*#{1,4}\s+(.+?)\s*$", r"**\1**", text or "")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _is_question_in_archive_scope(
    question: str,
    chunks: Sequence[PolicyChunk],
    matched_entities: Sequence[str],
) -> bool:
    """Verify the question relates to sales policies, cases, bundles, or sales performance."""
    q_lower = question.lower().strip()
    if not q_lower:
        return False

    has_sales_term = any(term in q_lower for term in _IN_SCOPE_TERMS) or bool(matched_entities)
    has_non_sales_hint = any(hint in q_lower for hint in _OUT_OF_SCOPE_HINTS)

    if has_non_sales_hint and not has_sales_term:
        return False
    if has_sales_term:
        return True

    if not chunks:
        return False

    top = chunks[0]
    mode = top.retrieval_mode
    if mode == "qdrant_nvidia_rerank":
        return float(top.score) > 0.0
    if mode in ("qdrant_nvidia_embed", "nvidia_embed"):
        return float(top.score) >= 0.38
    return float(top.score) >= 0.25


def _lookup_live_sales_facts(
    matched_entities: Sequence[str],
    summary: dict[str, Any] | None = None,
    graph_data: dict[str, Any] | None = None,
) -> list[str]:
    """Extract deterministic M2 sales numbers for entities mentioned in the query/chunks."""
    summary_data = summary or {}
    if not summary_data:
        return []
    facts: list[str] = []
    kpi = summary_data.get("overall_kpi", {})
    if kpi:
        margin = kpi.get("overall_profit_margin_pct")
        ach = kpi.get("overall_achievement_rate_pct")
        facts.append(
            f"- [전사 현재 조회 실적] 매출액 ${float(kpi.get('total_sales') or 0):,.2f}, "
            f"영업이익 ${float(kpi.get('total_profit') or 0):,.2f} "
            f"(이익률 {margin if margin is not None else '산출 불가'}%, "
            f"목표 달성률 {ach if ach is not None else '산출 불가'}%, "
            f"평균 할인율 {kpi.get('avg_discount_pct')}%)"
        )

    entity_set = set(matched_entities)
    for r in summary_data.get("by_region", []):
        if f"region:{r['region']}" in entity_set:
            facts.append(
                f"- [권역 실적 · {ko_region(r['region'])}] 매출액 ${r['sales']:,.2f}, "
                f"영업이익 ${r['profit']:,.2f} (이익률 {r.get('profit_margin_pct')}%, "
                f"평균 할인율 {r.get('avg_discount_pct')}%, 목표 달성률 {r.get('achievement_rate_pct')}%)"
            )

    for c in summary_data.get("by_category", []):
        if f"category:{c['category']}" in entity_set:
            facts.append(
                f"- [카테고리 실적 · {ko_category(c['category'])}] 매출액 ${c['sales']:,.2f}, "
                f"영업이익 ${c['profit']:,.2f} (이익률 {c.get('profit_margin_pct')}%, 평균 할인율 {c.get('avg_discount_pct')}%)"
            )

    for s in summary_data.get("by_sub_category", []):
        if f"sub:{s['sub_category']}" in entity_set:
            facts.append(
                f"- [세부 품목 실적 · {ko_sub_category(s['sub_category'])}] 매출액 ${s['sales']:,.2f}, "
                f"영업이익 ${s['profit']:,.2f} (이익률 {s.get('profit_margin_pct')}%, 평균 할인율 {s.get('avg_discount_pct')}%)"
            )

    if graph_data:
        for b in graph_data.get("bundle_recommendations", [])[:4]:
            if f"sub:{b['loss_sub_category']}" in entity_set or f"sub:{b['partner_sub_category']}" in entity_set:
                facts.append(
                    f"- [실측 공동구매 번들] '{b['loss_sub_category_ko']}' + '{b['partner_sub_category_ko']}': "
                    f"동반 주문 {b['co_orders']}건, 파트너 누적 흑자 +${b['partner_total_profit']:,.2f}"
                )

    return facts


def _lookup_governance_rules(
    matched_entities: Sequence[str],
    graph_data: dict[str, Any] | None = None,
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    """Summarize effective category discount caps (including Q4/PDF overrides even before CSV upload)."""
    if graph_data:
        rules = graph_data.get("policy_governance", {}).get("rules", [])
    else:
        overrides = extract_policy_discount_overrides(extra_policy_docs)
        rules = [
            {
                "category": "Furniture",
                "category_ko": "가구",
                "effective_cap_pct": 15.0,
                "effective_doc": "discount_policy.md · 제1조",
                "overridden": False,
            },
            {
                "category": "Office Supplies",
                "category_ko": "사무용품",
                "effective_cap_pct": 20.0,
                "effective_doc": "discount_policy.md · 제2조",
                "overridden": False,
            },
            {
                "category": "Technology",
                "category_ko": "IT 기기",
                "effective_cap_pct": 18.0,
                "effective_doc": "discount_policy.md · 제3조",
                "overridden": False,
            },
        ]
        for rule in rules:
            cat = str(rule["category"])
            if cat in overrides and float(overrides[cat][0]) < float(rule["effective_cap_pct"]):
                rule["effective_cap_pct"] = float(overrides[cat][0])
                rule["effective_doc"] = str(overrides[cat][1])
                rule["overridden"] = True

    entity_set = set(matched_entities)
    lines: list[str] = []
    for rule in rules:
        cat_cid = f"category:{rule['category']}"
        if not entity_set or cat_cid in entity_set or any(e.startswith("sub:") for e in entity_set):
            ov_tag = " [특별 지침 최우선 적용]" if rule.get("overridden") else ""
            lines.append(
                f"- {rule['category_ko']} 최대 할인 상한: {rule['effective_cap_pct']:.1f}% "
                f"(근거: {rule['effective_doc']}{ov_tag})"
            )
    return lines


def _build_offline_sales_answer(
    question: str,
    chunks: Sequence[PolicyChunk],
    graph_facts: Sequence[dict[str, Any]],
    live_facts: Sequence[str],
    gov_lines: Sequence[str],
) -> str:
    """Build a crisp, strictly archive-grounded Korean coaching response without external LLM."""
    q_lower = question.lower()
    sections: list[str] = []

    sections.append("**사내 영업 아카이브(내규·플레이북·성공사례) 및 실측 데이터 확인 결과입니다.**")

    # 1. Discount / Approval summary when relevant
    if gov_lines and any(k in q_lower for k in ("할인", "상한", "승인", "전결", "프로모션", "가격", "%")):
        sections.append("\n**1) 적용 가능한 할인 상한 기준**")
        sections.extend(gov_lines)
        if any(k in q_lower for k in ("승인", "초과", "20", "22", "25", "요구")):
            sections.append(
                "- 상한 초과 또는 예상 영업이익률 5% 미만 주문은 시스템상 자동 보류(Hold)되며, "
                "단품 대안(번들·리베이트) 제시 후 **영업본부장 사전 서면 승인**(회신 SLA 영업일 24시간 · 긴급 4시간)이 필요합니다. "
                "25% 초과 또는 적자 수주는 CFO 공동 승인 대상입니다."
            )

    # 2. Archive clauses & turnaround cases
    if chunks:
        sections.append("\n**2) 관련 사내 규정 · 현장 플레이북 · 성공 사례**")
        for ch in chunks[:3]:
            cite = format_policy_citation(ch)
            body_lines = [ln.strip() for ln in ch.text.splitlines() if ln.strip()]
            # Drop duplicated heading line if identical to section title
            snippet_lines = [
                ln for ln in body_lines[1:]
            ] if len(body_lines) > 1 and body_lines[0] in ch.section_title else body_lines
            excerpt = " ".join(snippet_lines)[:260].strip()
            sections.append(f"- **[{cite}]** {excerpt}")

    # 3. Verified bundles & loss path context
    bundle_facts = [f for f in graph_facts if f.get("relation") == "CO_PURCHASED_WITH"]
    if bundle_facts:
        sections.append("\n**3) 실측 동일 주문 기반 추천 번들**")
        for bf in bundle_facts[:3]:
            sections.append(
                f"- **{bf['source']} + {bf['target']}** ({bf['detail']})"
            )

    # 4. Exact live sales metrics (filtered to relevant lines)
    relevant_live = live_facts[:4]
    if relevant_live:
        sections.append("\n**4) 현재 데이터 실측 참고 수치**")
        sections.extend(relevant_live)

    return "\n".join(sections)


def _call_sales_coach_llm(
    question: str,
    evidence_block: str,
    chat_history: Sequence[dict[str, str]] | None,
    api_key: str,
) -> str:
    """Call NVIDIA NIM with strict Closed-Book Corporate Archive Coach prompt."""
    from openai import OpenAI

    client = OpenAI(
        base_url=NVIDIA_NIM_BASE_URL,
        api_key=api_key,
        timeout=25.0,
        max_retries=0,
    )

    preferred = os.getenv("NVIDIA_MODEL", "").strip()
    candidates = [m for m in (preferred, *NVIDIA_FALLBACK_MODELS) if m]

    history_msgs: list[dict[str, str]] = []
    for msg in (chat_history or [])[-4:]:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            history_msgs.append({"role": role, "content": content[:500]})

    system_prompt = (
        "당신은 우리 회사 세일즈 팀원(영업 담당자)을 지원하는 '사내 영업 내규·아카이브 코치'입니다.\n"
        "엄격한 원칙:\n"
        "1. 반드시 아래 근거 자료와 실측 영업 수치에 적힌 내용만 근거로 답변하세요.\n"
        "2. 사내 문서에 없는 할인 규정, 임의 승인권자, 임의 번들 상품, 존재하지 않는 숫자를 절대 지어내지 마세요(환각 금지).\n"
        "3. 근거에 없는 항목을 질문받으면 '현재 사내 영업 아카이브에 해당 기준이 등록되어 있지 않아 영업기획팀 확인이 필요합니다'라고 솔직히 답하세요.\n"
        "4. 답변 본문 또는 끝에 참고한 [파일명 · 조항/페이지] 출처를 반드시 명시하고, 세일즈 팀원이 현장에서 바로 쓸 수 있게 간결하고 실무적으로 답하세요.\n"
        "5. 기술 스택 이름(Qdrant, Neo4j, 임베딩, 리랭커 등)은 절대 언급하지 말고 비즈니스 용어만 사용하세요.\n"
        "6. 좁은 사이드 챗봇 창에 표시되므로 큰 마크다운 제목(#, ##, ###)은 쓰지 말고, **굵은 소제목**과 짧은 글머리 기호(-)로 간결하게 구성하세요.\n"
        "7. '시즌ality' 같은 어색한 한영 혼용어나 내부 프롬프트 라벨('[사내 아카이브 근거]', '[실측 영업 수치]')을 그대로 출력하지 말고 자연스러운 한국어 비즈니스 문장으로 답하세요.\n"
        "8. 핵심 결론을 첫 1~2문장으로 먼저 제시한 뒤, 세부 기준·승인 절차·추천 대안을 항목별로 정리하세요."
    )

    user_prompt = (
        f"[사내 아카이브 근거 및 실측 영업 수치]\n{evidence_block}\n\n"
        f"[세일즈 팀원 질문]\n{question}"
    )

    last_err: Exception | None = None
    for model_id in candidates:
        try:
            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    *history_msgs,
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 1100,
                "timeout": 25.0,
            }
            if "nemotron" in model_id.lower():
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            resp = client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or ""
            cleaned = _normalize_chatbot_markdown(_strip_think_tags(raw))
            if cleaned:
                return cleaned
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"LLM call failed: {last_err}")


def answer_sales_rep_question(
    question: str,
    summary: dict[str, Any] | None = None,
    graph_data: dict[str, Any] | None = None,
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
    kb_dir: str | Path = DEFAULT_KB_DIR,
    chat_history: Sequence[dict[str, str]] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Answer a sales rep's policy/bundle/objection question strictly from company archives."""
    clean_q = (question or "").strip()
    if not clean_q:
        return {
            "answer": "질문을 입력하시면 사내 영업 규정·플레이북·턴어라운드 사례를 바탕으로 안내해 드립니다.",
            "citations": [],
            "in_scope": False,
            "used_live_llm": False,
            "matched_entities": [],
            "evidence_snippets": [],
            "retrieval_mode": "none",
        }

    hybrid_res = hybrid_search_policy_and_graph(
        query=clean_q,
        kb_dir=kb_dir,
        extra_docs=extra_policy_docs,
        graph_data=graph_data,
        top_k=4,
        offline=offline,
        use_neo4j=(not offline),
    )
    chunks: list[PolicyChunk] = list(hybrid_res.get("chunks") or [])
    matched_entities: list[str] = list(hybrid_res.get("matched_entities") or hybrid_res.get("matched_entity_ids") or [])
    query_entities: list[str] = extract_canonical_entity_ids(clean_q)
    graph_facts: list[dict[str, Any]] = list(hybrid_res.get("graph_facts") or [])
    retrieval_mode = str(hybrid_res.get("retrieval_mode") or "keyword_tfidf")

    if not _is_question_in_archive_scope(clean_q, chunks, query_entities):
        return {
            "answer": (
                "죄송합니다. 현재 **사내 영업 아카이브(할인 규정·조직문화·권역 플레이북·턴어라운드 사례·번들/반론 가이드)**에는 "
                "해당 질문에 대한 공식 기준이 등록되어 있지 않습니다.\n\n"
                "- 임의로 답변하면 혼선을 줄 수 있어 답변을 제한했습니다.\n"
                "- 신규·개정 규정 문서(`.md` / `.txt` / `.pdf`)는 지정된 사내 아카이브 경로(`knowledge_base/`)에 등록하거나 영업기획팀·인사총무팀 공식 안내를 확인해 주세요."
            ),
            "citations": [],
            "in_scope": False,
            "used_live_llm": False,
            "matched_entities": matched_entities,
            "evidence_snippets": [],
            "retrieval_mode": retrieval_mode,
        }

    citations = list(dict.fromkeys(format_policy_citation(c) for c in chunks))
    evidence_snippets = [
        {
            "citation": format_policy_citation(c),
            "text": c.text[:420],
        }
        for c in chunks
    ]
    live_facts = _lookup_live_sales_facts(matched_entities, summary, graph_data=graph_data)
    gov_lines = _lookup_governance_rules(
        matched_entities, graph_data=graph_data, extra_policy_docs=extra_policy_docs
    )

    evidence_parts: list[str] = []
    if gov_lines:
        evidence_parts.append("[유효 카테고리 할인 상한 (특별 지침 우선순위 반영)]")
        evidence_parts.extend(gov_lines)
    if chunks:
        evidence_parts.append("\n[사내 아카이브 검색 문서 원문]")
        for c in chunks:
            evidence_parts.append(f"- [{format_policy_citation(c)}]\n{c.text}")
    if graph_facts:
        evidence_parts.append("\n[사내 거래 기반 실측 연결 관계 (적자 경로 · 공동구매 번들)]")
        for gf in graph_facts[:8]:
            evidence_parts.append(
                f"- {gf['source']} --({gf['relation']})--> {gf['target']} : {gf['detail']}"
            )
    if live_facts:
        evidence_parts.append("\n[현재 조회 기간 Python 실측 수치]")
        evidence_parts.extend(live_facts)

    evidence_block = "\n".join(evidence_parts)
    used_live_llm = False
    answer_text = ""

    nvidia_key = get_api_key("NVIDIA_API_KEY")
    if not offline and nvidia_key:
        try:
            answer_text = _call_sales_coach_llm(
                question=clean_q,
                evidence_block=evidence_block,
                chat_history=chat_history,
                api_key=nvidia_key,
            )
            used_live_llm = True
        except Exception:
            used_live_llm = False

    if not answer_text:
        answer_text = _build_offline_sales_answer(
            question=clean_q,
            chunks=chunks,
            graph_facts=graph_facts,
            live_facts=live_facts,
            gov_lines=gov_lines,
        )

    return {
        "answer": answer_text,
        "citations": citations,
        "in_scope": True,
        "used_live_llm": used_live_llm,
        "matched_entities": matched_entities,
        "evidence_snippets": evidence_snippets,
        "retrieval_mode": retrieval_mode,
    }
