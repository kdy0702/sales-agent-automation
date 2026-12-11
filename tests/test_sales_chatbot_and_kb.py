"""Unit tests for expanded 8-doc knowledge_base, policy compliance guardrails, and Sales Rep Chatbot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent import StrategyPlan, generate_strategy_plan, verify_policy_compliance
from src.analytics import analyze_sales
from src.chatbot import answer_sales_rep_question
from src.graph_rag import build_sales_knowledge_graph
from src.ingestion import load_and_validate_sales, resolve_csv_path
from src.rag import DEFAULT_KB_DIR, decode_policy_document, load_policy_chunks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"
DEMO_PDF_PATH = PROJECT_ROOT / "demo_files" / "q4_profit_guideline.pdf"
MONTHLY_ERP_DIR = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_erp")


def test_expanded_knowledge_base_has_8_documents_and_rich_chunks() -> None:
    expected_docs = {
        "company_culture.md",
        "discount_policy.md",
        "regional_playbook.md",
        "past_turnaround_cases.md",
        "bundle_and_pricing_guide.md",
        "objection_handling_scripts.md",
        "approval_and_contract_sop.md",
        "customer_segment_guide.md",
    }
    actual_docs = {p.name for p in DEFAULT_KB_DIR.glob("*.md")}
    assert expected_docs.issubset(actual_docs)

    chunks = load_policy_chunks(kb_dir=DEFAULT_KB_DIR)
    assert len(chunks) >= 30
    assert {c.doc_name for c in chunks} >= expected_docs


def test_verify_policy_compliance_clamps_excess_discount_cap() -> None:
    summary = json.loads(REAL_SUMMARY_PATH.read_text(encoding="utf-8"))
    plan = generate_strategy_plan(summary=summary, output_path=None, offline=True)
    # Artificially inflate Furniture discount cap beyond 15% (or Q4 10%) to verify auto-clamp
    inflated_strategies = []
    for item in plan.strategies:
        if item.cited_metrics.category == "Furniture":
            new_ap = item.action_plan.model_copy(
                update={"recommended_discount_cap_pct": 24.0}
            )
            inflated_strategies.append(item.model_copy(update={"action_plan": new_ap}))
        else:
            inflated_strategies.append(item)
    inflated_plan = plan.model_copy(update={"strategies": inflated_strategies})

    pdf_txt, err = decode_policy_document(DEMO_PDF_PATH.name, DEMO_PDF_PATH.read_bytes())
    assert err is None
    df, _ = load_and_validate_sales(MONTHLY_ERP_DIR / "sales_2017_12.csv")
    graph_data = build_sales_knowledge_graph(
        df,
        summary,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_txt)],
        sync_neo4j=False,
    )

    checked = verify_policy_compliance(
        inflated_plan,
        graph_data=graph_data,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_txt)],
    )
    assert isinstance(checked, StrategyPlan)
    assert checked.overall_policy_compliant is True
    furn_items = [s for s in checked.strategies if s.cited_metrics.category == "Furniture"]
    assert len(furn_items) >= 1
    for fi in furn_items:
        assert fi.action_plan.recommended_discount_cap_pct <= 10.0
        assert any("자동 보정" in n for n in fi.policy_compliance_notes)


def test_sales_rep_chatbot_answers_discount_bundle_objection_and_abstains() -> None:
    df, _ = load_and_validate_sales(PROJECT_ROOT / "data" / "Sample - Superstore.csv")
    summary = analyze_sales(df, targets_df=None)
    pdf_txt, err = decode_policy_document(DEMO_PDF_PATH.name, DEMO_PDF_PATH.read_bytes())
    assert err is None
    graph_data = build_sales_knowledge_graph(
        df,
        summary,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_txt)],
        sync_neo4j=False,
    )

    # 1. Discount cap + approval SOP question
    r1 = answer_sales_rep_question(
        question="중부 고객이 테이블 22% 할인 요구하는데 가능해? 승인 절차 알려줘",
        summary=summary,
        graph_data=graph_data,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_txt)],
        offline=True,
    )
    assert r1["in_scope"] is True
    assert r1["used_live_llm"] is False
    assert "10.0%" in r1["answer"] or "10%" in r1["answer"]
    assert "영업본부장" in r1["answer"]
    assert len(r1["citations"]) >= 1

    # 2. Bundle recommendation question
    r2 = answer_sales_rep_question(
        question="테이블 단품 할인 대신 어떤 상품과 묶어서 제안하면 좋을까?",
        summary=summary,
        graph_data=graph_data,
        offline=True,
    )
    assert r2["in_scope"] is True
    assert "의자" in r2["answer"]
    assert len(r2["citations"]) >= 1

    # 3. Objection script question
    r3 = answer_sales_rep_question(
        question="경쟁사가 25% 싸게 준다는데 가격 저항 대응 멘트 알려줘",
        summary=summary,
        graph_data=graph_data,
        offline=True,
    )
    assert r3["in_scope"] is True
    assert any("objection_handling_scripts.md" in c for c in r3["citations"])

    # 4. Out-of-scope anti-hallucination abstention
    r4 = answer_sales_rep_question(
        question="해외 출장 숙박비랑 법인카드 야근 식대 한도 규정이 어떻게 돼?",
        summary=summary,
        graph_data=graph_data,
        offline=True,
    )
    assert r4["in_scope"] is False
    assert r4["citations"] == []
    assert "등록되어 있지 않습니다" in r4["answer"]


def test_sales_rep_chatbot_live_llm_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    summary = json.loads(REAL_SUMMARY_PATH.read_text(encoding="utf-8"))
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-chat")
    monkeypatch.setattr("src.graph_rag.is_neo4j_configured", lambda: False)
    monkeypatch.setattr("src.rag._get_nvidia_api_key", lambda: "")
    monkeypatch.setattr("src.vector_store._get_nvidia_api_key", lambda: "")
    monkeypatch.setattr(
        "src.chatbot._call_sales_coach_llm",
        lambda question, evidence_block, chat_history, api_key: (
            "가구 테이블 기본 상한은 10~12%이며 20% 초과 요청은 영업본부장 승인이 필요합니다. [discount_policy.md · 제1조]"
        ),
    )

    res = answer_sales_rep_question(
        question="가구 테이블 할인 상한이 몇 퍼센트야?",
        summary=summary,
        offline=False,
    )
    assert res["in_scope"] is True
    assert res["used_live_llm"] is True
    assert res["in_scope"] is True
    assert "영업본부장" in res["answer"]
    assert len(res["citations"]) >= 1


def test_sales_rep_chatbot_works_on_welcome_screen_before_csv_upload() -> None:
    pdf_txt, err = decode_policy_document(DEMO_PDF_PATH.name, DEMO_PDF_PATH.read_bytes())
    assert err is None

    res = answer_sales_rep_question(
        question="가구 테이블 20% 할인 가능해? Q4 특별 지침 기준 알려줘",
        summary=None,
        graph_data=None,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_txt)],
        offline=True,
    )
    assert res["in_scope"] is True
    assert "10.0%" in res["answer"] or "10%" in res["answer"]
    assert any(DEMO_PDF_PATH.name in c for c in res["citations"])
