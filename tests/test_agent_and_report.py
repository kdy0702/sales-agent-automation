"""Automated tests for M3 (agent + grounding), M4-1 (HTML report), and M4-2 (app)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agent import (
    ActionPlan,
    CitedMetrics,
    StrategyItem,
    StrategyPlan,
    generate_strategy_plan,
    verify_grounding,
)
from src.app import load_uploaded_csv_safely
from src.report_generator import generate_executive_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"


def _load_real_summary() -> dict:
    return json.loads(REAL_SUMMARY_PATH.read_text(encoding="utf-8"))


# 1. Pydantic schema validation (valid vs invalid issue_type / discount cap)
def test_strategy_plan_pydantic_schema_validation() -> None:
    valid_item = StrategyItem(
        priority=1,
        target_segment="Furniture > Tables (전체 기간 소분류)",
        issue_type="Margin Erosion",
        root_cause="매출 $206,965.53 대비 할인율 26.13%로 이익 -$17,725.48 발생",
        action_plan=ActionPlan(
            actions=["할인 상한선 10% 적용"],
            recommended_discount_cap_pct=10.0,
            owner="Furniture MD팀",
            expected_sales_recovery=10000.0,
            expected_profit_recovery=20000.0,
            expected_impact_summary="연간 이익 $20,000 개선 기대",
        ),
        cited_metrics=CitedMetrics(
            sales=206965.53,
            profit=-17725.48,
            profit_margin_pct=-8.56,
            avg_discount_pct=26.13,
            category="Furniture",
            sub_category="Tables",
        ),
    )
    assert valid_item.issue_type == "Margin Erosion"

    with pytest.raises(ValidationError):
        StrategyItem(
            priority=1,
            target_segment="Furniture > Tables",
            issue_type="Unknown Issue",  # invalid Literal
            root_cause="test",
            action_plan=valid_item.action_plan,
            cited_metrics=valid_item.cited_metrics,
        )

    with pytest.raises(ValidationError):
        ActionPlan(
            actions=["할인 90% 적용"],
            recommended_discount_cap_pct=75.0,  # exceeds le=50.0
            owner="MD팀",
            expected_sales_recovery=100.0,
            expected_profit_recovery=50.0,
            expected_impact_summary="invalid",
        )


# 2. Offline fallback generates valid, grounding-verified strategy_plan.json
def test_offline_fallback_generates_valid_grounded_strategy_plan(
    tmp_path: Path,
) -> None:
    out_json = tmp_path / "strategy_plan.json"
    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=out_json,
        offline=True,
    )

    assert out_json.exists()
    reloaded = StrategyPlan.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert reloaded.execution_mode == "offline_rule_based"
    assert reloaded.prompt_version == "v3"
    assert reloaded.total_strategies >= 3
    assert reloaded.verified_count == reloaded.total_strategies
    assert reloaded.overall_grounding_verified is True

    issue_types = {s.issue_type for s in reloaded.strategies}
    assert issue_types == {"Margin Erosion", "Target Miss", "MoM Drop"}


# 3. Dual mode automatically falls back to offline when API keys are absent
def test_dual_mode_auto_fallback_without_api_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    out_json = tmp_path / "auto_fallback_plan.json"
    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=out_json,
        offline=False,
    )

    assert plan.execution_mode == "offline_rule_based"
    assert plan.engine_mode == "오프라인 규칙 엔진 (데모 모드)"
    assert plan.overall_grounding_verified is True
    assert plan.fallback_reason is None
    assert all(len(s.policy_references) >= 1 for s in plan.strategies)


def test_nvidia_nim_mocked_success_sets_live_engine_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _load_real_summary()
    tables_rec = next(
        s for s in summary["by_sub_category"] if s["sub_category"] == "Tables"
    )
    mock_payload = {
        "overall_grounding_verified": False,
        "verified_count": 0,
        "total_strategies": 1,
        "executive_diagnosis": (
            f"가구 > 테이블 매출액 ${tables_rec['sales']:,.2f}, "
            f"영업이익 -${abs(tables_rec['profit']):,.2f} 집중 개선이 필요합니다."
        ),
        "strategies": [
            {
                "priority": 1,
                "target_segment": "가구 > 테이블 (전체 기간 세부 품목)",
                "issue_type": "Margin Erosion",
                "root_cause": (
                    f"매출액 ${tables_rec['sales']:,.2f}, 평균 할인율 "
                    f"{tables_rec['avg_discount_pct']}%로 영업이익 "
                    f"-${abs(tables_rec['profit']):,.2f} 적자 발생"
                ),
                "action_plan": {
                    "actions": ["테이블 평균 할인율 상한 10% 적용"],
                    "recommended_discount_cap_pct": 10.0,
                    "owner": "가구 상품기획팀",
                    "expected_sales_recovery": 10000.0,
                    "expected_profit_recovery": 20000.0,
                    "expected_impact_summary": "할인 통제 시 적자 해소 기대",
                },
                "cited_metrics": {
                    "sales": tables_rec["sales"],
                    "profit": tables_rec["profit"],
                    "profit_margin_pct": tables_rec["profit_margin_pct"],
                    "avg_discount_pct": tables_rec["avg_discount_pct"],
                    "category": "Furniture",
                    "sub_category": "Tables",
                },
            }
        ],
    }

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setattr(
        "src.agent._call_nvidia_nim_api",
        lambda prompt, api_key: (mock_payload, "nvidia/nemotron-3.5-lightning-30b-a3b"),
    )

    plan = generate_strategy_plan(
        summary=summary,
        output_path=tmp_path / "nvidia_live_plan.json",
        offline=False,
    )
    assert plan.execution_mode == "online_nvidia_nim"
    assert plan.engine_mode == "NVIDIA NIM (Live AI)"
    assert plan.model_name == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert plan.overall_grounding_verified is True


def test_nvidia_nim_timeout_or_error_falls_back_safely_to_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def _raise_timeout(prompt: str, api_key: str):
        raise TimeoutError("NVIDIA NIM 25s timeout")

    monkeypatch.setattr("src.agent._call_nvidia_nim_api", _raise_timeout)

    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=tmp_path / "nvidia_fallback_plan.json",
        offline=False,
    )
    assert plan.execution_mode == "offline_rule_based"
    assert plan.engine_mode == "오프라인 규칙 엔진 (데모 모드)"
    assert plan.overall_grounding_verified is True
    assert plan.fallback_reason is not None and "NVIDIA NIM" in plan.fallback_reason
    assert all(len(s.policy_references) >= 1 for s in plan.strategies)


# 4. verify_grounding passes on valid strategy grounded in analysis_summary.json
def test_verify_grounding_passes_on_valid_strategy() -> None:
    summary = _load_real_summary()
    tables_rec = next(
        s
        for s in summary["by_sub_category"]
        if s["sub_category"] == "Tables"
    )
    valid_plan = StrategyPlan(
        generated_at="2026-12-09T00:00:00+00:00",
        execution_mode="offline_rule_based",
        prompt_version="v3",
        source_summary_path=str(REAL_SUMMARY_PATH),
        overall_grounding_verified=False,
        verified_count=0,
        total_strategies=1,
        executive_diagnosis="Tables 손실 점검",
        strategies=[
            StrategyItem(
                priority=1,
                target_segment="Furniture > Tables",
                issue_type="Margin Erosion",
                root_cause=(
                    f"Tables 매출 ${tables_rec['sales']:,.2f}, 평균 할인율 "
                    f"{tables_rec['avg_discount_pct']}%로 이익 -${abs(tables_rec['profit']):,.2f} 적자"
                ),
                action_plan=ActionPlan(
                    actions=["할인율 상한 10% 적용"],
                    recommended_discount_cap_pct=10.0,
                    owner="Furniture MD팀",
                    expected_sales_recovery=10000.0,
                    expected_profit_recovery=20000.0,
                    expected_impact_summary="적자 전환 목표",
                ),
                cited_metrics=CitedMetrics(
                    sales=tables_rec["sales"],
                    profit=tables_rec["profit"],
                    profit_margin_pct=tables_rec["profit_margin_pct"],
                    avg_discount_pct=tables_rec["avg_discount_pct"],
                    category="Furniture",
                    sub_category="Tables",
                ),
            )
        ],
    )

    checked = verify_grounding(valid_plan, summary)
    assert checked.overall_grounding_verified is True
    assert checked.strategies[0].grounding_verified is True


# 5. verify_grounding fails when cited_metrics or root_cause has hallucinated numbers
def test_verify_grounding_fails_on_hallucinated_number() -> None:
    summary = _load_real_summary()
    hallucinated_plan = StrategyPlan(
        generated_at="2026-12-09T00:00:00+00:00",
        execution_mode="offline_rule_based",
        prompt_version="v3",
        source_summary_path=str(REAL_SUMMARY_PATH),
        overall_grounding_verified=False,
        verified_count=0,
        total_strategies=1,
        executive_diagnosis="환각 테스트",
        strategies=[
            StrategyItem(
                priority=1,
                target_segment="Furniture > Tables",
                issue_type="Margin Erosion",
                root_cause="Tables 매출 $999,999.99 대비 할인율 45.5%로 이익 -$88,888.00 발생",
                action_plan=ActionPlan(
                    actions=["할인율 축소"],
                    recommended_discount_cap_pct=10.0,
                    owner="MD팀",
                    expected_sales_recovery=5000.0,
                    expected_profit_recovery=5000.0,
                    expected_impact_summary="회복 목표",
                ),
                cited_metrics=CitedMetrics(
                    sales=999999.99,  # fabricated
                    profit=-88888.0,  # fabricated
                    profit_margin_pct=-8.89,
                    avg_discount_pct=45.5,
                    category="Furniture",
                    sub_category="Tables",
                ),
            )
        ],
    )

    checked = verify_grounding(hallucinated_plan, summary)
    assert checked.overall_grounding_verified is False
    assert checked.verified_count == 0
    assert checked.strategies[0].grounding_verified is False
    assert any("mismatches" in d or "ungrounded" in d for d in checked.strategies[0].grounding_details)


# 6. verify_grounding fails when target_segment does not exist in analysis_summary.json
def test_verify_grounding_fails_on_nonexistent_segment() -> None:
    summary = _load_real_summary()
    fake_seg_plan = StrategyPlan(
        generated_at="2026-12-09T00:00:00+00:00",
        execution_mode="offline_rule_based",
        prompt_version="v3",
        source_summary_path=str(REAL_SUMMARY_PATH),
        overall_grounding_verified=False,
        verified_count=0,
        total_strategies=1,
        executive_diagnosis="존재하지 않는 세그먼트",
        strategies=[
            StrategyItem(
                priority=1,
                target_segment="Atlantis > Hoverboards",
                issue_type="Target Miss",
                root_cause="Atlantis > Hoverboards 매출 $123,456.00 및 달성률 41.2% 기록",
                action_plan=ActionPlan(
                    actions=["신규 채널 개척"],
                    recommended_discount_cap_pct=15.0,
                    owner="Atlantis 영업팀",
                    expected_sales_recovery=1000.0,
                    expected_profit_recovery=500.0,
                    expected_impact_summary="회복",
                ),
                cited_metrics=CitedMetrics(
                    sales=123456.0,
                    profit=-5000.0,
                    avg_discount_pct=25.0,
                    region="Atlantis",
                    sub_category="Hoverboards",
                ),
            )
        ],
    )

    checked = verify_grounding(fake_seg_plan, summary)
    assert checked.overall_grounding_verified is False
    assert checked.strategies[0].grounding_verified is False
    assert any("does not match" in d for d in checked.strategies[0].grounding_details)


# 7. Executive HTML report generation contains @media print & all 5 required sections
def test_executive_report_html_generation_and_required_sections(
    tmp_path: Path,
) -> None:
    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=tmp_path / "strategy_plan.json",
        offline=True,
    )
    report_path = tmp_path / "executive_sales_report.html"
    html_text = generate_executive_report(
        summary=REAL_SUMMARY_PATH,
        strategy_plan=plan,
        output_path=report_path,
    )

    assert report_path.exists()
    assert "@media print" in html_text
    assert 'id="executive-summary"' in html_text
    assert 'id="monthly-trend"' in html_text
    assert 'id="region-category-matrix"' in html_text
    assert 'id="underperforming-top5"' in html_text
    assert 'id="action-plan"' in html_text
    assert "허수 매출 (고할인 적자)" in html_text
    assert "수치 근거 검증 완료" in html_text
    assert "$2,297,200.86" in html_text


def test_korean_localization_consistency_in_report_and_strategy(
    tmp_path: Path,
) -> None:
    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=tmp_path / "strategy_plan.json",
        offline=True,
    )
    report_path = tmp_path / "executive_sales_report.html"
    html_text = generate_executive_report(
        summary=REAL_SUMMARY_PATH,
        strategy_plan=plan,
        output_path=report_path,
    )

    for expected_ko in (
        "핵심 요약",
        "수치 근거 검증 완료",
        "목표 미달",
        "할인 수익성 악화",
        "전월 대비 급락",
        "허수 매출 (고할인 적자)",
        "실행 과제",
        "핵심 원인",
        "기대 효과",
        "서부",
        "동부",
        "중부",
        "남부",
        "가구",
        "사무용품",
        "IT 기기",
    ):
        assert expected_ko in html_text

    for leaked_en in (
        "Executive Summary",
        "Grounding Verified",
        "Hollow Revenue",
        "Target Miss",
        "Margin Erosion",
        "MoM Drop",
        "offline_rule_based",
    ):
        assert leaked_en not in html_text


# 8. Dashboard safe CSV upload helper handles invalid CSVs without crashing
def test_app_safe_upload_loader_rejects_bad_csv_without_crash() -> None:
    missing_col_bytes = (
        b"Order ID,Order Date,Region\n"
        b"CA-1,2024-01-01,West\n"
    )
    df1, rep1, err1 = load_uploaded_csv_safely(
        missing_col_bytes, "bad_cols.csv", kind="sales"
    )
    assert df1 is None
    assert rep1 is None
    assert err1 is not None and "필수 컬럼 누락" in err1

    df2, rep2, err2 = load_uploaded_csv_safely(b"", "empty.csv", kind="sales")
    assert df2 is None
    assert rep2 is None
    assert err2 is not None and "비어 있습니다" in err2


def test_offline_strategy_without_targets_avoids_none_percent(tmp_path: Path) -> None:
    summary = _load_real_summary()
    summary["overall_kpi"]["overall_achievement_rate_pct"] = None
    summary["overall_kpi"]["total_target_sales"] = None

    plan = generate_strategy_plan(
        summary=summary,
        output_path=tmp_path / "no_targets_plan.json",
        offline=True,
    )
    assert "None%" not in plan.executive_diagnosis
    assert "산출 불가" in plan.executive_diagnosis


def test_rag_loads_knowledge_base_and_retrieves_policy_citations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.rag import load_policy_chunks, retrieve_relevant_policies

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    chunks = load_policy_chunks(
        extra_docs=[("custom_rule.md", "## 제9조 (긴급 테스트 규정)\n특별 할인 금지 규정")]
    )
    doc_names = {c.doc_name for c in chunks}
    assert {
        "discount_policy.md",
        "regional_playbook.md",
        "past_turnaround_cases.md",
        "custom_rule.md",
    }.issubset(doc_names)

    res_discount = retrieve_relevant_policies(
        "가구 테이블 할인 상한 적자", top_k=2, offline=True
    )
    assert len(res_discount) == 2
    assert any(c.doc_name in ("discount_policy.md", "past_turnaround_cases.md") for c in res_discount)

    res_central = retrieve_relevant_policies(
        "중부 권역 가구 적자 대응", top_k=2, offline=True
    )
    assert any(c.doc_name == "regional_playbook.md" for c in res_central)

    plan = generate_strategy_plan(
        summary=REAL_SUMMARY_PATH,
        output_path=tmp_path / "rag_plan.json",
        offline=True,
    )
    assert plan.rag_mode == "keyword_tfidf"
    assert all(len(item.policy_references) >= 1 for item in plan.strategies)

    html_text = generate_executive_report(
        summary=REAL_SUMMARY_PATH,
        strategy_plan=plan,
        output_path=tmp_path / "rag_report.html",
    )
    assert "근거 정책:" in html_text


def test_rag_nvidia_two_stage_embed_and_rerank_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.rag import _PASSAGE_EMBED_CACHE, retrieve_relevant_policies

    _PASSAGE_EMBED_CACHE.clear()
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-rag")

    def _fake_embed(texts: list[str], input_type: str, api_key: str, timeout: float = 10.0):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def _fake_rerank(query: str, candidates, api_key: str, timeout: float = 10.0):
        return [
            candidates[-1].model_copy(
                update={"score": 9.5, "retrieval_mode": "nvidia_embed_rerank"}
            ),
            candidates[0].model_copy(
                update={"score": 4.2, "retrieval_mode": "nvidia_embed_rerank"}
            ),
        ]

    monkeypatch.setattr("src.rag._embed_nvidia_nim", _fake_embed)
    monkeypatch.setattr("src.rag._rerank_nvidia_nim", _fake_rerank)

    results = retrieve_relevant_policies(
        "가구 테이블 할인 상한", top_k=2, offline=False
    )
    assert len(results) == 2
    assert results[0].retrieval_mode == "nvidia_embed_rerank"
    assert results[0].score == 9.5


def test_nvidia_nim_model_config_and_think_tag_stripping() -> None:
    from src.agent import (
        NVIDIA_FALLBACK_MODELS,
        NVIDIA_TIMEOUT_SECONDS,
        _extract_json_object,
    )

    assert "nvidia/nemotron-3.5-lightning-30b-a3b" in NVIDIA_FALLBACK_MODELS
    assert "meta/llama-3.3-70b-instruct" in NVIDIA_FALLBACK_MODELS
    assert "meta/llama-3.1-70b-instruct" not in NVIDIA_FALLBACK_MODELS
    assert NVIDIA_TIMEOUT_SECONDS >= 30.0

    parsed = _extract_json_object(
        '<think>internal reasoning</think>\n```json\n{"executive_diagnosis": "ok", "strategies": []}\n```'
    )
    assert parsed == {"executive_diagnosis": "ok", "strategies": []}
