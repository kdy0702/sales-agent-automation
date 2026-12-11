"""Tests for PRD/TRD docs normalization and Neo4j Sales Knowledge Graph / Hybrid GraphRAG."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.analytics import analyze_sales
from src.graph_rag import (
    build_plotly_knowledge_graph,
    build_sales_knowledge_graph,
    format_graph_context_for_llm,
)
from src.ingestion import load_and_validate_sales, merge_and_deduplicate_sales, resolve_csv_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONTHLY_ERP_DIR = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_erp")
DEMO_GUIDELINE_PATH = PROJECT_ROOT / "demo_files" / "q4_profit_guideline.md"


def test_prd_and_trd_docs_exist_and_readme_links_updated() -> None:
    prd = PROJECT_ROOT / "docs" / "PRD.md"
    trd = PROJECT_ROOT / "docs" / "TRD.md"
    assert prd.exists()
    assert trd.exists()
    assert not (PROJECT_ROOT / "SPEC.md").exists()
    assert not (PROJECT_ROOT / "docs" / "PROBLEM_KPI.md").exists()

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/PRD.md" in readme_text
    assert "docs/TRD.md" in readme_text


def test_knowledge_graph_extracts_root_causes_bundles_and_policy_overrides() -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    frames = [load_and_validate_sales(f)[0] for f in files]
    merged_df, _ = merge_and_deduplicate_sales(frames)
    summary = analyze_sales(merged_df, targets_df=None)
    q4_text = DEMO_GUIDELINE_PATH.read_text(encoding="utf-8")

    graph_data = build_sales_knowledge_graph(
        sales_df=merged_df,
        summary=summary,
        extra_policy_docs=[("q4_profit_guideline.md", q4_text)],
        sync_neo4j=False,
    )
    assert graph_data["graph_mode"] == "in_memory_knowledge_graph"
    assert graph_data["node_count"] >= 4
    assert graph_data["edge_count"] >= 3

    overrides = graph_data["policy_governance"]["overrides"]
    assert any(
        ov["category"] == "Furniture" and ov["override_cap_pct"] == 10.0
        for ov in overrides
    )
    assert len(graph_data["root_cause_paths"]) > 0
    assert len(graph_data["bundle_recommendations"]) > 0
    assert all(b["partner_total_profit"] > 0 for b in graph_data["bundle_recommendations"])

    ctx = format_graph_context_for_llm(graph_data)
    assert "OVERRIDES" in ctx
    assert "CO_PURCHASED_WITH" in ctx

    fig = build_plotly_knowledge_graph(graph_data)
    assert len(fig.data) >= 2


def test_neo4j_live_sync_mocked_and_safe_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dec_df, _ = load_and_validate_sales(MONTHLY_ERP_DIR / "sales_2017_12.csv")
    summary = analyze_sales(dec_df, targets_df=None)

    monkeypatch.setenv("NEO4J_URI", "neo4j+s://example.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-secret")

    monkeypatch.setattr(
        "src.graph_rag._sync_graph_to_neo4j",
        lambda payload, cfg: (True, "Neo4j AuraDB 동기화 완료 (노드 12개 · 관계 18개)"),
    )
    live_graph = build_sales_knowledge_graph(dec_df, summary, sync_neo4j=True)
    assert live_graph["graph_mode"] == "neo4j_live"
    assert live_graph["neo4j_configured"] is True

    monkeypatch.setattr(
        "src.graph_rag._sync_graph_to_neo4j",
        lambda payload, cfg: (False, "Neo4j 연결/동기화 실패: ServiceUnavailable"),
    )
    fallback_graph = build_sales_knowledge_graph(dec_df, summary, sync_neo4j=True)
    assert fallback_graph["graph_mode"] == "in_memory_knowledge_graph"
    assert "실패" in (fallback_graph["neo4j_note"] or "")
