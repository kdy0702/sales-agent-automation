"""Unit tests for Item 1 (PDF ingestion), Item 2 (Qdrant+Neo4j entity_ids Hybrid GraphRAG), and Item 4 (rapidfuzz entity resolution)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent import generate_strategy_plan
from src.analytics import analyze_sales
from src.graph_rag import (
    build_sales_knowledge_graph,
    delete_document_from_neo4j,
    expand_entities_in_graph,
)
from src.ingestion import (
    load_and_validate_sales,
    merge_and_deduplicate_sales,
    resolve_csv_path,
)
from src.localization import (
    extract_canonical_entity_ids,
    merge_fuzzy_entity_names,
    normalize_entity_to_english,
    resolve_entity_alias,
)
from src.rag import (
    decode_policy_document,
    extract_policy_discount_overrides,
    format_policy_citation,
    load_policy_chunks,
)
from src.vector_store import PolicyVectorStore, hybrid_search_policy_and_graph

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONTHLY_ERP_DIR = resolve_csv_path(PROJECT_ROOT / "data" / "monthly_erp")
DEMO_PDF_PATH = PROJECT_ROOT / "demo_files" / "q4_profit_guideline.pdf"


# 1. PDF Policy Ingestion & [p.N] Page Citation (pdfplumber)
def test_pdf_policy_ingestion_page_citations_and_override_detection() -> None:
    assert DEMO_PDF_PATH.exists()
    raw_bytes = DEMO_PDF_PATH.read_bytes()
    text, err = decode_policy_document(DEMO_PDF_PATH.name, raw_bytes)
    assert err is None
    assert "[p.1]" in text
    assert "[p.2]" in text

    chunks = load_policy_chunks(
        kb_dir=Path("__nonexistent__"),
        extra_docs=[(DEMO_PDF_PATH.name, text)],
    )
    assert len(chunks) >= 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[0].doc_id == "q4_profit_guideline"
    assert "q4_profit_guideline.pdf · p.1" == format_policy_citation(chunks[0])
    assert "category:Furniture" in chunks[0].entity_ids
    assert "sub:Tables" in chunks[0].entity_ids

    overrides = extract_policy_discount_overrides([(DEMO_PDF_PATH.name, text)])
    assert overrides.get("Furniture") == (10.0, DEMO_PDF_PATH.name)


def test_pdf_policy_corrupted_bytes_rejected_without_crash() -> None:
    text, err = decode_policy_document("broken_policy.pdf", b"not-a-valid-pdf-stream")
    assert text == ""
    assert err is not None and "파싱" in err

    empty_text, empty_err = decode_policy_document("empty.pdf", b"")
    assert empty_text == ""
    assert empty_err is not None and "비어" in empty_err


# 2. rapidfuzz Korean/English Entity Alias & Typo Resolution
def test_rapidfuzz_entity_resolution_suffixes_typos_and_clustering() -> None:
    assert normalize_entity_to_english("테이블류") == "Tables"
    assert normalize_entity_to_english("중부권역") == "Central"
    assert normalize_entity_to_english("테이불") == "Tables"
    assert normalize_entity_to_english("Furnitur") == "Furniture"
    assert normalize_entity_to_english("Bookcase") == "Bookcases"

    resolved, score, method = resolve_entity_alias("테이불")
    assert resolved == "Tables"
    assert score >= 82.0
    assert method in ("fuzzy_rapidfuzz", "fuzzy_difflib")

    extracted_ids = extract_canonical_entity_ids(
        "중부권역 가구 카테고리 테이블류 할인율 10% 상한 적용 및 Bookcase 번들"
    )
    assert "region:Central" in extracted_ids
    assert "category:Furniture" in extracted_ids
    assert "sub:Tables" in extracted_ids
    assert "sub:Bookcases" in extracted_ids

    clustered = merge_fuzzy_entity_names(
        ["테이블", "테이블류", "Tables", "김철수 대표", "김철수대표"]
    )
    assert "sub:Tables" in clustered
    assert len(clustered["sub:Tables"]["aliases"]) >= 3
    # Free-text person names differing only by whitespace merge under one canonical entity
    person_clusters = [v for k, v in clustered.items() if k.startswith("entity:")]
    assert len(person_clusters) == 1
    assert set(person_clusters[0]["aliases"]) == {"김철수 대표", "김철수대표"}


# 3. Qdrant + Neo4j entity_ids Hybrid GraphRAG & Document Isolation
def test_qdrant_memory_vector_store_and_hybrid_graph_expansion(
    tmp_path: Path,
) -> None:
    files = sorted(MONTHLY_ERP_DIR.glob("sales_2017_*.csv"))
    frames = [load_and_validate_sales(f)[0] for f in files]
    merged_df, _ = merge_and_deduplicate_sales(frames)
    summary = analyze_sales(merged_df, targets_df=None)
    pdf_text, err = decode_policy_document(DEMO_PDF_PATH.name, DEMO_PDF_PATH.read_bytes())
    assert err is None

    graph_data = build_sales_knowledge_graph(
        sales_df=merged_df,
        summary=summary,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_text)],
        sync_neo4j=False,
    )

    hybrid_res = hybrid_search_policy_and_graph(
        query="중부 테이블류 할인 상한 및 연말 가구 번들",
        extra_docs=[(DEMO_PDF_PATH.name, pdf_text)],
        graph_data=graph_data,
        top_k=3,
        offline=True,
        use_neo4j=False,
    )
    assert hybrid_res["vector_mode"] == "qdrant_memory"
    assert len(hybrid_res["chunks"]) >= 1
    assert any(DEMO_PDF_PATH.name == c.doc_name for c in hybrid_res["chunks"])
    assert "sub:Tables" in hybrid_res["matched_entity_ids"]
    assert "category:Furniture" in hybrid_res["matched_entity_ids"]
    assert len(hybrid_res["graph_facts"]) >= 1
    relations = {f["relation"] for f in hybrid_res["graph_facts"]}
    assert relations & {"LOSS_IN", "CO_PURCHASED_WITH", "OVERRIDES"}

    # Ensure offline strategy plan preserves keyword_tfidf rag_mode contract & populates vector_store_mode
    plan = generate_strategy_plan(
        summary=summary,
        output_path=tmp_path / "hybrid_plan.json",
        offline=True,
        extra_policy_docs=[(DEMO_PDF_PATH.name, pdf_text)],
        graph_data=graph_data,
    )
    assert plan.overall_grounding_verified is True
    assert plan.vector_store_mode in ("qdrant_memory", "qdrant_cloud")


def test_qdrant_doc_id_filter_and_neo4j_namespace_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = load_policy_chunks(kb_dir=Path("__nonexistent__"), extra_docs=[
        ("alpha_policy.md", "## 제1조\n가구 테이블 할인 10% 상한"),
        ("beta_policy.md", "## 제1조\nIT 기기 복사기 번들 전략"),
    ])
    store = PolicyVectorStore(vector_dim=4, prefer_cloud=False, collection_prefix="test_filter")
    store.upsert_chunks(chunks, [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]])
    beta_hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=5, doc_id_filter="beta_policy")
    assert len(beta_hits) == 1
    assert beta_hits[0].doc_name == "beta_policy.md"

    # Mock Neo4j driver for 1-hop expand & doc_id namespace cleanup
    executed_queries: list[tuple[str, dict]] = []

    class _FakeRecord(dict):
        pass

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def run(self, query, **params):
            executed_queries.append((query, params))
            if "DETACH DELETE" in query:
                class _Single:
                    def single(self_inner):
                        return {"cnt": 2}
                return _Single()
            return [
                _FakeRecord(
                    source_label="테이블",
                    relation="CO_PURCHASED_WITH",
                    target_label="의자",
                    rel_props={"co_orders": 150, "partner_total_profit": 2400.0},
                )
            ]

    class _FakeDriver:
        def verify_connectivity(self):
            return None

        def session(self, database="neo4j"):
            return _FakeSession()

        def close(self):
            return None

    import neo4j

    monkeypatch.setenv("NEO4J_URI", "neo4j+s://example.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-pass")
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **kw: _FakeDriver())

    facts, mode = expand_entities_in_graph(["q4_guide:sub:Tables"], use_neo4j=True)
    assert mode == "neo4j_live"
    assert facts[0]["relation"] == "CO_PURCHASED_WITH"
    assert executed_queries[0][1]["ids"] == ["sub:Tables"]

    ok, msg = delete_document_from_neo4j("q4_guide")
    assert ok is True
    assert "q4_guide" in msg
    assert executed_queries[-1][1]["doc_id"] == "q4_guide"
