"""M3-Graph: Dual-mode Sales Knowledge Graph & Hybrid GraphRAG (Neo4j AuraDB + In-Memory Fallback)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import plotly.graph_objects as go

from src.localization import (
    get_entity_aliases,
    ko_category,
    ko_region,
    ko_sub_category,
    normalize_entity_to_english,
)
from src.rag import (
    DEFAULT_KB_DIR,
    PolicyChunk,
    extract_policy_discount_overrides,
    load_policy_chunks,
    sanitize_doc_id,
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


def get_neo4j_config() -> dict[str, str]:
    """Resolve Neo4j AuraDB credentials from env or Streamlit secrets safely."""
    keys = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE")
    cfg: dict[str, str] = {}
    for key in keys:
        val = os.getenv(key, "").strip()
        if not val:
            try:
                import streamlit as st

                secret_val = st.secrets.get(key)
                if secret_val:
                    val = str(secret_val).strip()
            except Exception:
                pass
        cfg[key] = val

    if not cfg["NEO4J_USERNAME"]:
        cfg["NEO4J_USERNAME"] = "neo4j"
    if not cfg["NEO4J_DATABASE"]:
        cfg["NEO4J_DATABASE"] = "neo4j"
    return cfg


def is_neo4j_configured() -> bool:
    """Return True when both NEO4J_URI and NEO4J_PASSWORD are configured."""
    cfg = get_neo4j_config()
    return bool(cfg.get("NEO4J_URI") and cfg.get("NEO4J_PASSWORD"))


def _extract_policy_governance(
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Resolve policy precedence graph including OVERRIDES from uploaded guidelines."""
    base_rules: list[dict[str, Any]] = [
        {
            "category": "Furniture",
            "category_ko": "가구",
            "base_doc": "discount_policy.md · 제1조",
            "base_cap_pct": 15.0,
            "effective_doc": "discount_policy.md · 제1조",
            "effective_cap_pct": 15.0,
            "overridden": False,
            "culture_doc": "company_culture.md · 제1조",
        },
        {
            "category": "Office Supplies",
            "category_ko": "사무용품",
            "base_doc": "discount_policy.md · 제2조",
            "base_cap_pct": 20.0,
            "effective_doc": "discount_policy.md · 제2조",
            "effective_cap_pct": 20.0,
            "overridden": False,
            "culture_doc": "company_culture.md · 제1조",
        },
        {
            "category": "Technology",
            "category_ko": "IT 기기",
            "base_doc": "discount_policy.md · 제3조",
            "base_cap_pct": 18.0,
            "effective_doc": "discount_policy.md · 제3조",
            "effective_cap_pct": 18.0,
            "overridden": False,
            "culture_doc": "company_culture.md · 제2조",
        },
    ]
    overrides_map = extract_policy_discount_overrides(extra_policy_docs)
    override_edges: list[dict[str, Any]] = []

    for rule in base_rules:
        cat = rule["category"]
        if cat in overrides_map:
            new_cap, doc_name = overrides_map[cat]
            if new_cap < rule["base_cap_pct"]:
                rule["effective_doc"] = doc_name
                rule["effective_cap_pct"] = float(new_cap)
                rule["overridden"] = True
                override_edges.append(
                    {
                        "source_doc": doc_name,
                        "target_doc": rule["base_doc"],
                        "category": cat,
                        "category_ko": rule["category_ko"],
                        "override_cap_pct": float(new_cap),
                        "base_cap_pct": rule["base_cap_pct"],
                        "reason": f"{doc_name}({new_cap:.1f}%) OVERRIDES {rule['base_doc']}({rule['base_cap_pct']:.1f}%)",
                    }
                )

    return {"rules": base_rules, "overrides": override_edges}


def _extract_copurchase_bundles(
    sales_df: pd.DataFrame,
    loss_subcats: Sequence[str],
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Discover empirically profitable partner Sub-Categories co-purchased with loss Sub-Categories."""
    if sales_df.empty or not loss_subcats:
        return []
    if "Order ID" not in sales_df.columns or "Sub-Category" not in sales_df.columns:
        return []

    order_sub = sales_df.groupby(["Order ID", "Sub-Category"], as_index=False)[
        ["Sales", "Profit"]
    ].sum()

    loss_set = set(loss_subcats)
    loss_rows = order_sub.loc[order_sub["Sub-Category"].isin(loss_set)].copy()
    partner_rows = order_sub.loc[
        (~order_sub["Sub-Category"].isin(loss_set)) & (order_sub["Profit"] > 0)
    ].copy()
    if loss_rows.empty or partner_rows.empty:
        return []

    pairs = pd.merge(
        loss_rows,
        partner_rows,
        on="Order ID",
        suffixes=("_loss", "_partner"),
    )
    if pairs.empty:
        return []

    agg = (
        pairs.groupby(["Sub-Category_loss", "Sub-Category_partner"], as_index=False)
        .agg(
            co_orders=("Order ID", "nunique"),
            partner_total_profit=("Profit_partner", "sum"),
            partner_avg_profit=("Profit_partner", "mean"),
            loss_total_profit=("Profit_loss", "sum"),
        )
        .sort_values(["co_orders", "partner_total_profit"], ascending=[False, False])
    )

    bundles: list[dict[str, Any]] = []
    for _, row in agg.head(top_n).iterrows():
        l_sub = str(row["Sub-Category_loss"])
        p_sub = str(row["Sub-Category_partner"])
        bundles.append(
            {
                "loss_sub_category": l_sub,
                "loss_sub_category_ko": ko_sub_category(l_sub),
                "partner_sub_category": p_sub,
                "partner_sub_category_ko": ko_sub_category(p_sub),
                "co_orders": int(row["co_orders"]),
                "partner_total_profit": round(float(row["partner_total_profit"]), 2),
                "partner_avg_profit": round(float(row["partner_avg_profit"]), 2),
                "loss_total_profit": round(float(row["loss_total_profit"]), 2),
            }
        )
    return bundles


def _extract_root_cause_paths(
    sales_df: pd.DataFrame,
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Extract multi-hop loss root-cause paths: Region -> State -> Sub-Category."""
    if sales_df.empty:
        return []

    has_state = "State" in sales_df.columns
    group_cols = ["Region", "State", "Sub-Category"] if has_state else ["Region", "Category", "Sub-Category"]
    agg = (
        sales_df.groupby(group_cols, as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_discount=("Discount", "mean"),
            order_count=("Order ID", "nunique"),
        )
        .sort_values("profit", ascending=True)
    )
    loss_agg = agg.loc[agg["profit"] < 0].head(top_n)
    if loss_agg.empty:
        loss_agg = agg.head(top_n)

    sub_cat_map: dict[str, str] = {}
    if "Category" in sales_df.columns and "Sub-Category" in sales_df.columns:
        sub_cat_map = (
            sales_df.drop_duplicates("Sub-Category")
            .set_index("Sub-Category")["Category"]
            .to_dict()
        )

    paths: list[dict[str, Any]] = []
    for _, row in loss_agg.iterrows():
        reg = str(row["Region"])
        state = str(row["State"]) if has_state else f"{reg} 전체"
        sub = str(row["Sub-Category"])
        cat = str(sub_cat_map.get(sub, row.get("Category", "Furniture")))
        paths.append(
            {
                "region": reg,
                "region_ko": ko_region(reg),
                "state": state,
                "category": cat,
                "category_ko": ko_category(cat),
                "sub_category": sub,
                "sub_category_ko": ko_sub_category(sub),
                "sales": round(float(row["sales"]), 2),
                "profit": round(float(row["profit"]), 2),
                "avg_discount_pct": round(float(row["avg_discount"]) * 100.0, 2),
                "order_count": int(row["order_count"]),
            }
        )
    return paths


def _sync_graph_to_neo4j(
    graph_payload: dict[str, Any],
    config: dict[str, str],
) -> tuple[bool, str]:
    """Upsert Sales Knowledge Graph and PolicyChunks into Neo4j AuraDB via idempotent Cypher MERGE."""
    try:
        from neo4j import GraphDatabase  # type: ignore

        driver = GraphDatabase.driver(
            config["NEO4J_URI"],
            auth=(config["NEO4J_USERNAME"], config["NEO4J_PASSWORD"]),
            connection_timeout=6.0,
        )
    except Exception as exc:
        return False, f"Neo4j 드라이버 초기화 실패: {type(exc).__name__}: {str(exc)[:120]}"

    try:
        driver.verify_connectivity()
        db_name = config.get("NEO4J_DATABASE") or "neo4j"
        with driver.session(database=db_name) as session:
            # 0. Idempotent Unique Constraints for multi-document canonical isolation
            for constraint_cypher in (
                "CREATE CONSTRAINT sales_entity_canonical_unique IF NOT EXISTS FOR (n:SalesEntity) REQUIRE n.canonical_id IS UNIQUE",
                "CREATE CONSTRAINT policy_chunk_key_unique IF NOT EXISTS FOR (p:PolicyChunk) REQUIRE p.chunk_key IS UNIQUE",
            ):
                try:
                    session.run(constraint_cypher)
                except Exception:
                    pass

            # 1. Policy Governance & Culture Principles
            for rule in graph_payload["policy_governance"]["rules"]:
                cat = rule["category"]
                base_doc_id = sanitize_doc_id(rule["base_doc"].split("·")[0].strip())
                session.run(
                    """
                    MERGE (c:Category {name: $category})
                    SET c:SalesEntity,
                        c.canonical_id = $cat_cid,
                        c.name_ko = $category_ko,
                        c.aliases = $cat_aliases
                    MERGE (bp:PolicyClause {id: $base_doc})
                    SET bp:SalesEntity,
                        bp.canonical_id = $base_cid,
                        bp.doc_name = $base_doc,
                        bp.doc_id = $base_doc_id,
                        bp.max_discount_pct = $base_cap_pct
                    MERGE (cp:CulturePrinciple {doc_name: $culture_doc})
                    MERGE (bp)-[:GOVERNS]->(c)
                    MERGE (bp)-[:ALIGNED_WITH]->(cp)
                    """,
                    cat_cid=f"category:{cat}",
                    cat_aliases=get_entity_aliases(cat),
                    base_cid=f"policy:{base_doc_id}:{cat.lower().replace(' ', '_')}",
                    base_doc_id=base_doc_id,
                    **rule,
                )

            for ov in graph_payload["policy_governance"]["overrides"]:
                src_doc_id = sanitize_doc_id(ov["source_doc"])
                session.run(
                    """
                    MERGE (op:PolicyClause {id: $source_doc})
                    SET op:SalesEntity,
                        op.canonical_id = $op_cid,
                        op.doc_name = $source_doc,
                        op.doc_id = $src_doc_id,
                        op.source_document = $source_doc,
                        op.max_discount_pct = $override_cap_pct
                    MERGE (bp:PolicyClause {id: $target_doc})
                    MERGE (c:Category {name: $category})
                    MERGE (op)-[:OVERRIDES {reason: $reason}]->(bp)
                    MERGE (op)-[:GOVERNS]->(c)
                    """,
                    op_cid=f"policy:{src_doc_id}:{ov['category'].lower().replace(' ', '_')}",
                    src_doc_id=src_doc_id,
                    **ov,
                )

            # 2. Multi-hop Root Cause Paths: Region -> State -> SubCategory -> Category
            for path in graph_payload["root_cause_paths"]:
                reg = path["region"]
                sub = path["sub_category"]
                cat = path["category"]
                state = path["state"]
                session.run(
                    """
                    MERGE (r:Region {name: $region})
                    SET r:SalesEntity, r.canonical_id = $reg_cid,
                        r.name_ko = $region_ko, r.aliases = $reg_aliases
                    MERGE (st:State {name: $state, region: $region})
                    SET st:SalesEntity, st.canonical_id = $state_cid
                    MERGE (sc:SubCategory {name: $sub_category})
                    SET sc:SalesEntity, sc.canonical_id = $sub_cid,
                        sc.name_ko = $sub_category_ko, sc.category = $category,
                        sc.aliases = $sub_aliases
                    MERGE (c:Category {name: $category})
                    SET c:SalesEntity, c.canonical_id = $cat_cid,
                        c.name_ko = $category_ko, c.aliases = $cat_aliases
                    MERGE (r)-[:HAS_STATE]->(st)
                    MERGE (st)-[l:LOSS_IN]->(sc)
                    SET l.sales = $sales, l.profit = $profit,
                        l.avg_discount_pct = $avg_discount_pct, l.order_count = $order_count
                    MERGE (sc)-[:IN_CATEGORY]->(c)
                    """,
                    reg_cid=f"region:{reg}",
                    reg_aliases=get_entity_aliases(reg),
                    state_cid=f"state:{state}",
                    sub_cid=f"sub:{sub}",
                    sub_aliases=get_entity_aliases(sub),
                    cat_cid=f"category:{cat}",
                    cat_aliases=get_entity_aliases(cat),
                    **path,
                )

            # 3. Verified Co-Purchase Bundles: SubCategory -[:CO_PURCHASED_WITH]-> SubCategory
            for b in graph_payload["bundle_recommendations"]:
                l_sub = b["loss_sub_category"]
                p_sub = b["partner_sub_category"]
                session.run(
                    """
                    MERGE (a:SubCategory {name: $loss_sub_category})
                    SET a:SalesEntity, a.canonical_id = $l_cid,
                        a.name_ko = $loss_sub_category_ko, a.aliases = $l_aliases
                    MERGE (b:SubCategory {name: $partner_sub_category})
                    SET b:SalesEntity, b.canonical_id = $p_cid,
                        b.name_ko = $partner_sub_category_ko, b.aliases = $p_aliases
                    MERGE (a)-[rel:CO_PURCHASED_WITH]->(b)
                    SET rel.co_orders = $co_orders,
                        rel.partner_total_profit = $partner_total_profit,
                        rel.partner_avg_profit = $partner_avg_profit
                    """,
                    l_cid=f"sub:{l_sub}",
                    l_aliases=get_entity_aliases(l_sub),
                    p_cid=f"sub:{p_sub}",
                    p_aliases=get_entity_aliases(p_sub),
                    **b,
                )

            # 4. Namespaced PolicyChunks + [:MENTIONS] -> SalesEntity edges for Qdrant->Neo4j traversal
            for idx, chunk in enumerate(graph_payload.get("policy_chunks") or []):
                doc_name = chunk.get("doc_name", "")
                doc_id = chunk.get("doc_id") or sanitize_doc_id(doc_name)
                section_title = chunk.get("section_title", "개요")
                page_number = chunk.get("page_number")
                chunk_key = f"{doc_id}:{idx}:{section_title[:48]}"
                entity_ids = list(chunk.get("entity_ids") or [])
                session.run(
                    """
                    MERGE (pc:PolicyChunk {chunk_key: $chunk_key})
                    SET pc.doc_id = $doc_id,
                        pc.source_document = $doc_name,
                        pc.section_title = $section_title,
                        pc.page_number = $page_number
                    WITH pc
                    UNWIND $entity_ids AS eid
                    MATCH (ent:SalesEntity {canonical_id: eid})
                    MERGE (pc)-[:MENTIONS]->(ent)
                    """,
                    chunk_key=chunk_key,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section_title=section_title,
                    page_number=page_number,
                    entity_ids=entity_ids,
                )

            counts_rec = session.run(
                "MATCH (n) OPTIONAL MATCH ()-[r]->() RETURN count(DISTINCT n) AS nc, count(DISTINCT r) AS rc"
            ).single()
            nc = int(counts_rec["nc"]) if counts_rec else 0
            rc = int(counts_rec["rc"]) if counts_rec else 0
        return True, f"Neo4j AuraDB 동기화 완료 (노드 {nc}개 · 관계 {rc}개)"
    except Exception as exc:
        return False, f"Neo4j 연결/동기화 실패: {type(exc).__name__}: {str(exc)[:140]}"
    finally:
        try:
            driver.close()
        except Exception:
            pass


def delete_document_from_neo4j(
    doc_id: str,
    config: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Delete only PolicyChunk/PolicyClause nodes scoped to a single doc_id namespace."""
    cfg = config or get_neo4j_config()
    if not (cfg.get("NEO4J_URI") and cfg.get("NEO4J_PASSWORD")):
        return False, "Neo4j 설정이 없어 삭제를 건너뛰었습니다."

    try:
        from neo4j import GraphDatabase  # type: ignore

        driver = GraphDatabase.driver(
            cfg["NEO4J_URI"],
            auth=(cfg["NEO4J_USERNAME"], cfg["NEO4J_PASSWORD"]),
            connection_timeout=6.0,
        )
    except Exception as exc:
        return False, f"Neo4j 드라이버 초기화 실패: {type(exc).__name__}"

    try:
        driver.verify_connectivity()
        db_name = cfg.get("NEO4J_DATABASE") or "neo4j"
        with driver.session(database=db_name) as session:
            rec = session.run(
                """
                MATCH (n)
                WHERE (n:PolicyChunk OR n:PolicyClause) AND n.doc_id = $doc_id
                WITH collect(n) AS targets, count(n) AS cnt
                FOREACH (t IN targets | DETACH DELETE t)
                RETURN cnt
                """,
                doc_id=doc_id,
            ).single()
            deleted = int(rec["cnt"]) if rec else 0
        return True, f"문서 네임스페이스 '{doc_id}' 노드 {deleted}건 정리 완료"
    except Exception as exc:
        return False, f"Neo4j 문서 삭제 실패: {type(exc).__name__}: {str(exc)[:120]}"
    finally:
        try:
            driver.close()
        except Exception:
            pass


def _strip_doc_namespace(entity_id: str) -> str:
    """Convert optional '<doc_id>:region:Central' back to 'region:Central'."""
    parts = entity_id.split(":", 2)
    if len(parts) == 3 and parts[1] in ("region", "category", "sub", "state", "policy"):
        return f"{parts[1]}:{parts[2]}"
    return entity_id


def _expand_in_memory_graph(
    canonical_ids: Sequence[str],
    graph_data: dict[str, Any] | None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Expand 1-hop knowledge graph facts in-memory for given canonical entity_ids."""
    if not canonical_ids or not graph_data:
        return []

    id_set = {_strip_doc_namespace(str(cid)) for cid in canonical_ids}
    facts: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _push(src: str, rel: str, tgt: str, detail: str) -> None:
        key = (src, rel, tgt)
        if key in seen_keys or len(facts) >= limit:
            return
        seen_keys.add(key)
        facts.append(
            {
                "source": src,
                "relation": rel,
                "target": tgt,
                "detail": detail,
            }
        )

    # Expand category -> sub_categories in root paths so category queries find child items
    expanded_subs: set[str] = set()
    for p in graph_data.get("root_cause_paths", []):
        cat_cid = f"category:{p['category']}"
        reg_cid = f"region:{p['region']}"
        sub_cid = f"sub:{p['sub_category']}"
        if cat_cid in id_set or reg_cid in id_set or sub_cid in id_set:
            if cat_cid in id_set:
                expanded_subs.add(sub_cid)
            _push(
                f"{p['region_ko']} ({p['state']})",
                "LOSS_IN",
                p["sub_category_ko"],
                f"매출 ${p['sales']:,.2f} · 손실 -${abs(p['profit']):,.2f} · 평균 할인 {p['avg_discount_pct']}%",
            )

    all_target_ids = id_set | expanded_subs

    # Policy governance & overrides
    for rule in graph_data.get("policy_governance", {}).get("rules", []):
        cat_cid = f"category:{rule['category']}"
        if cat_cid in all_target_ids or any(cid.startswith("sub:") for cid in all_target_ids):
            rel = "OVERRIDES" if rule["overridden"] else "GOVERNS"
            _push(
                rule["effective_doc"],
                rel,
                rule["category_ko"],
                f"유효 할인 상한 {rule['effective_cap_pct']:.1f}% (조직문화: {rule['culture_doc']})",
            )

    # Co-purchase bundles
    for b in graph_data.get("bundle_recommendations", []):
        l_cid = f"sub:{b['loss_sub_category']}"
        p_cid = f"sub:{b['partner_sub_category']}"
        if l_cid in all_target_ids or p_cid in all_target_ids:
            _push(
                b["loss_sub_category_ko"],
                "CO_PURCHASED_WITH",
                f"{b['partner_sub_category_ko']} (번들)",
                f"동반 주문 {b['co_orders']}건 · 파트너 누적 흑자 +${b['partner_total_profit']:,.2f}",
            )

    # Graph node/edge fallback for arbitrary entity IDs
    node_lookup = {n["id"]: n for n in graph_data.get("nodes", [])}
    for edge in graph_data.get("edges", []):
        if edge["source"] in all_target_ids or edge["target"] in all_target_ids:
            s_lbl = node_lookup.get(edge["source"], {}).get("label", edge["source"])
            t_lbl = node_lookup.get(edge["target"], {}).get("label", edge["target"])
            _push(s_lbl, edge["relation"], t_lbl, edge.get("label", ""))

    return facts


def expand_entities_in_graph(
    entity_ids: Sequence[str],
    graph_data: dict[str, Any] | None = None,
    use_neo4j: bool = True,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], str]:
    """Expand Qdrant-matched entity_ids 1-hop in Neo4j AuraDB (with in-memory fallback)."""
    normalized_ids = list(
        dict.fromkeys(_strip_doc_namespace(str(cid)) for cid in entity_ids if cid)
    )
    if not normalized_ids:
        return [], "in_memory_graph"

    if use_neo4j and is_neo4j_configured():
        cfg = get_neo4j_config()
        driver = None
        try:
            from neo4j import GraphDatabase  # type: ignore

            driver = GraphDatabase.driver(
                cfg["NEO4J_URI"],
                auth=(cfg["NEO4J_USERNAME"], cfg["NEO4J_PASSWORD"]),
                connection_timeout=5.0,
            )
            driver.verify_connectivity()
            db_name = cfg.get("NEO4J_DATABASE") or "neo4j"
            with driver.session(database=db_name) as session:
                records = session.run(
                    """
                    MATCH (a:SalesEntity)-[r]-(b)
                    WHERE a.canonical_id IN $ids
                    RETURN coalesce(a.name_ko, a.name, a.doc_name, a.canonical_id) AS source_label,
                           type(r) AS relation,
                           coalesce(b.name_ko, b.name, b.doc_name, b.section_title, b.canonical_id, '') AS target_label,
                           properties(r) AS rel_props
                    LIMIT $limit
                    """,
                    ids=normalized_ids,
                    limit=limit,
                )
                neo4j_facts: list[dict[str, Any]] = []
                for rec in records:
                    props = dict(rec["rel_props"] or {})
                    detail_parts = []
                    if "profit" in props:
                        detail_parts.append(f"손익 ${float(props['profit']):,.2f}")
                    if "avg_discount_pct" in props:
                        detail_parts.append(f"할인율 {props['avg_discount_pct']}%")
                    if "co_orders" in props:
                        detail_parts.append(f"동반주문 {props['co_orders']}건")
                    if "partner_total_profit" in props:
                        detail_parts.append(f"파트너이익 +${float(props['partner_total_profit']):,.2f}")
                    if "reason" in props:
                        detail_parts.append(str(props["reason"]))
                    neo4j_facts.append(
                        {
                            "source": str(rec["source_label"]),
                            "relation": str(rec["relation"]),
                            "target": str(rec["target_label"]),
                            "detail": " · ".join(detail_parts) or "Neo4j AuraDB 관계",
                        }
                    )
                if neo4j_facts:
                    return neo4j_facts, "neo4j_live"
        except Exception:
            pass
        finally:
            if driver is not None:
                try:
                    driver.close()
                except Exception:
                    pass

    return _expand_in_memory_graph(normalized_ids, graph_data=graph_data, limit=limit), "in_memory_graph"


def build_sales_knowledge_graph(
    sales_df: pd.DataFrame,
    summary: dict[str, Any],
    extra_policy_docs: Sequence[tuple[str, str]] | None = None,
    sync_neo4j: bool = False,
    policy_chunks: Sequence[PolicyChunk] | None = None,
) -> dict[str, Any]:
    """Build Sales Knowledge Graph (multi-hop loss paths, co-purchase bundles, policy overrides)."""
    under = summary.get("underperforming_segments", {})
    erosion_subcats = [
        str(s["sub_category"])
        for s in under.get("margin_erosion", {}).get("by_sub_category", [])
    ]
    if not erosion_subcats and not sales_df.empty and "Sub-Category" in sales_df.columns:
        sub_profit = sales_df.groupby("Sub-Category")["Profit"].sum()
        erosion_subcats = [str(idx) for idx, val in sub_profit.items() if val < 0]

    governance = _extract_policy_governance(extra_policy_docs=extra_policy_docs)
    root_paths = _extract_root_cause_paths(sales_df, top_n=6)
    bundles = _extract_copurchase_bundles(sales_df, loss_subcats=erosion_subcats, top_n=6)

    nodes_map: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def _add_node(nid: str, label: str, ntype: str, layer: int, detail: str = "") -> None:
        if nid not in nodes_map:
            nodes_map[nid] = {
                "id": nid,
                "label": label,
                "type": ntype,
                "layer": layer,
                "detail": detail,
            }

    for p in root_paths:
        r_id = f"region:{p['region']}"
        s_id = f"state:{p['state']}"
        sub_id = f"sub:{p['sub_category']}"
        _add_node(r_id, f"{p['region_ko']} 권역", "Region", 0, f"권역: {p['region_ko']}")
        _add_node(s_id, p["state"], "State", 1, f"{p['region_ko']} · {p['state']}")
        _add_node(
            sub_id,
            p["sub_category_ko"],
            "LossSubCategory",
            2,
            f"적자 ${abs(p['profit']):,.0f} · 평균 할인 {p['avg_discount_pct']}%",
        )
        edges.append(
            {"source": r_id, "target": s_id, "relation": "HAS_STATE", "label": "소속 주"}
        )
        edges.append(
            {
                "source": s_id,
                "target": sub_id,
                "relation": "LOSS_IN",
                "label": f"손실 -${abs(p['profit']):,.0f} (할인 {p['avg_discount_pct']}%)",
            }
        )

    for b in bundles:
        l_id = f"sub:{b['loss_sub_category']}"
        p_id = f"bundle:{b['partner_sub_category']}"
        _add_node(l_id, b["loss_sub_category_ko"], "LossSubCategory", 2)
        _add_node(
            p_id,
            f"{b['partner_sub_category_ko']} (번들)",
            "PartnerBundle",
            3,
            f"공동주문 {b['co_orders']}건 · 흑자 +${b['partner_total_profit']:,.0f}",
        )
        edges.append(
            {
                "source": l_id,
                "target": p_id,
                "relation": "CO_PURCHASED_WITH",
                "label": f"동반주문 {b['co_orders']}건 (+${b['partner_total_profit']:,.0f})",
            }
        )

    # Link affected Categories / Policy Governance nodes in Layer 3
    sub_to_cat = {p["sub_category"]: p["category"] for p in root_paths}
    rule_by_cat = {r["category"]: r for r in governance["rules"]}
    for sub, cat in sub_to_cat.items():
        sub_id = f"sub:{sub}"
        rule = rule_by_cat.get(cat)
        if rule:
            pol_id = f"policy:{rule['effective_doc']}:{cat}"
            pol_label = (
                f"{rule['effective_doc']} (상한 {rule['effective_cap_pct']:.0f}% · 우선적용)"
                if rule["overridden"]
                else f"{rule['effective_doc']} (상한 {rule['effective_cap_pct']:.0f}%)"
            )
            _add_node(
                pol_id,
                pol_label,
                "PolicyOverride" if rule["overridden"] else "Policy",
                3,
                f"조직문화 연계: {rule['culture_doc']}",
            )
            edges.append(
                {
                    "source": pol_id,
                    "target": sub_id,
                    "relation": "OVERRIDES" if rule["overridden"] else "GOVERNS",
                    "label": "최우선 할인 상한" if rule["overridden"] else "기본 상한 규정",
                }
            )

    # Deduplicate edges
    unique_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for e in edges:
        key = (e["source"], e["target"], e["relation"])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    serialized_chunks: list[dict[str, Any]] = []
    if sync_neo4j:
        chunks_src = (
            list(policy_chunks)
            if policy_chunks is not None
            else load_policy_chunks(kb_dir=DEFAULT_KB_DIR, extra_docs=extra_policy_docs)
        )
        serialized_chunks = [c.model_dump() for c in chunks_src]

    payload: dict[str, Any] = {
        "graph_mode": "in_memory_knowledge_graph",
        "neo4j_configured": is_neo4j_configured(),
        "neo4j_note": None,
        "policy_governance": governance,
        "root_cause_paths": root_paths,
        "bundle_recommendations": bundles,
        "nodes": list(nodes_map.values()),
        "edges": unique_edges,
        "node_count": len(nodes_map),
        "edge_count": len(unique_edges),
    }

    if sync_neo4j and payload["neo4j_configured"]:
        sync_payload = {**payload, "policy_chunks": serialized_chunks}
        ok, note = _sync_graph_to_neo4j(sync_payload, get_neo4j_config())
        payload["neo4j_note"] = note
        if ok:
            payload["graph_mode"] = "neo4j_live"

    return payload


def format_graph_context_for_llm(graph_data: dict[str, Any]) -> str:
    """Format graph governance overrides, multi-hop loss paths, and bundle evidence for LLM."""
    lines: list[str] = []
    overrides = graph_data.get("policy_governance", {}).get("overrides", [])
    if overrides:
        lines.append("[정책 우선순위 충돌 해소 (OVERRIDES)]")
        for ov in overrides:
            lines.append(
                f"- {ov['category_ko']}({ov['category']}): {ov['source_doc']}의 할인 상한 {ov['override_cap_pct']:.1f}%가 "
                f"기존 {ov['target_doc']}({ov['base_cap_pct']:.1f}%)을 우선 대체(OVERRIDES)함."
            )

    root_paths = graph_data.get("root_cause_paths", [])[:4]
    if root_paths:
        lines.append("[다중 홉 적자 원인 경로 (Region → State → Sub-Category)]")
        for p in root_paths:
            lines.append(
                f"- {p['region_ko']} > {p['state']} > {p['sub_category_ko']}: "
                f"매출 ${p['sales']:,.2f}, 손실 -${abs(p['profit']):,.2f}, 평균 할인율 {p['avg_discount_pct']}%"
            )

    bundles = graph_data.get("bundle_recommendations", [])[:4]
    if bundles:
        lines.append("[동일 주문 실측 기반 흑자 번들 추천 (CO_PURCHASED_WITH)]")
        for b in bundles:
            lines.append(
                f"- 적자 품목 '{b['loss_sub_category_ko']}' + 흑자 파트너 '{b['partner_sub_category_ko']}': "
                f"동반 주문 {b['co_orders']}건, 파트너 누적 영업이익 +${b['partner_total_profit']:,.2f}"
            )
    return "\n".join(lines)


def build_plotly_knowledge_graph(graph_data: dict[str, Any]) -> go.Figure:
    """Render layered Sales Knowledge Graph (Region -> State -> Loss Item -> Policy/Bundle)."""
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    if not nodes:
        fig = go.Figure()
        fig.update_layout(
            title="영업 지식 그래프 (표시할 적자·번들 관계 없음)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            height=420,
        )
        return fig

    by_layer: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for n in nodes:
        by_layer.setdefault(int(n.get("layer", 0)), []).append(n)

    coords: dict[str, tuple[float, float]] = {}
    for layer_idx, layer_nodes in by_layer.items():
        count = len(layer_nodes)
        if count == 0:
            continue
        for idx, n in enumerate(layer_nodes):
            y_pos = 0.5 if count == 1 else (0.9 - (idx / (count - 1)) * 0.8)
            coords[n["id"]] = (float(layer_idx), y_pos)

    fig = go.Figure()

    # Draw edges first
    for e in edges:
        src = e["source"]
        tgt = e["target"]
        if src not in coords or tgt not in coords:
            continue
        x0, y0 = coords[src]
        x1, y1 = coords[tgt]
        rel = e["relation"]
        edge_color = (
            "#DC2626"
            if rel in ("LOSS_IN", "OVERRIDES")
            else ("#059669" if rel == "CO_PURCHASED_WITH" else "#94A3B8")
        )
        dash_style = "dash" if rel in ("OVERRIDES", "GOVERNS") else "solid"
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=edge_color, width=1.8, dash=dash_style),
                hoverinfo="text",
                hovertext=f"{rel}: {e.get('label', '')}",
                showlegend=False,
            )
        )

    type_styles = {
        "Region": ("권역 (Region)", "#1D4ED8", 22),
        "State": ("적자 주 (State)", "#F59E0B", 18),
        "LossSubCategory": ("적자 품목 (Loss)", "#DC2626", 24),
        "PartnerBundle": ("추천 번들 (CO_PURCHASED)", "#059669", 21),
        "PolicyOverride": ("최우선 지침 (OVERRIDES)", "#7C3AED", 20),
        "Policy": ("기본 정책 (Policy)", "#475569", 18),
    }

    for ntype, (legend_label, color, size) in type_styles.items():
        group = [n for n in nodes if n.get("type") == ntype]
        if not group:
            continue
        fig.add_trace(
            go.Scatter(
                x=[coords[n["id"]][0] for n in group],
                y=[coords[n["id"]][1] for n in group],
                mode="markers+text",
                name=legend_label,
                text=[n["label"] for n in group],
                textposition="top center",
                marker=dict(
                    size=size,
                    color=color,
                    line=dict(color="#FFFFFF", width=2),
                ),
                hovertext=[
                    f"<b>{n['label']}</b><br>유형: {legend_label}"
                    + (f"<br>{n['detail']}" if n.get("detail") else "")
                    for n in group
                ],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=dict(
            text="영업 지식 그래프: 권역 → 주(State) → 적자 품목 ↔ 정책 우선순위·실측 번들",
            font=dict(size=15),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
        height=470,
        xaxis=dict(
            tickvals=[0, 1, 2, 3],
            ticktext=["1. 권역", "2. 적자 주(State)", "3. 적자 세부 품목", "4. 적용 정책 · 실측 번들"],
            showgrid=False,
            zeroline=False,
            range=[-0.35, 3.45],
        ),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.05, 1.08]),
    )
    return fig
