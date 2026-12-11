"""M3-Vector: Qdrant Cloud / :memory: Vector Store & entity_ids Hybrid GraphRAG."""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Sequence
import uuid

from src.graph_rag import expand_entities_in_graph
from src.localization import extract_canonical_entity_ids
from src.rag import (
    DEFAULT_KB_DIR,
    _PASSAGE_EMBED_CACHE,
    PolicyChunk,
    _dedup_chunks,
    _embed_nvidia_nim,
    _get_nvidia_api_key,
    _rerank_nvidia_nim,
    _retrieve_tfidf_fallback,
    _tokenize_with_synonyms,
    format_policy_citation,
    load_policy_chunks,
    sanitize_doc_id,
)

LOCAL_HASH_VECTOR_DIM: int = 256
_MEMORY_STORE_CACHE: dict[tuple[str, int], "PolicyVectorStore"] = {}


def _has_qdrant_client() -> bool:
    """Check qdrant_client availability without eagerly loading grpcio C-threads."""
    return importlib.util.find_spec("qdrant_client") is not None


def _close_cached_stores() -> None:
    """Ensure any cached Qdrant clients close cleanly before interpreter shutdown."""
    for store in list(_MEMORY_STORE_CACHE.values()):
        client = getattr(store, "client", None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    _MEMORY_STORE_CACHE.clear()


atexit.register(_close_cached_stores)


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


def get_qdrant_config() -> dict[str, str]:
    """Resolve Qdrant Cloud credentials safely from env or Streamlit secrets."""
    keys = ("QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION")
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

    if not cfg["QDRANT_COLLECTION"]:
        cfg["QDRANT_COLLECTION"] = "sales_policy_chunks"
    return cfg


def is_qdrant_cloud_configured() -> bool:
    """Return True when QDRANT_URL (and optionally API key) is configured."""
    cfg = get_qdrant_config()
    return bool(cfg.get("QDRANT_URL"))


def get_active_vector_store_mode() -> str:
    """Inspect active Qdrant availability without performing network I/O or loading grpcio."""
    if is_qdrant_cloud_configured() and _has_qdrant_client():
        return "qdrant_cloud"
    if _has_qdrant_client():
        return "qdrant_memory"
    return "in_memory_fallback"


def _hash_tfidf_vector(text: str, dim: int = LOCAL_HASH_VECTOR_DIM) -> list[float]:
    """Deterministic lightweight local dense vector via signed feature hashing (RAM ~0 MB)."""
    tokens = _tokenize_with_synonyms(text)
    vec = [0.0] * dim
    if not tokens:
        return vec

    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.5 if len(tok) >= 2 else 1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class PolicyVectorStore:
    """Dual-mode Qdrant Vector Store (Qdrant Cloud -> Qdrant :memory: -> pure-Python fallback)."""

    def __init__(
        self,
        vector_dim: int,
        prefer_cloud: bool = True,
        collection_prefix: str | None = None,
    ) -> None:
        self.vector_dim = int(vector_dim)
        cfg = get_qdrant_config()
        base_name = collection_prefix or cfg["QDRANT_COLLECTION"]
        self.collection_name = f"{base_name}_d{self.vector_dim}"
        self.vector_mode: str = "in_memory_fallback"
        self.client: Any = None
        self._fallback_rows: dict[str, tuple[list[float], dict[str, Any]]] = {}

        try:
            from qdrant_client import QdrantClient
        except ImportError:  # pragma: no cover - pure-Python fallback
            QdrantClient = None  # type: ignore[assignment]

        if QdrantClient is not None:
            if prefer_cloud and cfg.get("QDRANT_URL"):
                try:
                    cloud_client = QdrantClient(
                        url=cfg["QDRANT_URL"],
                        api_key=cfg.get("QDRANT_API_KEY") or None,
                        timeout=8.0,
                    )
                    self._ensure_collection(cloud_client)
                    self.client = cloud_client
                    self.vector_mode = "qdrant_cloud"
                    return
                except Exception:
                    pass

            try:
                mem_client = QdrantClient(":memory:")
                self._ensure_collection(mem_client)
                self.client = mem_client
                self.vector_mode = "qdrant_memory"
                return
            except Exception:
                self.client = None
                self.vector_mode = "in_memory_fallback"

    def _ensure_collection(self, client: Any) -> None:
        from qdrant_client.models import Distance, VectorParams

        existing = {c.name for c in client.get_collections().collections}
        if self.collection_name not in existing:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_dim,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(
        self,
        chunks: Sequence[PolicyChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Upsert PolicyChunks with entity_ids & doc_id namespace payload into Qdrant."""
        if not chunks or len(chunks) != len(vectors):
            return 0

        if self.client is not None:
            from qdrant_client.models import PointStruct

            points: list[Any] = []
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                doc_id = chunk.doc_id or sanitize_doc_id(chunk.doc_name)
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{doc_id}:{chunk.doc_name}:{chunk.section_title}:{idx}",
                    )
                )
                payload = {
                    "doc_id": doc_id,
                    "doc_name": chunk.doc_name,
                    "section_title": chunk.section_title,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "entity_ids": list(chunk.entity_ids),
                    "namespaced_entity_ids": [
                        f"{doc_id}:{eid}" for eid in chunk.entity_ids
                    ],
                }
                points.append(
                    PointStruct(id=point_id, vector=list(vec), payload=payload)
                )
            self.client.upsert(collection_name=self.collection_name, points=points)
            return len(points)

        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            doc_id = chunk.doc_id or sanitize_doc_id(chunk.doc_name)
            point_id = f"{doc_id}:{chunk.section_title}:{idx}"
            self._fallback_rows[point_id] = (
                list(vec),
                {
                    "doc_id": doc_id,
                    "doc_name": chunk.doc_name,
                    "section_title": chunk.section_title,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "entity_ids": list(chunk.entity_ids),
                },
            )
        return len(chunks)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        doc_id_filter: str | None = None,
    ) -> list[PolicyChunk]:
        """Search Qdrant (or cosine fallback) and reconstruct PolicyChunks with entity_ids."""
        if self.client is not None:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            q_filter = None
            if doc_id_filter:
                q_filter = Filter(
                    must=[
                        FieldCondition(
                            key="doc_id", match=MatchValue(value=doc_id_filter)
                        )
                    ]
                )

            if hasattr(self.client, "query_points"):
                resp = self.client.query_points(
                    collection_name=self.collection_name,
                    query=list(query_vector),
                    query_filter=q_filter,
                    limit=top_k,
                    with_payload=True,
                )
                hits = list(resp.points)
            else:  # pragma: no cover - legacy qdrant-client compat
                hits = list(
                    self.client.search(
                        collection_name=self.collection_name,
                        query_vector=list(query_vector),
                        query_filter=q_filter,
                        limit=top_k,
                        with_payload=True,
                    )
                )

            results: list[PolicyChunk] = []
            for hit in hits:
                pl = dict(getattr(hit, "payload", None) or {})
                results.append(
                    PolicyChunk(
                        doc_name=str(pl.get("doc_name", "")),
                        section_title=str(pl.get("section_title", "개요")),
                        text=str(pl.get("text", "")),
                        score=round(float(getattr(hit, "score", 0.0)), 4),
                        retrieval_mode="qdrant_vector",
                        doc_id=str(pl.get("doc_id", "")),
                        page_number=pl.get("page_number"),
                        entity_ids=list(pl.get("entity_ids") or []),
                    )
                )
            return results

        scored_rows: list[tuple[float, dict[str, Any]]] = []
        for vec, pl in self._fallback_rows.values():
            if doc_id_filter and pl.get("doc_id") != doc_id_filter:
                continue
            sim = _cosine_similarity(query_vector, vec)
            scored_rows.append((sim, pl))
        scored_rows.sort(key=lambda item: item[0], reverse=True)
        return [
            PolicyChunk(
                doc_name=str(pl.get("doc_name", "")),
                section_title=str(pl.get("section_title", "개요")),
                text=str(pl.get("text", "")),
                score=round(float(sim), 4),
                retrieval_mode="in_memory_vector",
                doc_id=str(pl.get("doc_id", "")),
                page_number=pl.get("page_number"),
                entity_ids=list(pl.get("entity_ids") or []),
            )
            for sim, pl in scored_rows[:top_k]
        ]


def _get_vector_store(vector_dim: int, prefer_cloud: bool) -> PolicyVectorStore:
    """Return a cached PolicyVectorStore for :memory: or a configured Cloud store."""
    desired_mode = "qdrant_cloud" if (prefer_cloud and is_qdrant_cloud_configured()) else "qdrant_memory"
    cache_key = (desired_mode, vector_dim)
    cached = _MEMORY_STORE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    store = PolicyVectorStore(vector_dim=vector_dim, prefer_cloud=prefer_cloud)
    _MEMORY_STORE_CACHE[cache_key] = store
    return store


def hybrid_search_policy_and_graph(
    query: str,
    kb_dir: str | Path = DEFAULT_KB_DIR,
    extra_docs: Sequence[tuple[str, str]] | None = None,
    graph_data: dict[str, Any] | None = None,
    top_k: int = 3,
    offline: bool = False,
    use_neo4j: bool = True,
) -> dict[str, Any]:
    """Run Qdrant vector retrieval -> entity_ids payload -> Neo4j/Graph 1-hop expansion."""
    chunks = load_policy_chunks(kb_dir=kb_dir, extra_docs=extra_docs)
    query_entities = extract_canonical_entity_ids(query)
    if not chunks:
        graph_facts, graph_mode = expand_entities_in_graph(
            query_entities, graph_data=graph_data, use_neo4j=(use_neo4j and not offline)
        )
        return {
            "vector_mode": get_active_vector_store_mode(),
            "retrieval_mode": "keyword_tfidf",
            "graph_expansion_mode": graph_mode,
            "chunks": [],
            "matched_entity_ids": query_entities,
            "graph_facts": graph_facts,
            "formatted_context": "",
        }

    api_key = _get_nvidia_api_key()
    embed_mode = "local"
    chunk_vectors: list[list[float]] = []
    query_vec: list[float] = []

    if not offline and api_key:
        try:
            missing_indices: list[int] = []
            missing_texts: list[str] = []
            for idx, chunk in enumerate(chunks):
                cache_key = (chunk.doc_name, chunk.section_title, chunk.text)
                if cache_key not in _PASSAGE_EMBED_CACHE:
                    missing_indices.append(idx)
                    missing_texts.append(chunk.text)
            if missing_texts:
                new_vecs = _embed_nvidia_nim(
                    missing_texts, input_type="passage", api_key=api_key
                )
                for idx, vec in zip(missing_indices, new_vecs):
                    c = chunks[idx]
                    _PASSAGE_EMBED_CACHE[(c.doc_name, c.section_title, c.text)] = vec

            chunk_vectors = [
                _PASSAGE_EMBED_CACHE[(c.doc_name, c.section_title, c.text)] for c in chunks
            ]
            query_vec = _embed_nvidia_nim([query], input_type="query", api_key=api_key)[0]
            embed_mode = "nvidia"
        except Exception:
            embed_mode = "local"

    if embed_mode == "local":
        chunk_vectors = [_hash_tfidf_vector(f"{c.doc_name} {c.text}") for c in chunks]
        query_vec = _hash_tfidf_vector(query)

    vector_dim = len(query_vec) if query_vec else LOCAL_HASH_VECTOR_DIM
    store = _get_vector_store(vector_dim=vector_dim, prefer_cloud=(not offline))
    store.upsert_chunks(chunks, chunk_vectors)
    raw_hits = store.search(query_vec, top_k=max(top_k * 3, 6))

    extra_doc_names = {name for name, _ in (extra_docs or [])}
    boosted_hits: list[PolicyChunk] = []
    for hit in raw_hits:
        bonus = 0.08 if hit.doc_name in extra_doc_names else 0.0
        entity_bonus = len(set(query_entities) & set(hit.entity_ids)) * 0.05
        boosted_hits.append(
            hit.model_copy(
                update={
                    "score": round(hit.score + bonus + entity_bonus, 4),
                    "retrieval_mode": (
                        "qdrant_nvidia_embed"
                        if embed_mode == "nvidia"
                        else (
                            "qdrant_local_vector"
                            if store.vector_mode.startswith("qdrant")
                            else "keyword_tfidf"
                        )
                    ),
                }
            )
        )
    boosted_hits.sort(key=lambda c: c.score, reverse=True)

    final_chunks: list[PolicyChunk] = _dedup_chunks(boosted_hits)[:top_k]
    if embed_mode == "nvidia" and not offline and api_key and boosted_hits:
        try:
            reranked = _rerank_nvidia_nim(
                query=query, candidates=boosted_hits[:6], api_key=api_key
            )
            final_chunks = [
                c.model_copy(update={"retrieval_mode": "qdrant_nvidia_rerank"})
                for c in _dedup_chunks(reranked)[:top_k]
            ]
        except Exception:
            pass

    if not final_chunks:
        final_chunks = _retrieve_tfidf_fallback(
            query=query,
            chunks=chunks,
            top_k=top_k,
            extra_doc_names=extra_doc_names,
        )

    matched_entity_ids = list(
        dict.fromkeys(
            [eid for c in final_chunks for eid in c.entity_ids] + query_entities
        )
    )
    graph_facts, graph_mode = expand_entities_in_graph(
        matched_entity_ids,
        graph_data=graph_data,
        use_neo4j=(use_neo4j and not offline),
        limit=12,
    )

    lines: list[str] = []
    if final_chunks:
        lines.append("[Qdrant 벡터 검색 사내 정책 · 사례 근거]")
        for c in final_chunks:
            lines.append(
                f"- [{format_policy_citation(c)}] (entities={','.join(c.entity_ids) or 'general'}) {c.text[:260]}"
            )
    if graph_facts:
        lines.append("\n[Qdrant entity_ids 기반 Neo4j/지식 그래프 1-Hop 확장]")
        for fact in graph_facts[:8]:
            lines.append(
                f"- {fact['source']} --[{fact['relation']}]--> {fact['target']} ({fact['detail']})"
            )

    retrieval_mode = (
        final_chunks[0].retrieval_mode if final_chunks else "qdrant_local_vector"
    )
    return {
        "vector_mode": store.vector_mode,
        "retrieval_mode": retrieval_mode,
        "graph_expansion_mode": graph_mode,
        "chunks": final_chunks,
        "matched_entity_ids": matched_entity_ids,
        "graph_facts": graph_facts,
        "formatted_context": "\n".join(lines),
    }
