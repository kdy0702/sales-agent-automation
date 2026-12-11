"""M3-RAG: 2-stage NVIDIA NIM (Embed + Rerank) & PDF/Markdown policy retrieval with TF-IDF fallback."""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import requests
from pydantic import BaseModel, Field

from src.localization import extract_canonical_entity_ids, resolve_entity_alias

NVIDIA_NIM_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
NVIDIA_EMBED_MODEL: str = "nvidia/nemotron-3.5-embed-1b"
NVIDIA_RERANK_URL: str = (
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
)
NVIDIA_RAG_TIMEOUT_SECONDS: float = 12.0
DEFAULT_KB_DIR: Path = Path(__file__).resolve().parent.parent / "knowledge_base"

# In-memory cache keyed by (doc_name, section_title, text) -> embedding vector
_PASSAGE_EMBED_CACHE: dict[tuple[str, str, str], list[float]] = {}
_DOC_CHUNKS_CACHE: dict[tuple[str, str], list["PolicyChunk"]] = {}

_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("furniture", "가구"),
    ("office supplies", "office", "사무용품", "사무"),
    ("technology", "it", "it 기기", "기기", "테크"),
    ("tables", "table", "테이블"),
    ("bookcases", "bookcase", "책장"),
    ("supplies", "소모품", "사무 소모품"),
    ("machines", "machine", "사무기기"),
    ("chairs", "chair", "의자"),
    ("west", "서부"),
    ("east", "동부"),
    ("central", "중부"),
    ("south", "남부"),
    ("margin erosion", "discount", "할인", "수익성", "적자", "허수", "상한"),
    ("target miss", "목표", "미달", "달성률"),
    ("mom drop", "급락", "변동성", "전월"),
    ("조직문화", "문화", "원칙", "출혈", "밀어내기", "장기", "신뢰", "피드백", "company_culture"),
    ("연말", "성수기", "q4", "4분기", "번들", "묶음", "패키지", "금지"),
)


class PolicyChunk(BaseModel):
    """Structured policy section chunk retrieved for strategy grounding."""

    doc_name: str
    section_title: str
    text: str
    score: float = 0.0
    retrieval_mode: str = "keyword_tfidf"
    doc_id: str = ""
    page_number: int | None = None
    entity_ids: list[str] = Field(default_factory=list)


def sanitize_doc_id(doc_name: str) -> str:
    """Create a deterministic, namespace-safe doc_id slug from a document filename."""
    stem = Path(doc_name).stem.lower()
    slug = re.sub(r"[^a-z0-9가-힣]+", "_", stem).strip("_")
    if not slug:
        slug = hashlib.md5(doc_name.encode("utf-8")).hexdigest()[:10]
    return slug


def extract_text_from_pdf_bytes(
    raw_bytes: bytes,
    file_name: str = "document.pdf",
) -> tuple[str, int]:
    """Extract page-tagged markdown text from PDF bytes using pdfplumber."""
    if not raw_bytes:
        raise ValueError(f"PDF 파일 '{file_name}'이 비어 있습니다.")

    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover
        raise ValueError(
            "pdfplumber 라이브러리가 설치되어 있지 않아 PDF를 읽을 수 없습니다."
        ) from exc

    page_sections: list[str] = []
    total_pages = 0
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                table_lines: list[str] = []
                try:
                    tables = page.extract_tables() or []
                    for tbl in tables:
                        for row in tbl:
                            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                            if cells:
                                row_line = " | ".join(cells)
                                if row_line not in page_text:
                                    table_lines.append(row_line)
                except Exception:
                    pass

                combined = page_text
                if table_lines:
                    table_block = "\n".join(table_lines)
                    combined = f"{combined}\n{table_block}".strip() if combined else table_block

                if combined:
                    page_sections.append(f"## p.{page_num}\n[p.{page_num}] {combined}")
    except Exception as exc:
        raise ValueError(
            f"PDF 파일({file_name})을 파싱할 수 없습니다: {type(exc).__name__}"
        ) from exc

    if not page_sections:
        raise ValueError(
            f"PDF 파일({file_name})에서 추출 가능한 텍스트를 찾지 못했습니다 "
            "(스캔된 이미지 PDF인 경우 텍스트 기반 PDF로 변환해 주세요)."
        )

    return "\n\n".join(page_sections), total_pages


def decode_policy_document(file_name: str, raw_bytes: bytes) -> tuple[str, str | None]:
    """Decode uploaded .md/.txt or extract .pdf policy bytes safely without crashing."""
    if not raw_bytes:
        return "", f"업로드된 정책 파일 '{file_name}'이 비어 있습니다."

    if file_name.lower().endswith(".pdf"):
        try:
            extracted_md, _ = extract_text_from_pdf_bytes(raw_bytes, file_name=file_name)
            return extracted_md, None
        except ValueError as exc:
            return "", str(exc)

    for enc in ("utf-8", "utf-8-sig", "cp949", "latin1"):
        try:
            return raw_bytes.decode(enc), None
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), None


def _split_long_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Pure-Python recursive text splitter preserving paragraph/line boundaries."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    separators = ("\n\n", "\n", ". ", " ")
    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            split_pos = -1
            for sep in separators:
                candidate = cleaned.rfind(sep, start + max_chars // 2, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos > start:
                end = split_pos
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _get_nvidia_api_key() -> str:
    val = os.getenv("NVIDIA_API_KEY", "").strip()
    if val:
        return val
    try:
        import streamlit as st

        secret_val = st.secrets.get("NVIDIA_API_KEY")
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return ""


def _split_markdown_into_chunks(doc_name: str, content: str) -> list[PolicyChunk]:
    """Split a policy markdown/text/PDF-extracted document into page & entity-tagged PolicyChunks."""
    content_hash = hashlib.md5(content.encode("utf-8", errors="replace")).hexdigest()
    cache_key = (doc_name, content_hash)
    cached = _DOC_CHUNKS_CACHE.get(cache_key)
    if cached is not None:
        return [c.model_copy() for c in cached]

    doc_id = sanitize_doc_id(doc_name)
    chunks: list[PolicyChunk] = []
    current_title = "개요"
    buf: list[str] = []

    def _detect_page_num(title: str, body: str) -> int | None:
        m_title = re.search(r"\bp\.(\d+)\b", title, flags=re.IGNORECASE)
        if m_title:
            return int(m_title.group(1))
        m_body = re.search(r"\[p\.(\d+)\]", body, flags=re.IGNORECASE)
        if m_body:
            return int(m_body.group(1))
        return None

    def _emit_section(title: str, body: str) -> None:
        page_num = _detect_page_num(title, body)
        parts = _split_long_text(body, max_chars=900, overlap=120)
        for idx, part in enumerate(parts, start=1):
            sec_title = title if len(parts) == 1 else f"{title} (파트 {idx})"
            full_text = part if part.startswith(title) else f"{title}\n{part}"
            entity_ids = extract_canonical_entity_ids(full_text)
            chunks.append(
                PolicyChunk(
                    doc_name=doc_name,
                    section_title=sec_title,
                    text=full_text,
                    doc_id=doc_id,
                    page_number=page_num,
                    entity_ids=entity_ids,
                )
            )

    def _flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            _emit_section(current_title, body)

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line.startswith("## ") or line.startswith("### "):
            _flush()
            current_title = line.lstrip("#").strip()
            buf = []
        elif line.startswith("# "):
            if buf:
                _flush()
                buf = []
        else:
            buf.append(raw_line)
    _flush()

    if not chunks and content.strip():
        _emit_section("전체 규정", content.strip())
    _DOC_CHUNKS_CACHE[cache_key] = [c.model_copy() for c in chunks]
    return chunks


def load_policy_chunks(
    kb_dir: str | Path = DEFAULT_KB_DIR,
    extra_docs: Sequence[tuple[str, str]] | None = None,
) -> list[PolicyChunk]:
    """Load policy sections from knowledge_base/*.md|.txt|.pdf and any uploaded docs."""
    chunks: list[PolicyChunk] = []
    base = Path(kb_dir)
    if base.exists() and base.is_dir():
        for file_path in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext in (".md", ".txt"):
                try:
                    content = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    content = file_path.read_text(encoding="cp949", errors="replace")
                chunks.extend(_split_markdown_into_chunks(file_path.name, content))
            elif ext == ".pdf":
                content, err = decode_policy_document(file_path.name, file_path.read_bytes())
                if not err and content.strip():
                    chunks.extend(_split_markdown_into_chunks(file_path.name, content))

    if extra_docs:
        for doc_name, content in extra_docs:
            if content and content.strip():
                chunks.extend(_split_markdown_into_chunks(doc_name, content))

    return chunks


def _tokenize_with_synonyms(text: str) -> list[str]:
    """Tokenize Korean/English text and expand domain synonym terms."""
    lowered = text.lower()
    base_tokens = re.findall(r"[가-힣a-z0-9]+", lowered)
    tokens = list(base_tokens)
    for group in _SYNONYM_GROUPS:
        if any(term in lowered for term in group):
            for term in group:
                tokens.extend(re.findall(r"[가-힣a-z0-9]+", term))
    return tokens


def _dedup_chunks(chunks: Sequence[PolicyChunk]) -> list[PolicyChunk]:
    """Preserve order while deduplicating chunks by (doc_name, section_title)."""
    seen: set[tuple[str, str]] = set()
    unique: list[PolicyChunk] = []
    for chunk in chunks:
        key = (chunk.doc_name, chunk.section_title)
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def _retrieve_tfidf_fallback(
    query: str,
    chunks: list[PolicyChunk],
    top_k: int = 2,
    extra_doc_names: set[str] | None = None,
) -> list[PolicyChunk]:
    """Pure-Python TF-IDF + keyword cosine retriever fallback."""
    if not chunks:
        return []

    q_tokens = _tokenize_with_synonyms(query)
    if not q_tokens:
        return [
            c.model_copy(update={"retrieval_mode": "keyword_tfidf"})
            for c in _dedup_chunks(chunks)[:top_k]
        ]

    doc_tokens_list = [_tokenize_with_synonyms(f"{c.doc_name} {c.text}") for c in chunks]
    num_docs = len(doc_tokens_list)
    df: Counter[str] = Counter()
    for d_tokens in doc_tokens_list:
        for tok in set(d_tokens):
            df[tok] += 1

    def _tfidf_vec(tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        total = max(1, len(tokens))
        vec: dict[str, float] = {}
        for tok, count in tf.items():
            idf = math.log((1.0 + num_docs) / (1.0 + df.get(tok, 0))) + 1.0
            vec[tok] = (count / total) * idf
        return vec

    q_vec = _tfidf_vec(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    extra_names = extra_doc_names or set()
    q_entities = set(extract_canonical_entity_ids(query))

    scored: list[PolicyChunk] = []
    for chunk, d_tokens in zip(chunks, doc_tokens_list):
        d_vec = _tfidf_vec(d_tokens)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        sim = dot / (q_norm * d_norm)
        title_lower = chunk.section_title.lower()
        title_bonus = sum(0.05 for t in set(q_tokens) if len(t) >= 2 and t in title_lower)
        entity_overlap = len(q_entities & set(chunk.entity_ids)) * 0.06
        extra_bonus = 0.12 if (chunk.doc_name in extra_names and sim > 0.0) else 0.0
        scored.append(
            chunk.model_copy(
                update={
                    "score": round(sim + title_bonus + entity_overlap + extra_bonus, 4),
                    "retrieval_mode": "keyword_tfidf",
                }
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    return _dedup_chunks(scored)[:top_k]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _embed_nvidia_nim(
    texts: list[str],
    input_type: str,
    api_key: str,
    timeout: float = NVIDIA_RAG_TIMEOUT_SECONDS,
) -> list[list[float]]:
    """Call NVIDIA NIM embedding endpoint (nvidia/nemotron-3.5-embed-1b)."""
    from openai import OpenAI

    client = OpenAI(
        base_url=NVIDIA_NIM_BASE_URL,
        api_key=api_key,
        timeout=timeout,
        max_retries=0,
    )
    response = client.embeddings.create(
        model=NVIDIA_EMBED_MODEL,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [list(item.embedding) for item in ordered]


def _rerank_nvidia_nim(
    query: str,
    candidates: list[PolicyChunk],
    api_key: str,
    timeout: float = NVIDIA_RAG_TIMEOUT_SECONDS,
) -> list[PolicyChunk]:
    """Call NVIDIA NIM 2nd-stage reranking endpoint."""
    resp = requests.post(
        NVIDIA_RERANK_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        json={
            "model": "nvidia/nemotron-3.5-rerank-1b",
            "query": {"text": query},
            "passages": [{"text": c.text} for c in candidates],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    rankings = data.get("rankings", [])
    if not rankings:
        raise ValueError("Empty rankings returned from NVIDIA rerank API.")

    reranked: list[PolicyChunk] = []
    for entry in sorted(rankings, key=lambda r: float(r.get("logit", 0.0)), reverse=True):
        idx = int(entry["index"])
        if 0 <= idx < len(candidates):
            reranked.append(
                candidates[idx].model_copy(
                    update={
                        "score": round(float(entry.get("logit", 0.0)), 4),
                        "retrieval_mode": "nvidia_embed_rerank",
                    }
                )
            )
    return reranked or candidates


def retrieve_relevant_policies(
    query: str,
    kb_dir: str | Path = DEFAULT_KB_DIR,
    extra_docs: Sequence[tuple[str, str]] | None = None,
    top_k: int = 2,
    offline: bool = False,
) -> list[PolicyChunk]:
    """Retrieve top-k policy chunks via 2-stage NVIDIA RAG or TF-IDF fallback."""
    chunks = load_policy_chunks(kb_dir=kb_dir, extra_docs=extra_docs)
    if not chunks:
        return []

    api_key = _get_nvidia_api_key()
    if not offline and api_key:
        try:
            # Stage 1: Passage & Query Embeddings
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

            query_vec = _embed_nvidia_nim(
                [query], input_type="query", api_key=api_key
            )[0]

            embed_scored: list[PolicyChunk] = []
            for chunk in chunks:
                cache_key = (chunk.doc_name, chunk.section_title, chunk.text)
                p_vec = _PASSAGE_EMBED_CACHE[cache_key]
                sim = _cosine_similarity(query_vec, p_vec)
                embed_scored.append(
                    chunk.model_copy(
                        update={"score": round(sim, 4), "retrieval_mode": "nvidia_embed"}
                    )
                )
            embed_scored.sort(key=lambda c: c.score, reverse=True)
            stage1_candidates = embed_scored[: max(top_k * 3, 5)]

            # Stage 2: NVIDIA NIM Reranker
            try:
                reranked = _rerank_nvidia_nim(
                    query=query, candidates=stage1_candidates, api_key=api_key
                )
                return _dedup_chunks(reranked)[:top_k]
            except Exception:
                return _dedup_chunks(stage1_candidates)[:top_k]
        except Exception:
            pass

    extra_doc_names = {name for name, _ in (extra_docs or [])}
    return _retrieve_tfidf_fallback(
        query=query,
        chunks=chunks,
        top_k=top_k,
        extra_doc_names=extra_doc_names,
    )


def format_policy_citation(chunk: PolicyChunk) -> str:
    """Format a PolicyChunk into '[파일명 · 조항 (p.N)]' citation string."""
    if chunk.page_number is not None and f"p.{chunk.page_number}" not in chunk.section_title:
        return f"{chunk.doc_name} · {chunk.section_title} (p.{chunk.page_number})"
    return f"{chunk.doc_name} · {chunk.section_title}"


def extract_numbers_from_chunks(chunks: Sequence[PolicyChunk]) -> set[float]:
    """Extract policy threshold numbers from retrieved chunks for grounding whitelists."""
    nums: set[float] = set()
    for chunk in chunks:
        for raw in re.findall(r"(?<![A-Za-z0-9_.])(-?\d[\d,]*(?:\.\d+)?)", chunk.text):
            try:
                val = float(raw.replace(",", ""))
                nums.add(val)
                nums.add(abs(val))
            except ValueError:
                continue
    return nums


def extract_policy_discount_overrides(
    extra_docs: Sequence[tuple[str, str]] | None,
) -> dict[str, tuple[float, str]]:
    """Detect explicit category discount cap rules in uploaded policy md/txt/pdf docs."""
    if not extra_docs:
        return {}
    category_keywords = {
        "Furniture": ("가구", "furniture", "테이블", "책장"),
        "Office Supplies": ("사무용품", "office supplies", "소모품", "오피스용품"),
        "Technology": ("it 기기", "it기기", "technology", "사무기기"),
    }
    overrides: dict[str, tuple[float, str]] = {}
    for doc_name, content in extra_docs:
        if not content:
            continue
        for raw_line in content.splitlines():
            line_lower = raw_line.lower()
            if not any(kw in line_lower for kw in ("할인", "상한", "금지", "초과", "이내", "cap")):
                continue
            pct_matches = re.findall(r"(\d+(?:\.\d+)?)\s*%", raw_line)
            if not pct_matches:
                continue
            cap_val = min(float(p) for p in pct_matches)
            if not (0.0 <= cap_val <= 50.0):
                continue

            matched_cats: set[str] = set()
            for cat, kws in category_keywords.items():
                if any(kw in line_lower for kw in kws):
                    matched_cats.add(cat)
            # Also apply rapidfuzz alias detection on tokens in this rule line
            if not matched_cats:
                for tok in re.findall(r"[가-힣a-zA-Z0-9]+", raw_line):
                    eng, score, method = resolve_entity_alias(tok, threshold=85.0)
                    if eng in category_keywords and method != "unmatched" and score >= 85.0:
                        matched_cats.add(eng)

            for cat in matched_cats:
                prev = overrides.get(cat)
                if prev is None or cap_val < prev[0]:
                    overrides[cat] = (cap_val, doc_name)
    return overrides


def retrieve_policies_batch(
    queries: Sequence[str],
    kb_dir: str | Path = DEFAULT_KB_DIR,
    extra_docs: Sequence[tuple[str, str]] | None = None,
    top_k: int = 3,
    offline: bool = False,
) -> list[list[PolicyChunk]]:
    """Retrieve policy chunks for multiple queries concurrently (warming embed cache once)."""
    if not queries:
        return []
    chunks = load_policy_chunks(kb_dir=kb_dir, extra_docs=extra_docs)
    if not chunks:
        return [[] for _ in queries]

    api_key = _get_nvidia_api_key()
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
        except Exception:
            pass

    def _one(q: str) -> list[PolicyChunk]:
        return retrieve_relevant_policies(
            query=q,
            kb_dir=kb_dir,
            extra_docs=extra_docs,
            top_k=top_k,
            offline=offline,
        )

    if len(queries) == 1:
        return [_one(queries[0])]

    max_workers = min(4, len(queries))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, queries))
