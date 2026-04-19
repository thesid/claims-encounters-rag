from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import httpx
import psycopg

from claims_rag.config import Settings
from claims_rag.retrieval.postgres_store import (
    fetch_claims_by_ids,
    get_connection,
    match_claims_pgvector,
    structural_ranked_claim_ids,
)
from claims_rag.retrieval.query_parse import ParsedQuery, parse_claim_query
from claims_rag.retrieval.rrf import reciprocal_rank_fusion
from claims_rag.retrieval.solr_client import solr_search

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchResult:
    query: str
    parsed: ParsedQuery
    ranked_claim_ids: list[tuple[str, float]]
    claims: dict[str, dict]
    timings_ms: dict[str, float] = field(default_factory=dict)


def _encode_query(model, text: str):
    return model.encode(text, normalize_embeddings=True)


async def hybrid_search(
    settings: Settings,
    *,
    raw_query: str,
    embedder,
    httpx_client: httpx.AsyncClient,
    top_k: int = 15,
    per_leg_limit: int = 30,
) -> HybridSearchResult:
    t0 = time.perf_counter()
    parsed = parse_claim_query(raw_query)
    emb = _encode_query(embedder, parsed.search_text)
    if hasattr(emb, "tolist"):
        emb_list = emb.tolist()
    else:
        emb_list = list(emb)

    timings: dict[str, float] = {}

    t_sql = time.perf_counter()
    try:
        with get_connection(settings) as conn:
            sql_ids = structural_ranked_claim_ids(conn, parsed, limit=per_leg_limit)
    except psycopg.Error as e:
        logger.exception("SQL leg failed: %s", e)
        sql_ids = []
    timings["sql_ms"] = (time.perf_counter() - t_sql) * 1000

    t_vec = time.perf_counter()
    try:
        with get_connection(settings) as conn:
            vec_ids = match_claims_pgvector(conn, emb_list, parsed, match_count=per_leg_limit)
    except psycopg.Error as e:
        logger.exception("pgvector leg failed: %s", e)
        vec_ids = []
    timings["pgvector_ms"] = (time.perf_counter() - t_vec) * 1000

    t_solr = time.perf_counter()
    solr_filters: dict[str, str] = {}
    if parsed.payer:
        solr_filters["payer_s"] = _solr_escape(parsed.payer)
    if parsed.status:
        solr_filters["status_s"] = _solr_escape(parsed.status)
    try:
        solr_ids = await solr_search(
            httpx_client,
            settings,
            q=parsed.search_text,
            filters=solr_filters or None,
            rows=per_leg_limit,
        )
    except Exception as e:
        logger.exception("Solr leg failed: %s", e)
        solr_ids = []
    timings["solr_ms"] = (time.perf_counter() - t_solr) * 1000

    ranked_lists = {
        "sql": sql_ids,
        "solr": solr_ids,
        "pgvector": vec_ids,
    }
    fused = reciprocal_rank_fusion(ranked_lists)[: max(top_k * 3, top_k)]
    top_ids = [cid for cid, _ in fused[:top_k]]

    t_fetch = time.perf_counter()
    with get_connection(settings) as conn:
        claims = fetch_claims_by_ids(conn, top_ids)
    timings["fetch_ms"] = (time.perf_counter() - t_fetch) * 1000
    timings["total_ms"] = (time.perf_counter() - t0) * 1000

    return HybridSearchResult(
        query=raw_query,
        parsed=parsed,
        ranked_claim_ids=fused[:top_k],
        claims=claims,
        timings_ms=timings,
    )


def _solr_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
