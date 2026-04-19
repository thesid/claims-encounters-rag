from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from typing import Generator, Sequence
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from claims_rag.config import Settings
from claims_rag.retrieval.query_parse import ParsedQuery


@contextmanager
def get_connection(settings: Settings) -> Generator[psycopg.Connection, None, None]:
    conn = psycopg.connect(settings.database_url)
    try:
        yield conn
    finally:
        conn.close()


def vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"


def structural_ranked_claim_ids(
    conn: psycopg.Connection,
    parsed: ParsedQuery,
    *,
    limit: int = 50,
) -> list[str]:
    # Structural leg ranks recent/high-dollar claims in the filtered cohort (independent of embeddings).
    clauses: list[str] = ["TRUE"]
    params: list[object] = []
    if parsed.payer:
        clauses.append("lower(c.payer) = lower(%s)")
        params.append(parsed.payer)
    if parsed.status:
        clauses.append("lower(c.status) = lower(%s)")
        params.append(parsed.status)
    if parsed.denied_only:
        clauses.append("lower(c.status) = 'denied'")
    if parsed.service_after:
        clauses.append("c.service_date >= %s")
        params.append(parsed.service_after)
    if parsed.service_before:
        clauses.append("c.service_date <= %s")
        params.append(parsed.service_before)
    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT c.id::text AS id
        FROM claims c
        WHERE {where_sql}
        ORDER BY c.service_date DESC, c.amount_cents DESC
        LIMIT %s
    """
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [row[0] for row in cur.fetchall()]


def match_claims_pgvector(
    conn: psycopg.Connection,
    embedding: Sequence[float],
    parsed: ParsedQuery,
    *,
    match_count: int = 30,
) -> list[str]:
    vec = vector_literal(embedding)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT claim_id::text
            FROM match_claims(
              %s::vector,
              %s,
              %s,
              %s,
              %s,
              %s,
              %s
            )
            """,
            (
                vec,
                match_count,
                parsed.payer,
                parsed.status,
                parsed.service_after,
                parsed.service_before,
                parsed.denied_only,
            ),
        )
        return [row[0] for row in cur.fetchall()]


def fetch_claims_by_ids(conn: psycopg.Connection, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    uuids = [UUID(x) for x in ids]
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT
              c.id::text AS id,
              c.payer,
              c.status,
              c.service_date,
              c.amount_cents,
              c.cpt_codes,
              c.icd_codes,
              c.denial_reason,
              c.payer_notes,
              c.document_text,
              p.member_id,
              p.full_name AS patient_name
            FROM claims c
            JOIN patients p ON p.id = c.patient_id
            WHERE c.id = ANY(%s)
            """,
            (uuids,),
        )
        rows = cur.fetchall()
    return {r["id"]: dict(r) for r in rows}
