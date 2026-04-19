from __future__ import annotations

import logging
from typing import Any

import httpx

from claims_rag.config import Settings

logger = logging.getLogger(__name__)

_solr_schema_ready: bool = False


async def ensure_solr_fields(client: httpx.AsyncClient, settings: Settings) -> None:
    """Register explicit fields on Solr's _default-derived core (idempotent)."""
    global _solr_schema_ready
    if _solr_schema_ready:
        return
    base = settings.solr_base_url.rstrip("/")
    adds: list[dict[str, Any]] = [
        {"add-field": {"name": "document_txt", "type": "text_general", "indexed": True, "stored": True}},
        {"add-field": {"name": "payer_s", "type": "string", "indexed": True, "stored": True}},
        {"add-field": {"name": "status_s", "type": "string", "indexed": True, "stored": True}},
        {"add-field": {"name": "denial_reason_txt", "type": "text_general", "indexed": True, "stored": True}},
        {"add-field": {"name": "cpt_txt", "type": "text_general", "indexed": True, "stored": True}},
        {"add-field": {"name": "icd_txt", "type": "text_general", "indexed": True, "stored": True}},
        {"add-field": {"name": "service_date_s", "type": "string", "indexed": True, "stored": True}},
    ]
    for payload in adds:
        r = await client.post(f"{base}/schema", json=payload)
        if r.is_success:
            continue
        body = r.text.lower()
        if r.status_code == 400 and ("already exists" in body or "duplicate" in body):
            continue
        r.raise_for_status()
    _solr_schema_ready = True
    logger.info("Solr schema fields ensured for core %s", base)


async def solr_search(
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    q: str,
    filters: dict[str, str] | None = None,
    rows: int = 30,
) -> list[str]:
    await ensure_solr_fields(client, settings)
    base = settings.solr_base_url.rstrip("/")
    params: list[tuple[str, str]] = [
        ("q", q or "*:*"),
        ("defType", "edismax"),
        ("qf", "document_txt denial_reason_txt cpt_txt icd_txt"),
        ("rows", str(rows)),
        ("wt", "json"),
    ]
    if filters:
        for key, val in filters.items():
            params.append(("fq", f'{key}:"{val}"' if " " in val else f"{key}:{val}"))
    r = await client.get(f"{base}/select", params=params)
    r.raise_for_status()
    data = r.json()
    docs = data.get("response", {}).get("docs", [])
    out: list[str] = []
    for d in docs:
        cid = d.get("id") or d.get("claim_id")
        if cid is not None:
            out.append(str(cid))
    return out


async def solr_index_docs(client: httpx.AsyncClient, settings: Settings, docs: list[dict[str, Any]]) -> None:
    await ensure_solr_fields(client, settings)
    base = settings.solr_base_url.rstrip("/")
    r = await client.post(f"{base}/update/json/docs?commit=true", json=docs)
    r.raise_for_status()
