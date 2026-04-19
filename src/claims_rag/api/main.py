from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request

from claims_rag.api.schemas import ParsedQueryOut, RagRequest, RagResponse, SearchRequest, SearchResponse
from claims_rag.config import Settings, get_settings
from claims_rag.ingestion.embedder import load_embedder
from claims_rag.rag.llm import generate_answer
from claims_rag.rag.prompts import SYSTEM_PROMPT, build_user_prompt
from claims_rag.retrieval.hybrid import hybrid_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.embedder = load_embedder(settings)
    app.state.http = httpx.AsyncClient(timeout=60.0)
    yield
    await app.state.http.aclose()


app = FastAPI(title="Claims & Encounters Hybrid Search", lifespan=lifespan)


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _embedder(request: Request):
    return request.app.state.embedder


def _http(request: Request) -> httpx.AsyncClient:
    return request.app.state.http


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest,
    settings: Settings = Depends(_settings),
    embedder=Depends(_embedder),
    http: httpx.AsyncClient = Depends(_http),
):
    try:
        res = await hybrid_search(
            settings,
            raw_query=body.query,
            embedder=embedder,
            httpx_client=http,
            top_k=body.top_k,
        )
    except Exception as e:
        logger.exception("search failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    ordered: list[dict] = []
    for cid, score in res.ranked_claim_ids:
        row = res.claims.get(cid)
        if row:
            ordered.append({"claim_id": cid, "rrf_score": score, **row})

    parsed = ParsedQueryOut(
        search_text=res.parsed.search_text,
        payer=res.parsed.payer,
        status=res.parsed.status,
        denied_only=res.parsed.denied_only,
        service_after=res.parsed.service_after,
        service_before=res.parsed.service_before,
    )
    return SearchResponse(query=body.query, parsed=parsed, results=ordered, timings_ms=res.timings_ms)


@app.post("/rag/answer", response_model=RagResponse)
async def rag_answer(
    body: RagRequest,
    settings: Settings = Depends(_settings),
    embedder=Depends(_embedder),
    http: httpx.AsyncClient = Depends(_http),
):
    try:
        res = await hybrid_search(
            settings,
            raw_query=body.query,
            embedder=embedder,
            httpx_client=http,
            top_k=body.top_k,
        )
    except Exception as e:
        logger.exception("rag retrieve failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    blocks: list[str] = []
    citations: list[str] = []
    for cid, score in res.ranked_claim_ids:
        row = res.claims.get(cid)
        if not row:
            continue
        citations.append(cid)
        blocks.append(
            f"[claim:{cid}] (rrf={score:.5f}) payer={row.get('payer')} status={row.get('status')} "
            f"service_date={row.get('service_date')} amount_cents={row.get('amount_cents')} "
            f"cpt={row.get('cpt_codes')} icd={row.get('icd_codes')} denial={row.get('denial_reason')}\n"
            f"text: {row.get('document_text')}"
        )

    if not blocks:
        return RagResponse(
            query=body.query,
            answer="No matching claims were retrieved to answer this question.",
            citations=[],
            timings_ms=res.timings_ms,
        )

    user_prompt = build_user_prompt(body.query, blocks)
    t_llm_start = time.perf_counter()
    try:
        answer = await generate_answer(settings, http, system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
    except Exception as e:
        logger.exception("llm failed")
        raise HTTPException(status_code=502, detail=f"LLM error: {e}") from e
    timings = dict(res.timings_ms)
    timings["llm_ms"] = (time.perf_counter() - t_llm_start) * 1000

    unique_citations = list(dict.fromkeys(citations))
    return RagResponse(
        query=body.query, answer=answer.strip(), citations=unique_citations, timings_ms=timings
    )
