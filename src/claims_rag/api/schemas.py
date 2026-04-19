from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(12, ge=1, le=50)


class ParsedQueryOut(BaseModel):
    search_text: str
    payer: str | None
    status: str | None
    denied_only: bool
    service_after: date | None
    service_before: date | None


class SearchResponse(BaseModel):
    query: str
    parsed: ParsedQueryOut
    results: list[dict[str, Any]]
    timings_ms: dict[str, float]


class RagRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(8, ge=1, le=30)


class RagResponse(BaseModel):
    query: str
    answer: str
    citations: list[str]
    timings_ms: dict[str, float]
