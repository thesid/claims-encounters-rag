# Architecture

## Overview

This portfolio project demonstrates **hybrid retrieval** for healthcare-adjacent **claims** data:

1. **Supabase Postgres** (or any Postgres + pgvector) holds structured rows, narrative `document_text`, and **dense embeddings**.
2. **Apache Solr** provides **lexical** search over the same narratives and coded fields (CPT/ICD text, denial language).
3. **Reciprocal Rank Fusion (RRF)** merges three ranked lists:
   - **SQL / structured**: recent, high-dollar claims inside the user’s filter cohort (payer/status/date window).
   - **Solr**: BM25-style relevance from natural language text.
   - **pgvector**: cosine nearest neighbors using `sentence-transformers` embeddings.

A thin **FastAPI** layer orchestrates retrieval and optional **RAG** (LLM grounded on retrieved snippets with explicit **claim id** citations).

```mermaid
flowchart LR
  subgraph queryPath [Query path]
    NL[NL_query]
    Parse[Heuristic_parser]
    NL --> Parse
  end
  subgraph retrieval [Hybrid retrieval]
    SupaSQL[Supabase_structured_ranking]
    Solr[Solr_lexical]
    PgVec[pgvector_dense_topK]
    Parse --> SupaSQL
    Parse --> Solr
    Parse --> PgVec
  end
  subgraph fusion [Fusion]
    RRF[RRF_merge]
    SupaSQL --> RRF
    Solr --> RRF
    PgVec --> RRF
  end
  subgraph rag [RAG]
    Pack[Context_packer]
    LLM[Ollama_or_OpenAI_compat]
    RRF --> Pack
    Pack --> LLM
  end
```

## Why hybrid?

- **Structured filters** (payer, denial status, date window) are awkward for pure vector search but trivial in SQL.
- **Lexical search** still wins on exact codes, rare tokens, and policy phrases that dense models may blur.
- **Dense retrieval** connects paraphrases (“knee scope”) to procedures expressed differently in notes.

RRF is an intentionally simple fusion baseline: easy to explain in interviews and easy to extend (learned fusion, boosted fields, cross-encoders).

## Data flow

1. `scripts/generate_synthetic_data.py` inserts **synthetic** rows into Postgres and indexes the same claims into Solr (JSON docs share the claim `id`).
2. `scripts/index_embeddings.py` encodes `document_text`, writes `embedding vector(384)`, updates `content_hash`, and saves `data/embedding_store.npz` for offline evaluation.
3. `POST /search` parses the query, runs the three legs, fuses, hydrates rows from Postgres, returns JSON.
4. `POST /rag/answer` reuses retrieval, packs snippets, and calls an LLM with a strict citation prompt.

## Supabase specifics

- **Migrations** live in `supabase/migrations` for portability; apply with `psql` or the Supabase CLI.
- **pgvector** is enabled with `create extension vector`.
- **match_claims** is a SQL function to keep vector queries parameterized (swap in tighter security / `SECURITY DEFINER` patterns in production).
- **Row Level Security (RLS)** is not enabled in this demo (synthetic data). In production, scope tenants with RLS + least-privilege keys.

## Scaling toward tens of millions of records

This repo intentionally stays small, but the architecture matches common production patterns:

- **Embedding batching**: chunked reads from Postgres, GPU pools or autoscaling workers, idempotent writes keyed by `content_hash`.
- **pgvector tuning**: HNSW vs IVFFlat, `m` / `ef_construction`, probes / lists trade memory for recall.
- **Read replicas**: isolate heavy vector queries from OLTP writers.
- **Dedicated vector tier**: periodically export embeddings to **FAISS** (see `scripts/export_faiss.py`) or a managed vector database for ANN at extreme scale.
- **Solr / OpenSearch**: sharded lexical cores for high QPS; nightly rebuilds for cold indexes.

## Security / HIPAA posture (real deployments)

Synthetic data only here. For PHI:

- BAA with cloud vendors, private networking, audit logs, encryption at rest, access controls, and documented data retention.
- Never ship **service role** keys to clients; prefer short-lived credentials and server-side orchestration.
