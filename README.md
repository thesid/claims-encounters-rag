# Claims & Encounters — Hybrid Semantic Search + RAG (Portfolio)

Synthetic **claims / encounters / patients** in **Supabase-compatible Postgres + pgvector**, **Solr** for lexical retrieval, **sentence-transformers** embeddings, **RRF fusion**, and a small **FastAPI** service with an optional **RAG** endpoint (Ollama by default, OpenAI-compatible optional).

## Prerequisites

- Python **3.11+**
- **Docker** (Solr only)
- A Postgres with **pgvector** (Supabase hosted project, or `supabase start` locally)

## Quickstart

```bash
cd /Users/Purple/Projects/claims-encounters-rag
cp .env.example .env
# edit DATABASE_URL to your Supabase / Postgres connection string

docker compose up -d
psql "$DATABASE_URL" -f supabase/migrations/20260417000000_init.sql

python -m venv .venv
source .venv/bin/activate
pip install -e .

python scripts/generate_synthetic_data.py --clear
python scripts/index_embeddings.py

uvicorn claims_rag.api.main:app --reload --app-dir src
```

Open `http://127.0.0.1:8000/docs` — try `POST /search` and `POST /rag/answer`.

### Optional: FAISS export (offline / scale narrative)

```bash
python scripts/export_faiss.py
```

### Offline evaluation (TF-IDF vs dense)

```bash
python eval/compare_sparse_dense.py
cat data/eval_summary.json
```

## Environment

See [.env.example](.env.example). **Never** expose `SUPABASE_SERVICE_ROLE_KEY` to browsers; this demo uses **server-side** DB access only.

## Layout

- `supabase/migrations/` — schema + `match_claims` RPC
- `src/claims_rag/` — FastAPI app, hybrid retrieval, ingestion helpers
- `scripts/` — synthetic data, embedding indexer, FAISS export
- `eval/` — sparse vs dense comparison on synthetic qrels
- `docs/` — architecture + evaluation write-ups

## Publish to GitHub

From your Mac (requires [GitHub CLI](https://cli.github.com/) logged in):

```bash
gh auth login
./scripts/publish_to_github.sh
```

This creates a **public** repo named `claims-encounters-rag` under your account and pushes `main`.

## Notes

- Solr core is created with `_default`; the API **auto-registers** fields on first request.
- For large corpora, prefer tuning **pgvector** indexes (HNSW / IVFFlat) or exporting to **FAISS** for offline rebuilds — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
