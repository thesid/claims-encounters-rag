#!/usr/bin/env python3
"""Encode claim.document_text with sentence-transformers and upsert pgvector embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv

from claims_rag.config import Settings
from claims_rag.ingestion.embedder import hash_text, load_embedder
from claims_rag.retrieval.postgres_store import vector_literal

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    settings = Settings()
    model = load_embedder(settings)
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text, document_text, content_hash FROM claims")
            rows = sorted(cur.fetchall(), key=lambda r: r[0])

    if not rows:
        raise SystemExit("No claims found. Run scripts/generate_synthetic_data.py first.")

    ids: list[str] = []
    texts: list[str] = []
    for cid, text, _old_hash in rows:
        ids.append(cid)
        texts.append(text)

    all_vectors: list[np.ndarray] = []
    for i in range(0, len(texts), args.batch_size):
        chunk = texts[i : i + args.batch_size]
        emb = model.encode(chunk, normalize_embeddings=True, show_progress_bar=False)
        all_vectors.append(np.asarray(emb, dtype=np.float32))
    vectors = np.vstack(all_vectors)

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            for cid, text, vec in zip(ids, texts, vectors, strict=True):
                h = hash_text(text)
                cur.execute(
                    """
                    UPDATE claims
                    SET embedding = %s::vector, content_hash = %s
                    WHERE id = %s::uuid
                    """,
                    (vector_literal(vec.tolist()), h, cid),
                )
            cur.execute(
                """
                INSERT INTO embedding_meta (id, model_name, embedding_dim, updated_at)
                VALUES ('default', %s, %s, now())
                ON CONFLICT (id) DO UPDATE
                SET model_name = EXCLUDED.model_name,
                    embedding_dim = EXCLUDED.embedding_dim,
                    updated_at = now()
                """,
                (settings.embedding_model, settings.embedding_dim),
            )
        conn.commit()

    np.savez_compressed(
        data_dir / "embedding_store.npz",
        ids=np.array(ids, dtype=object),
        vectors=vectors.astype(np.float32),
    )
    print(f"Updated embeddings for {len(ids)} claims.")
    print(f"Wrote {data_dir/'embedding_store.npz'} for offline evaluation.")


if __name__ == "__main__":
    main()
