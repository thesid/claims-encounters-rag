#!/usr/bin/env python3
"""
Compare TF-IDF lexical retrieval vs dense embeddings on synthetic qrels.

Expects:
  - data/corpus.jsonl  ({"id": "...", "text": "..."})
  - data/qrels.jsonl   ({"query": "...", "claim_id": "...", "grade": 1})
  - data/embedding_store.npz (ids object array + vectors float32 matrix), from scripts/index_embeddings.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from claims_rag.config import Settings

load_dotenv()


def _dcg(relevances: list[int], k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        gain = (2**rel - 1) if rel > 0 else 0.0
        dcg += gain / math.log2(i + 2)
    return dcg


def ndcg_at_k(ranked_ids: list[str], rel_set: set[str], k: int = 10) -> float:
    rels = [1 if rid in rel_set else 0 for rid in ranked_ids[:k]]
    ideal = [1] + [0] * (k - 1)
    idcg = _dcg(ideal, k)
    if idcg == 0.0:
        return 0.0
    return _dcg(rels, k) / idcg


def mrr(ranked_ids: list[str], true_id: str) -> float:
    for i, rid in enumerate(ranked_ids, start=1):
        if rid == true_id:
            return 1.0 / i
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    corpus_path = data_dir / "corpus.jsonl"
    qrels_path = data_dir / "qrels.jsonl"
    npz_path = data_dir / "embedding_store.npz"
    for p in (corpus_path, qrels_path, npz_path):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    id_to_text: dict[str, str] = {}
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        id_to_text[row["id"]] = row["text"]

    blob = np.load(npz_path, allow_pickle=True)
    npz_ids = [str(x) for x in blob["ids"].tolist()]
    vectors = np.asarray(blob["vectors"], dtype=np.float32)

    missing = [cid for cid in npz_ids if cid not in id_to_text]
    if missing:
        raise SystemExit(f"corpus.jsonl is missing {len(missing)} ids (example: {missing[:3]})")
    texts = [id_to_text[cid] for cid in npz_ids]

    vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2))
    tfidf_docs = vectorizer.fit_transform(texts)

    settings = Settings()
    model = SentenceTransformer(settings.embedding_model)

    qrels = [json.loads(line) for line in qrels_path.read_text(encoding="utf-8").splitlines()]

    ndcg_tfidf = []
    ndcg_dense = []
    mrr_tfidf = []
    mrr_dense = []

    for ex in qrels:
        q = ex["query"]
        true_id = ex["claim_id"]
        if true_id not in id_to_row:
            continue

        q_vec = vectorizer.transform([q])
        scores_sparse = linear_kernel(q_vec, tfidf_docs).ravel()
        order_sparse = np.argsort(-scores_sparse)
        ranked_sparse = [npz_ids[i] for i in order_sparse]

        q_emb = model.encode([q], normalize_embeddings=True)
        scores_dense = (vectors @ q_emb.T).ravel()
        order_dense = np.argsort(-scores_dense)
        ranked_dense = [npz_ids[i] for i in order_dense]

        rel = {true_id}
        ndcg_tfidf.append(ndcg_at_k(ranked_sparse, rel, k=args.k))
        ndcg_dense.append(ndcg_at_k(ranked_dense, rel, k=args.k))
        mrr_tfidf.append(mrr(ranked_sparse, true_id))
        mrr_dense.append(mrr(ranked_dense, true_id))

    def mean(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    out_path = data_dir / "eval_summary.json"
    summary = {
        "queries_evaluated": len(ndcg_dense),
        "k": args.k,
        "tfidf_ndcg_mean": mean(ndcg_tfidf),
        "dense_ndcg_mean": mean(ndcg_dense),
        "tfidf_mrr_mean": mean(mrr_tfidf),
        "dense_mrr_mean": mean(mrr_dense),
        "dense_lift_ndcg_pct": (
            100.0 * (mean(ndcg_dense) - mean(ndcg_tfidf)) / mean(ndcg_tfidf) if mean(ndcg_tfidf) > 0 else None
        ),
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
