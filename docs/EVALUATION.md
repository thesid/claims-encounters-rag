# Evaluation (Synthetic)

## Goal

Provide a **reproducible** offline comparison between:

- a **TF-IDF** bag-of-words baseline (sparse), and
- **dense retrieval** using the same `sentence-transformers` model as online pgvector search,

on a **synthetic** qrels file emitted alongside the corpus.

This supports a portfolio narrative like “dense retrieval improved NDCG@k vs TF-IDF on our labeled evaluation set” without implying access to real PHI.

## Artifacts

| File | Produced by | Purpose |
|------|---------------|---------|
| `data/corpus.jsonl` | `scripts/generate_synthetic_data.py` | `id` → `document_text` |
| `data/qrels.jsonl` | same | synthetic queries mapped to a relevant `claim_id` |
| `data/embedding_store.npz` | `scripts/index_embeddings.py` | aligned dense vectors for all embedded claims |

## Metrics

`eval/compare_sparse_dense.py` reports (macro-averaged across qrels rows):

- **NDCG@k** with binary relevance (grade `1` in qrels)
- **MRR** (mean reciprocal rank of the labeled `claim_id`)

It also writes `data/eval_summary.json`, including a simple **dense lift %** on mean NDCG for headline comparisons.

## Caveats

- Qrels are **rule-generated** from each claim’s text and payer/denial hints; they are optimistic and biased toward dense models when queries overlap heavily with document wording.
- Results are **not** comparable to public BEIR/MS MARCO leaderboards; treat numbers as **internal relative** measurements only.

## Running

```bash
python eval/compare_sparse_dense.py --k 10
```

Tune `--k` to match the depth you care about for UX (top of search results vs RAG context packing).
