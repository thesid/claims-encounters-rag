#!/usr/bin/env python3
"""Optional offline export of embeddings to a FAISS flat index (run after index_embeddings.py)."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    npz_path = data_dir / "embedding_store.npz"
    if not npz_path.exists():
        raise SystemExit(f"Missing {npz_path}. Run scripts/index_embeddings.py first.")

    blob = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in blob["ids"].tolist()]
    mat = np.asarray(blob["vectors"], dtype=np.float32)
    dim = mat.shape[1]

    faiss.normalize_L2(mat)
    index = faiss.IndexFlatIP(dim)
    index.add(mat)

    faiss.write_index(index, str(data_dir / "claims.faiss"))
    (data_dir / "claims_faiss_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    print(f"Exported FAISS index with {len(ids)} vectors of dim {dim} to {data_dir}.")


if __name__ == "__main__":
    main()
