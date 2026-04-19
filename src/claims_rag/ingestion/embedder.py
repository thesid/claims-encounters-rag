from functools import lru_cache

from sentence_transformers import SentenceTransformer

from claims_rag.config import Settings


@lru_cache
def load_embedder(settings: Settings) -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def hash_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
