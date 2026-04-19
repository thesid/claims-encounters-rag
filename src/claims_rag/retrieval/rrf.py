from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[str]],
    *,
    k: float = 60.0,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for _source, ids in ranked_lists.items():
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
