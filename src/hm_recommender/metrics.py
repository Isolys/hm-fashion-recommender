from __future__ import annotations


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def average_precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for rank, article_id in enumerate(recommended[:k], start=1):
        if article_id in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)

