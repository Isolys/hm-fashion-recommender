from hm_recommender.metrics import average_precision_at_k, recall_at_k


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 3) == 0.5


def test_average_precision_at_k() -> None:
    score = average_precision_at_k(["a", "b", "c"], {"a", "c"}, 3)
    assert round(score, 4) == 0.8333

