from pathlib import Path

from hm_recommender.data import build_id_maps, encode_interactions, filter_interactions, load_catalog, time_split
from hm_recommender.sample_data import generate_sample_data


def test_data_pipeline(tmp_path: Path) -> None:
    generate_sample_data(tmp_path, customers=10, articles=20, transactions=100, seed=1)
    catalog = load_catalog(tmp_path)
    interactions = filter_interactions(catalog.transactions, 2, 1)
    train, valid = time_split(interactions, validation_days=14)
    customer_to_idx, article_to_idx = build_id_maps(train)
    encoded = encode_interactions(valid, customer_to_idx, article_to_idx)

    assert len(catalog.transactions) == 100
    assert len(customer_to_idx) > 0
    assert {"customer_idx", "article_idx"}.issubset(encoded.columns)

