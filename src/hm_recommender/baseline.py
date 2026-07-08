from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from hm_recommender.data import filter_interactions, load_catalog, time_split
from hm_recommender.metrics import average_precision_at_k, recall_at_k
from hm_recommender.utils import load_config, save_json


def evaluate_popularity(config: dict) -> dict:
    catalog = load_catalog(config["data_dir"], config.get("max_transactions"))
    interactions = filter_interactions(
        catalog.transactions,
        int(config["min_customer_interactions"]),
        int(config["min_article_interactions"]),
    )
    train, valid = time_split(interactions, int(config["validation_days"]))
    top_k = int(config["top_k"])
    top_articles = train["article_id"].value_counts().head(top_k).index.tolist()

    relevant_by_customer: dict[str, set[str]] = defaultdict(set)
    for row in valid.itertuples(index=False):
        relevant_by_customer[row.customer_id].add(row.article_id)

    recalls = []
    maps = []
    for relevant in relevant_by_customer.values():
        recalls.append(recall_at_k(top_articles, relevant, top_k))
        maps.append(average_precision_at_k(top_articles, relevant, top_k))

    metrics = {
        "baseline": "global_popularity",
        "customers_evaluated": len(relevant_by_customer),
        "recall_at_k": sum(recalls) / max(len(recalls), 1),
        "map_at_k": sum(maps) / max(len(maps), 1),
        "top_k": top_k,
        "top_articles": top_articles,
    }
    save_json(metrics, Path(config["report_dir"]) / "popularity_baseline.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate popularity recommender baseline.")
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    print(evaluate_popularity(load_config(args.config)))


if __name__ == "__main__":
    main()
