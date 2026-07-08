from __future__ import annotations

import argparse
from pathlib import Path

from hm_recommender.data import load_catalog
from hm_recommender.utils import load_config, save_json


def run_eda(config: dict) -> dict:
    catalog = load_catalog(config["data_dir"], config.get("max_transactions"))
    tx = catalog.transactions
    articles = catalog.articles
    customers = catalog.customers

    active_customers = tx["customer_id"].nunique()
    active_articles = tx["article_id"].nunique()
    top_products = tx["article_id"].value_counts().head(10).reset_index()
    top_products.columns = ["article_id", "transactions"]
    top_products = top_products.merge(articles, on="article_id", how="left")

    summary = {
        "transactions": int(len(tx)),
        "date_min": str(tx["t_dat"].min().date()),
        "date_max": str(tx["t_dat"].max().date()),
        "customers_total": int(len(customers)),
        "customers_active": int(active_customers),
        "articles_total": int(len(articles)),
        "articles_sold": int(active_articles),
        "avg_transactions_per_active_customer": float(len(tx) / max(active_customers, 1)),
        "avg_price": float(tx["price"].mean()) if "price" in tx else None,
    }
    report_dir = Path(config["report_dir"])
    save_json(summary, report_dir / "eda_summary.json")
    top_products.to_csv(report_dir / "top_products.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA summary reports.")
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    print(run_eda(load_config(args.config)))


if __name__ == "__main__":
    main()
