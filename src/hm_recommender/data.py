from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Catalog:
    transactions: pd.DataFrame
    articles: pd.DataFrame
    customers: pd.DataFrame


def load_catalog(data_dir: str | Path, max_transactions: int | None = None) -> Catalog:
    data_dir = Path(data_dir)
    transactions = pd.read_csv(
        data_dir / "transactions_train.csv",
        dtype={"article_id": str, "customer_id": str, "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
        nrows=max_transactions,
    )
    articles = pd.read_csv(data_dir / "articles.csv", dtype={"article_id": str})
    customers = pd.read_csv(data_dir / "customers.csv", dtype={"customer_id": str})

    transactions["article_id"] = transactions["article_id"].str.zfill(10)
    articles["article_id"] = articles["article_id"].str.zfill(10)
    return Catalog(transactions=transactions, articles=articles, customers=customers)


def filter_interactions(transactions: pd.DataFrame, min_customer_interactions: int, min_article_interactions: int) -> pd.DataFrame:
    customer_counts = transactions["customer_id"].value_counts()
    article_counts = transactions["article_id"].value_counts()
    filtered = transactions[
        transactions["customer_id"].isin(customer_counts[customer_counts >= min_customer_interactions].index)
        & transactions["article_id"].isin(article_counts[article_counts >= min_article_interactions].index)
    ].copy()
    return filtered.sort_values("t_dat").reset_index(drop=True)


def time_split(transactions: pd.DataFrame, validation_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = transactions["t_dat"].max() - pd.Timedelta(days=validation_days)
    train = transactions[transactions["t_dat"] <= cutoff].copy()
    valid = transactions[transactions["t_dat"] > cutoff].copy()

    known_customers = set(train["customer_id"])
    known_articles = set(train["article_id"])
    valid = valid[valid["customer_id"].isin(known_customers) & valid["article_id"].isin(known_articles)].copy()
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def build_id_maps(train: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    customer_to_idx = {customer_id: idx for idx, customer_id in enumerate(sorted(train["customer_id"].unique()))}
    article_to_idx = {article_id: idx for idx, article_id in enumerate(sorted(train["article_id"].unique()))}
    return customer_to_idx, article_to_idx


def encode_interactions(
    transactions: pd.DataFrame,
    customer_to_idx: dict[str, int],
    article_to_idx: dict[str, int],
) -> pd.DataFrame:
    encoded = transactions[
        transactions["customer_id"].isin(customer_to_idx) & transactions["article_id"].isin(article_to_idx)
    ].copy()
    encoded["customer_idx"] = encoded["customer_id"].map(customer_to_idx).astype("int64")
    encoded["article_idx"] = encoded["article_id"].map(article_to_idx).astype("int64")
    return encoded
