from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_data(output: str | Path, customers: int = 120, articles: int = 250, transactions: int = 5000, seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    customer_ids = [f"C{idx:04d}" for idx in range(customers)]
    article_ids = [f"{idx:010d}" for idx in range(articles)]
    product_types = ["Trousers", "Dress", "Shirt", "Sneakers", "Jacket", "Bag"]
    colors = ["Black", "White", "Blue", "Red", "Green", "Beige"]

    article_frame = pd.DataFrame(
        {
            "article_id": article_ids,
            "prod_name": [f"{random.choice(colors)} {random.choice(product_types)}" for _ in article_ids],
            "product_type_name": [random.choice(product_types) for _ in article_ids],
            "colour_group_name": [random.choice(colors) for _ in article_ids],
            "index_group_name": [random.choice(["Ladieswear", "Menswear", "Sport", "Divided"]) for _ in article_ids],
        }
    )
    customer_frame = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": np.random.randint(18, 70, size=customers),
            "club_member_status": np.random.choice(["ACTIVE", "PRE-CREATE"], size=customers, p=[0.86, 0.14]),
            "fashion_news_frequency": np.random.choice(["Regularly", "Monthly", "NONE"], size=customers, p=[0.28, 0.22, 0.50]),
        }
    )

    start = pd.Timestamp("2020-01-01")
    rows = []
    customer_preferences = {customer: np.random.choice(article_ids, size=20, replace=False).tolist() for customer in customer_ids}
    popular_items = article_ids[:30]
    for _ in range(transactions):
        customer = random.choice(customer_ids)
        if random.random() < 0.72:
            article = random.choice(customer_preferences[customer])
        else:
            article = random.choice(popular_items)
        rows.append(
            {
                "t_dat": start + pd.Timedelta(days=random.randint(0, 210)),
                "customer_id": customer,
                "article_id": article,
                "price": round(random.uniform(0.01, 0.25), 5),
                "sales_channel_id": random.choice([1, 2]),
            }
        )

    transactions_frame = pd.DataFrame(rows).sort_values("t_dat")
    transactions_frame.to_csv(output / "transactions_train.csv", index=False)
    article_frame.to_csv(output / "articles.csv", index=False)
    customer_frame.to_csv(output / "customers.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a small H&M-like sample dataset.")
    parser.add_argument("--output", default="data/raw")
    parser.add_argument("--customers", type=int, default=120)
    parser.add_argument("--articles", type=int, default=250)
    parser.add_argument("--transactions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_sample_data(args.output, args.customers, args.articles, args.transactions, args.seed)
    print(f"Sample data written to {args.output}")


if __name__ == "__main__":
    main()

