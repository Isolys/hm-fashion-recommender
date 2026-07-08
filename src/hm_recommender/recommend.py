from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hm_recommender.model import TwoTowerRecommender
from hm_recommender.utils import get_device


def recommend(checkpoint_path: str | Path, customer_id: str, top_k: int) -> list[str]:
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    customer_to_idx = checkpoint["customer_to_idx"]
    article_to_idx = checkpoint["article_to_idx"]
    idx_to_article = {idx: article_id for article_id, idx in article_to_idx.items()}
    if customer_id not in customer_to_idx:
        raise KeyError(f"Unknown customer_id: {customer_id}")

    model = TwoTowerRecommender(
        len(customer_to_idx),
        len(article_to_idx),
        int(checkpoint["embedding_dim"]),
        checkpoint.get("article_feature_cardinalities"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    article_features = checkpoint.get("article_features")
    if article_features is not None:
        article_features = {name: values.to(device) for name, values in article_features.items()}

    scores = model.score_all_articles(int(customer_to_idx[customer_id]), device, article_features)
    popularity_scores = checkpoint.get("popularity_scores")
    popularity_weight = float(checkpoint.get("popularity_weight", 0.0))
    if popularity_scores is not None and popularity_weight > 0:
        scores = scores + popularity_weight * popularity_scores.to(device)
    top_indices = torch.topk(scores, k=min(top_k, scores.numel())).indices.cpu().tolist()
    return [idx_to_article[idx] for idx in top_indices]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate recommendations for a customer.")
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--customer-id", required=True)
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()
    print(recommend(args.checkpoint, args.customer_id, args.top_k))


if __name__ == "__main__":
    main()
