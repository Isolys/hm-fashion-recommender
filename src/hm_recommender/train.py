from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from hm_recommender.data import build_id_maps, encode_interactions, filter_interactions, load_catalog, time_split
from hm_recommender.metrics import average_precision_at_k, recall_at_k
from hm_recommender.model import TwoTowerRecommender
from hm_recommender.utils import describe_device, get_device, load_config, save_json, seed_everything


class InteractionDataset(Dataset):
    def __init__(self, encoded) -> None:
        self.customers = encoded["customer_idx"].to_numpy(dtype=np.int64)
        self.articles = encoded["article_idx"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.customers)

    def __getitem__(self, index: int) -> tuple[int, int]:
        return int(self.customers[index]), int(self.articles[index])


def train(config: dict) -> dict:
    seed_everything(int(config["seed"]))
    print("Loading catalog...", flush=True)
    catalog = load_catalog(config["data_dir"], config.get("max_transactions"))
    print(
        f"Loaded: transactions={len(catalog.transactions):,}, customers={len(catalog.customers):,}, articles={len(catalog.articles):,}",
        flush=True,
    )
    print("Filtering interactions...", flush=True)
    interactions = filter_interactions(
        catalog.transactions,
        int(config["min_customer_interactions"]),
        int(config["min_article_interactions"]),
    )
    print(f"Filtered interactions: {len(interactions):,}", flush=True)
    print("Building time-based validation split...", flush=True)
    train_frame, valid_frame = time_split(interactions, int(config["validation_days"]))
    print(f"Split: train={len(train_frame):,}, validation={len(valid_frame):,}", flush=True)
    print("Encoding customer and article ids...", flush=True)
    customer_to_idx, article_to_idx = build_id_maps(train_frame)
    idx_to_article = {idx: article_id for article_id, idx in article_to_idx.items()}
    popularity_scores = build_popularity_scores(
        train_frame,
        article_to_idx,
        int(config.get("popularity_days", 14)),
    )
    article_features, article_feature_cardinalities = build_article_features(
        catalog.articles,
        article_to_idx,
        list(config.get("article_feature_columns", [])),
    )
    train_encoded = encode_interactions(train_frame, customer_to_idx, article_to_idx)
    valid_encoded = encode_interactions(valid_frame, customer_to_idx, article_to_idx)
    print(
        f"Encoded: customers={len(customer_to_idx):,}, articles={len(article_to_idx):,}, train_interactions={len(train_encoded):,}, valid_interactions={len(valid_encoded):,}",
        flush=True,
    )

    device = get_device()
    print(f"Training device: {describe_device(device)}", flush=True)
    model = TwoTowerRecommender(
        num_customers=len(customer_to_idx),
        num_articles=len(article_to_idx),
        embedding_dim=int(config["embedding_dim"]),
        article_feature_cardinalities=article_feature_cardinalities,
    ).to(device)

    dataset = InteractionDataset(train_encoded)
    num_workers = int(config["num_workers"])
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs = {
            "persistent_workers": True,
            "prefetch_factor": int(config.get("prefetch_factor", 4)),
        }
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        **loader_kwargs,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(config.get("use_amp", True)))
    temperature = float(config.get("temperature", 0.07))
    popularity_weight = float(config.get("popularity_weight", 0.0))
    popularity_scores = popularity_scores.to(device)
    article_features = {name: values.to(device) for name, values in article_features.items()}
    history = []
    best_map = -1.0
    best_metrics = {}
    model_dir = Path(config["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "best_model.pt"

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(loader, desc=f"epoch {epoch}", leave=True)
        for customers, articles in progress:
            customers = customers.to(device, non_blocking=True)
            articles = articles.to(device, non_blocking=True)
            targets = torch.arange(customers.size(0), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda" and bool(config.get("use_amp", True))):
                logits = model.in_batch_logits(customers, articles, temperature, article_features)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * customers.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")
        train_loss = total_loss / max(len(dataset), 1)
        metrics = evaluate(
            model,
            valid_encoded,
            idx_to_article,
            int(config["top_k"]),
            device,
            int(config.get("eval_customer_limit", 0)) or None,
            popularity_scores,
            popularity_weight,
            article_features,
        )
        epoch_metrics = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(epoch_metrics)
        print(f"epoch={epoch} train_loss={train_loss:.4f} recall@{config['top_k']}={metrics['recall_at_k']:.4f} map@{config['top_k']}={metrics['map_at_k']:.4f}", flush=True)

        if metrics["map_at_k"] > best_map:
            best_map = metrics["map_at_k"]
            best_metrics = epoch_metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "customer_to_idx": customer_to_idx,
                    "article_to_idx": article_to_idx,
                    "embedding_dim": int(config["embedding_dim"]),
                    "model": "TwoTowerRecommender",
                    "article_feature_cardinalities": article_feature_cardinalities,
                    "article_features": {name: values.cpu() for name, values in article_features.items()},
                    "best_epoch": epoch,
                    "best_map_at_k": best_map,
                    "top_k": int(config["top_k"]),
                    "popularity_scores": popularity_scores.cpu(),
                    "popularity_weight": popularity_weight,
                },
                checkpoint_path,
            )

    report = {
        "model": "TwoTowerRecommender",
        "objective": "implicit_feedback_ranking",
        "epochs_configured": int(config["epochs"]),
        "best_epoch": int(best_metrics.get("epoch", 0)),
        "best_recall_at_k": float(best_metrics.get("recall_at_k", 0.0)),
        "best_map_at_k": float(best_metrics.get("map_at_k", 0.0)),
        "top_k": int(config["top_k"]),
        "embedding_dim": int(config["embedding_dim"]),
        "article_feature_columns": list(article_feature_cardinalities.keys()),
        "loss": "in_batch_softmax",
        "temperature": temperature,
        "popularity_weight": popularity_weight,
        "popularity_days": int(config.get("popularity_days", 14)),
        "batch_size": int(config["batch_size"]),
        "max_transactions": config.get("max_transactions"),
        "customers_train": len(customer_to_idx),
        "articles_train": len(article_to_idx),
        "train_interactions": int(len(train_encoded)),
        "valid_interactions": int(len(valid_encoded)),
        "eval_customer_limit": config.get("eval_customer_limit"),
        "history": history,
        "checkpoint": str(checkpoint_path),
    }
    save_json(report, Path(config["report_dir"]) / "two_tower_metrics.json")
    return report


def build_popularity_scores(train_frame, article_to_idx: dict[str, int], popularity_days: int) -> torch.Tensor:
    if train_frame.empty:
        return torch.zeros(len(article_to_idx), dtype=torch.float32)

    recent_frame = train_frame
    if popularity_days > 0:
        cutoff = train_frame["t_dat"].max() - np.timedelta64(popularity_days, "D")
        recent_frame = train_frame[train_frame["t_dat"] >= cutoff]
        if recent_frame.empty:
            recent_frame = train_frame

    counts = recent_frame["article_id"].value_counts()
    scores = np.zeros(len(article_to_idx), dtype=np.float32)
    for article_id, count in counts.items():
        article_idx = article_to_idx.get(article_id)
        if article_idx is not None:
            scores[article_idx] = np.log1p(float(count))

    max_score = float(scores.max())
    if max_score > 0:
        scores = scores / max_score
    return torch.from_numpy(scores)


def build_article_features(articles, article_to_idx: dict[str, int], feature_columns: list[str]) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    features: dict[str, torch.Tensor] = {}
    cardinalities: dict[str, int] = {}
    if not feature_columns:
        return features, cardinalities

    article_table = articles.copy()
    article_table["article_id"] = article_table["article_id"].astype(str).str.zfill(10)
    article_table = article_table.drop_duplicates("article_id").set_index("article_id")

    idx_to_article = {idx: article_id for article_id, idx in article_to_idx.items()}
    ordered_article_ids = [idx_to_article[idx] for idx in range(len(idx_to_article))]
    aligned = article_table.reindex(ordered_article_ids)

    for column in feature_columns:
        if column not in aligned.columns:
            continue
        values = aligned[column].fillna("__missing__").astype(str)
        codes, uniques = values.factorize(sort=True)
        feature_ids = torch.from_numpy((codes + 1).astype(np.int64))
        features[column] = feature_ids
        cardinalities[column] = int(len(uniques) + 1)

    return features, cardinalities


@torch.no_grad()
def evaluate(
    model: TwoTowerRecommender,
    valid_encoded,
    idx_to_article: dict[int, str],
    top_k: int,
    device: torch.device,
    customer_limit: int | None = None,
    popularity_scores: torch.Tensor | None = None,
    popularity_weight: float = 0.0,
    article_features: dict[str, torch.Tensor] | None = None,
) -> dict:
    model.eval()
    relevant_by_customer: dict[int, set[str]] = defaultdict(set)
    for row in valid_encoded.itertuples(index=False):
        relevant_by_customer[int(row.customer_idx)].add(str(row.article_id))

    recalls = []
    maps = []
    evaluated_items = list(relevant_by_customer.items())
    if customer_limit is not None:
        evaluated_items = evaluated_items[:customer_limit]

    for customer_idx, relevant in evaluated_items:
        scores = model.score_all_articles(customer_idx, device, article_features)
        if popularity_scores is not None and popularity_weight > 0:
            scores = scores + popularity_weight * popularity_scores
        top_indices = torch.topk(scores, k=min(top_k, scores.numel())).indices.cpu().tolist()
        recommended = [idx_to_article[idx] for idx in top_indices]
        recalls.append(recall_at_k(recommended, relevant, top_k))
        maps.append(average_precision_at_k(recommended, relevant, top_k))

    return {
        "customers_evaluated": len(evaluated_items),
        "customers_available": len(relevant_by_customer),
        "recall_at_k": sum(recalls) / max(len(recalls), 1),
        "map_at_k": sum(maps) / max(len(maps), 1),
        "top_k": top_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GPU-enabled two-tower recommender.")
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    print(train(load_config(args.config)))


if __name__ == "__main__":
    main()
