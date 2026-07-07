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
    def __init__(self, encoded, num_articles: int, negative_samples: int, seed: int) -> None:
        self.customers = encoded["customer_idx"].to_numpy(dtype=np.int64)
        self.articles = encoded["article_idx"].to_numpy(dtype=np.int64)
        self.num_articles = num_articles
        self.negative_samples = negative_samples
        self.rng = np.random.default_rng(seed)
        self.positive_pairs = set(zip(self.customers.tolist(), self.articles.tolist()))

    def __len__(self) -> int:
        return len(self.customers) * (1 + self.negative_samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positive_index = index // (1 + self.negative_samples)
        is_positive = index % (1 + self.negative_samples) == 0
        customer = int(self.customers[positive_index])
        if is_positive:
            article = int(self.articles[positive_index])
            label = 1.0
        else:
            article = int(self.rng.integers(0, self.num_articles))
            attempts = 0
            while (customer, article) in self.positive_pairs and attempts < 20:
                article = int(self.rng.integers(0, self.num_articles))
                attempts += 1
            label = 0.0
        return torch.tensor(customer), torch.tensor(article), torch.tensor(label, dtype=torch.float32)


def train(config: dict) -> dict:
    seed_everything(int(config["seed"]))
    catalog = load_catalog(config["data_dir"])
    interactions = filter_interactions(
        catalog.transactions,
        int(config["min_customer_interactions"]),
        int(config["min_article_interactions"]),
    )
    train_frame, valid_frame = time_split(interactions, int(config["validation_days"]))
    customer_to_idx, article_to_idx = build_id_maps(train_frame)
    idx_to_article = {idx: article_id for article_id, idx in article_to_idx.items()}
    train_encoded = encode_interactions(train_frame, customer_to_idx, article_to_idx)
    valid_encoded = encode_interactions(valid_frame, customer_to_idx, article_to_idx)

    device = get_device()
    print(f"Training device: {describe_device(device)}")
    model = TwoTowerRecommender(
        num_customers=len(customer_to_idx),
        num_articles=len(article_to_idx),
        embedding_dim=int(config["embedding_dim"]),
    ).to(device)

    dataset = InteractionDataset(train_encoded, len(article_to_idx), int(config["negative_samples"]), int(config["seed"]))
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for customers, articles, labels in tqdm(loader, desc=f"epoch {epoch}", leave=False):
            customers = customers.to(device, non_blocking=True)
            articles = articles.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(customers, articles)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        train_loss = total_loss / max(len(dataset), 1)
        metrics = evaluate(model, valid_encoded, idx_to_article, int(config["top_k"]), device)
        print(f"epoch={epoch} train_loss={train_loss:.4f} recall@{config['top_k']}={metrics['recall_at_k']:.4f} map@{config['top_k']}={metrics['map_at_k']:.4f}")

    model_dir = Path(config["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "best_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "customer_to_idx": customer_to_idx,
            "article_to_idx": article_to_idx,
            "embedding_dim": int(config["embedding_dim"]),
        },
        checkpoint_path,
    )
    metrics["checkpoint"] = str(checkpoint_path)
    save_json(metrics, Path(config["report_dir"]) / "two_tower_metrics.json")
    return metrics


@torch.no_grad()
def evaluate(model: TwoTowerRecommender, valid_encoded, idx_to_article: dict[int, str], top_k: int, device: torch.device) -> dict:
    model.eval()
    relevant_by_customer: dict[int, set[str]] = defaultdict(set)
    for row in valid_encoded.itertuples(index=False):
        relevant_by_customer[int(row.customer_idx)].add(str(row.article_id))

    recalls = []
    maps = []
    for customer_idx, relevant in relevant_by_customer.items():
        scores = model.score_all_articles(customer_idx, device)
        top_indices = torch.topk(scores, k=min(top_k, scores.numel())).indices.cpu().tolist()
        recommended = [idx_to_article[idx] for idx in top_indices]
        recalls.append(recall_at_k(recommended, relevant, top_k))
        maps.append(average_precision_at_k(recommended, relevant, top_k))

    return {
        "customers_evaluated": len(relevant_by_customer),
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

