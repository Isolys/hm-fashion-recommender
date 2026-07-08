from __future__ import annotations

import torch.nn.functional as F
import torch
from torch import nn


class TwoTowerRecommender(nn.Module):
    def __init__(self, num_customers: int, num_articles: int, embedding_dim: int) -> None:
        super().__init__()
        self.customer_embedding = nn.Embedding(num_customers, embedding_dim)
        self.article_embedding = nn.Embedding(num_articles, embedding_dim)
        self.customer_bias = nn.Embedding(num_customers, 1)
        self.article_bias = nn.Embedding(num_articles, 1)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.customer_embedding.weight, std=0.05)
        nn.init.normal_(self.article_embedding.weight, std=0.05)
        nn.init.zeros_(self.customer_bias.weight)
        nn.init.zeros_(self.article_bias.weight)

    def forward(self, customer_idx: torch.Tensor, article_idx: torch.Tensor) -> torch.Tensor:
        customer_vec = self.customer_embedding(customer_idx)
        article_vec = self.article_embedding(article_idx)
        score = (customer_vec * article_vec).sum(dim=1)
        score = score + self.customer_bias(customer_idx).squeeze(1) + self.article_bias(article_idx).squeeze(1)
        return score

    def encode_customers(self, customer_idx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.customer_embedding(customer_idx), dim=1)

    def encode_articles(self, article_idx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.article_embedding(article_idx), dim=1)

    def in_batch_logits(self, customer_idx: torch.Tensor, article_idx: torch.Tensor, temperature: float) -> torch.Tensor:
        customer_vec = self.encode_customers(customer_idx)
        article_vec = self.encode_articles(article_idx)
        logits = customer_vec @ article_vec.T
        logits = logits / temperature
        logits = logits + self.article_bias(article_idx).squeeze(1).unsqueeze(0)
        return logits

    @torch.no_grad()
    def score_all_articles(self, customer_idx: int, device: torch.device) -> torch.Tensor:
        customer = torch.tensor([customer_idx], device=device)
        articles = torch.arange(self.article_embedding.num_embeddings, device=device)
        customer_vec = self.encode_customers(customer)
        article_vec = self.encode_articles(articles)
        scores = (customer_vec @ article_vec.T).squeeze(0)
        scores = scores + self.customer_bias(customer).squeeze(1) + self.article_bias(articles).squeeze(1)
        return scores
