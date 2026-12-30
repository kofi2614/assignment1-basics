import math

import torch
import torch.nn as nn
from einops import einsum, rearrange
from torch import float
from torch._tensor import Tensor
from typing_extensions import Optional


class LinearBlock(nn.Module):

    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        self.W = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        std: float = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.W, mean=0, std=std, a=-3 * std, b=3 * std)
        print("linear", self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.device:
            x = x.to(device=self.device, dtype=self.dtype)
        Y = einsum(
            x,
            self.W,
            "batch seq in_features, out_features in_features -> batch seq out_features",
        )
        return Y


class EmbeddingBlock(nn.Module):

    def __init__(
        self, num_embeddings: int, embedding_dim: int, device=None, dtype=None
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        torch.nn.init.trunc_normal_(self.embedding, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[token_ids]
