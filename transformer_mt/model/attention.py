"""Attention: the heart of the Transformer.

One implementation is reused for all three attention types in the model:

    * encoder self-attention        -> query = key = value = source states
    * masked decoder self-attention -> query = key = value = target states  (+ causal mask)
    * encoder-decoder cross-attention -> query = target states, key = value = encoder output
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    Args:
        query: (batch, heads, len_q, d_k)
        key:   (batch, heads, len_k, d_k)
        value: (batch, heads, len_k, d_v)
        mask:  bool tensor broadcastable to (batch, heads, len_q, len_k). True = may attend, False = blocked.
    Returns:
        output:  (batch, heads, len_q, d_v)  - weighted sum of the values
        weights: (batch, heads, len_q, len_k) - the attention probabilities (each row sums to 1)
    """
    d_k = query.size(-1)
    # 1) compatibility score between every query and every key (dot product)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # 2) blocked positions get the most negative number, so softmax turns them into exactly 0
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    # 3) softmax: scores -> non-negative weights that sum to 1
    weights = F.softmax(scores, dim=-1)
    # 4) weighted sum of the values
    attended = weights if dropout is None else dropout(weights)
    return torch.matmul(attended, value), weights


class MultiHeadAttention(nn.Module):
    """Runs several scaled dot-product attentions in parallel on different learned projections.

    Each head works in a smaller space (d_k = d_model / n_heads), so the cost is the same as one big head
    but different heads can specialise (e.g. one tracks word alignment, another tracks the previous word).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        # Used by visualisations only: when True, the last attention weights are kept in `attn_weights`.
        self.store_attention = False
        self.attn_weights: Optional[torch.Tensor] = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, L, d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch = query.size(0)
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        if self.store_attention:
            self.attn_weights = weights.detach()

        # concatenate the heads back together and mix them with the output projection
        out = out.transpose(1, 2).contiguous().view(batch, -1, self.n_heads * self.d_k)
        return self.w_o(out)
