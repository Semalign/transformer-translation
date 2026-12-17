"""Building blocks: feed-forward network, residual wrapper, encoder layer, decoder layer."""
import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class PositionwiseFeedForward(nn.Module):
    """Two linear layers applied to every position independently: d_model -> d_ff -> d_model."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SublayerConnection(nn.Module):
    """Wraps any sub-layer with  residual connection + LayerNorm + dropout.

    pre_norm=True :  x + Dropout(Sublayer(LayerNorm(x)))   (default, trains more stably)
    pre_norm=False:  LayerNorm(x + Dropout(Sublayer(x)))   (original paper)
    """

    def __init__(self, d_model: int, dropout: float, pre_norm: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        if self.pre_norm:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """[ self-attention ] -> [ feed-forward ]   (each wrapped in residual + norm)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, pre_norm: bool = True):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayers = nn.ModuleList([SublayerConnection(d_model, dropout, pre_norm) for _ in range(2)])

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.sublayers[0](x, lambda h: self.self_attn(h, h, h, src_mask))
        return self.sublayers[1](x, self.ffn)


class DecoderLayer(nn.Module):
    """[ masked self-attention ] -> [ cross-attention over the encoder output ] -> [ feed-forward ]."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, pre_norm: bool = True):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)    # same class ...
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)   # ... reused for cross-attention
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayers = nn.ModuleList([SublayerConnection(d_model, dropout, pre_norm) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        # target words look at earlier target words only (causal mask)
        x = self.sublayers[0](x, lambda h: self.self_attn(h, h, h, tgt_mask))
        # queries come from the decoder, keys/values come from the encoder output ("memory")
        x = self.sublayers[1](x, lambda h: self.cross_attn(h, memory, memory, src_mask))
        return self.sublayers[2](x, self.ffn)
