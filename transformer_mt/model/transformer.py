"""The full encoder-decoder Transformer. train.py and translate.py both import THIS class."""
import torch
import torch.nn as nn

from ..config import ModelConfig
from .embeddings import SinusoidalPositionalEncoding, TokenEmbedding
from .layers import DecoderLayer, EncoderLayer
from .masks import make_src_mask, make_tgt_mask


class Encoder(nn.Module):
    """Embeddings + positions -> N x EncoderLayer. Output ("memory") has one vector per source token."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.pre_norm) for _ in range(cfg.n_layers)]
        )
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class Decoder(nn.Module):
    """Embeddings + positions -> N x DecoderLayer. Reads the encoder memory through cross-attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.pre_norm) for _ in range(cfg.n_layers)]
        )
        self.norm = nn.LayerNorm(cfg.d_model) if cfg.pre_norm else nn.Identity()

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """src tokens + (shifted) target tokens  ->  logits over the target vocabulary."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.src_embed = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.tgt_embed = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.src_pos = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.tgt_pos = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.generator = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # hidden state -> vocabulary scores

        if cfg.tie_weights:  # joint vocabulary => one shared embedding matrix (fewer parameters)
            self.tgt_embed.embed.weight = self.src_embed.embed.weight
            self.generator.weight = self.tgt_embed.embed.weight
        self._init_parameters()

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for embed in (self.src_embed.embed, self.tgt_embed.embed):
            nn.init.normal_(embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
            with torch.no_grad():
                embed.weight[self.cfg.pad_id].zero_()

    # --- the three pieces used by training and by generation -----------------------------------------
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.src_pos(self.src_embed(src)), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask) -> torch.Tensor:
        return self.decoder(self.tgt_pos(self.tgt_embed(tgt)), memory, src_mask, tgt_mask)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced pass used in training. Returns logits of shape (B, T_tgt, vocab)."""
        src_mask = make_src_mask(src, self.cfg.pad_id)
        tgt_mask = make_tgt_mask(tgt_in, self.cfg.pad_id)
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(tgt_in, memory, src_mask, tgt_mask))

    # --- helpers for visualisation ---------------------------------------------------------------------
    def set_store_attention(self, flag: bool) -> None:
        """Ask every attention module to keep its last attention weights (used by visualize.py)."""
        for layer in self.encoder.layers:
            layer.self_attn.store_attention = flag
        for layer in self.decoder.layers:
            layer.self_attn.store_attention = flag
            layer.cross_attn.store_attention = flag

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
