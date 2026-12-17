"""Fast CPU tests that check the maths: attention, masks, positional encoding and the full model."""
import math

import pytest
import torch
import torch.nn.functional as F

from transformer_mt.config import ModelConfig
from transformer_mt.model import (MultiHeadAttention, SinusoidalPositionalEncoding, Transformer, causal_mask,
                                  make_tgt_mask, scaled_dot_product_attention)

PAD = 0


@pytest.fixture
def small_model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=50, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0, max_len=32)
    return Transformer(cfg).eval()


def test_attention_matches_pytorch_reference():
    """Our scaled dot-product attention equals torch's reference implementation (used here for checking only)."""
    q, k, v = (torch.randn(2, 4, 5, 8) for _ in range(3))
    mask = causal_mask(5)
    ours, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_attention_weights_are_a_distribution():
    q, k, v = (torch.randn(1, 2, 4, 8) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 4), atol=1e-5) and (w >= 0).all()


def test_causal_mask_blocks_the_future():
    _, w = scaled_dot_product_attention(*(torch.randn(1, 1, 5, 8) for _ in range(3)), mask=causal_mask(5))
    assert torch.all(torch.triu(w[0, 0], diagonal=1) == 0)


def test_multihead_attention_shapes_for_self_and_cross():
    mha = MultiHeadAttention(32, 4, 0.0)
    x, memory = torch.randn(2, 6, 32), torch.randn(2, 9, 32)
    assert mha(x, x, x).shape == (2, 6, 32)            # self-attention
    assert mha(x, memory, memory).shape == (2, 6, 32)  # cross-attention (different lengths)


def test_positional_encoding_values():
    pe = SinusoidalPositionalEncoding(16, 20, dropout=0.0).pe[0]
    assert torch.allclose(pe[0, 0::2], torch.zeros(8)) and torch.allclose(pe[0, 1::2], torch.ones(8))  # sin(0), cos(0)
    assert math.isclose(pe[3, 0].item(), math.sin(3), rel_tol=1e-5)


def test_target_mask_combines_padding_and_causality():
    tgt = torch.tensor([[2, 5, 6, PAD]])
    mask = make_tgt_mask(tgt, PAD)[0, 0]
    assert mask.shape == (4, 4)
    assert not mask[:, 3].any()          # nobody attends to the pad column
    assert not mask[0, 1] and mask[2, 1]  # future blocked, past allowed


def test_decoder_cannot_see_future_tokens(small_model):
    """Changing a LATER target token must not change the predictions of EARLIER positions."""
    src = torch.randint(4, 50, (1, 7))
    a = torch.tensor([[2, 10, 11, 12, 13]])
    b = torch.tensor([[2, 10, 11, 12, 40]])  # differs only in the last token
    la, lb = small_model(src, a), small_model(src, b)
    assert torch.allclose(la[:, :4], lb[:, :4], atol=1e-5)
    assert not torch.allclose(la[:, 4], lb[:, 4], atol=1e-5)


def test_padding_does_not_change_encoder_output(small_model):
    """Padding a source sentence with <pad> must give the same encoding for the real tokens."""
    from transformer_mt.model import make_src_mask

    short = torch.tensor([[5, 6, 7, 3]])
    padded = torch.tensor([[5, 6, 7, 3, PAD, PAD]])
    out_short = small_model.encode(short, make_src_mask(short, PAD))
    out_padded = small_model.encode(padded, make_src_mask(padded, PAD))
    assert torch.allclose(out_short, out_padded[:, :4], atol=1e-5)


def test_forward_shape_and_weight_tying(small_model):
    logits = small_model(torch.randint(4, 50, (3, 8)), torch.randint(4, 50, (3, 5)))
    assert logits.shape == (3, 5, 50)
    assert small_model.generator.weight is small_model.src_embed.embed.weight


def test_model_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=30, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0, max_len=16)
    model = Transformer(cfg)
    src = torch.randint(4, 30, (8, 6))
    tgt = torch.cat([torch.full((8, 1), 2), torch.randint(4, 30, (8, 5)), torch.full((8, 1), 3)], dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = last = None
    for step in range(150):
        loss = F.cross_entropy(model(src, tgt[:, :-1]).reshape(-1, 30), tgt[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        last = loss.item()
    assert last < 0.3 * first
