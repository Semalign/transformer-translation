"""Boolean masks. Convention everywhere in this project:  True = may attend,  False = blocked."""
import torch


def padding_mask(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Hide <pad> positions so no query attends to them.  (B, T) -> (B, 1, 1, T)"""
    return (tokens != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(size: int, device=None) -> torch.Tensor:
    """Lower-triangular matrix: position i may look at positions <= i only.  -> (1, 1, T, T)

        1 0 0 0
        1 1 0 0
        1 1 1 0
        1 1 1 1
    """
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def make_src_mask(src: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Source mask = padding mask only (the encoder may look at every real source word)."""
    return padding_mask(src, pad_id)


def make_tgt_mask(tgt: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Target mask = padding mask AND causal mask. -> (B, 1, T, T)"""
    return padding_mask(tgt, pad_id) & causal_mask(tgt.size(1), tgt.device)
