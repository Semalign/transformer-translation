"""Generating translations one token at a time (greedy or beam search) and collecting attention maps."""
from typing import Dict, List

import torch
import torch.nn.functional as F

from .data.tokenizer import Tokenizer
from .model import Transformer, make_src_mask, make_tgt_mask


def _prepare_src(texts: List[str], tok: Tokenizer, max_src_len: int, device) -> torch.Tensor:
    ids = [tok.encode(t)[: max_src_len - 1] + [tok.eos_id] for t in texts]
    width = max(len(i) for i in ids)
    return torch.tensor([i + [tok.pad_id] * (width - len(i)) for i in ids], device=device)


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, tok: Tokenizer, max_len: int = 100) -> List[List[int]]:
    """Batched greedy search: at every step pick the most probable next token. The encoder runs only once."""
    model.eval()
    pad, bos, eos = tok.pad_id, tok.bos_id, tok.eos_id
    src_mask = make_src_mask(src, pad)
    memory = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), bos, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        out = model.decode(ys, memory, src_mask, make_tgt_mask(ys, pad))
        logits = model.generator(out[:, -1])
        logits[:, [pad, bos]] = float("-inf")
        next_tok = logits.argmax(-1)
        next_tok = torch.where(done, torch.full_like(next_tok, pad), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        done |= next_tok == eos
        if done.all():
            break
    results = []
    for row in ys[:, 1:].tolist():
        results.append(row[: row.index(eos)] if eos in row else [t for t in row if t != pad])
    return results


@torch.no_grad()
def beam_search(model: Transformer, src: torch.Tensor, tok: Tokenizer, beam_size: int = 4, max_len: int = 100,
                alpha: float = 0.6) -> List[int]:
    """Beam search for ONE sentence (src has batch size 1). Keeps the `beam_size` best partial translations.

    Final candidates are ranked by log-probability divided by a length penalty ((5+len)/6)^alpha.
    """
    model.eval()
    pad, bos, eos = tok.pad_id, tok.bos_id, tok.eos_id
    src_mask = make_src_mask(src, pad)
    memory = model.encode(src, src_mask)
    beams = [[bos]]
    scores = torch.zeros(1, device=src.device)
    finished = []
    penalty = lambda n: ((5 + n) / 6) ** alpha  # noqa: E731

    for _ in range(max_len - 1):
        ys = torch.tensor(beams, device=src.device)
        n = ys.size(0)
        out = model.decode(ys, memory.expand(n, -1, -1), src_mask.expand(n, -1, -1, -1), make_tgt_mask(ys, pad))
        log_probs = F.log_softmax(model.generator(out[:, -1]).float(), dim=-1)
        log_probs[:, [pad, bos]] = float("-inf")
        vocab = log_probs.size(-1)
        top_scores, top_idx = (scores.unsqueeze(1) + log_probs).view(-1).topk(2 * beam_size)

        new_beams, new_scores = [], []
        for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
            b, token = divmod(idx, vocab)
            seq = beams[b] + [token]
            if token == eos:
                finished.append((score / penalty(len(seq) - 1), seq[1:-1]))
            else:
                new_beams.append(seq)
                new_scores.append(score)
            if len(new_beams) == beam_size:
                break
        if not new_beams or len(finished) >= beam_size:
            break
        beams, scores = new_beams, torch.tensor(new_scores, device=src.device)

    if not finished:  # hit max_len: fall back to the best unfinished beam
        finished = [(scores[0].item() / penalty(len(beams[0]) - 1), beams[0][1:])]
    return max(finished, key=lambda x: x[0])[1]


def translate(model: Transformer, tok: Tokenizer, sentences: List[str], device, beam_size: int = 1,
              max_len: int = 100, batch_size: int = 64) -> List[str]:
    """Translate raw sentences. beam_size=1 -> fast batched greedy search, >1 -> beam search."""
    outputs: List[str] = []
    max_src_len = model.cfg.max_len
    if beam_size <= 1:
        for i in range(0, len(sentences), batch_size):
            src = _prepare_src(sentences[i : i + batch_size], tok, max_src_len, device)
            outputs += [tok.decode(ids) for ids in greedy_decode(model, src, tok, max_len)]
    else:
        for sentence in sentences:
            src = _prepare_src([sentence], tok, max_src_len, device)
            outputs.append(tok.decode(beam_search(model, src, tok, beam_size, max_len)))
    return outputs


@torch.no_grad()
def collect_attention(model: Transformer, src_ids: List[int], tgt_in_ids: List[int], device) -> Dict[str, List[torch.Tensor]]:
    """Run one teacher-forced pass and return every layer's attention weights (heads, len_q, len_k) as CPU tensors."""
    model.eval()
    model.set_store_attention(True)
    src = torch.tensor([src_ids], device=device)
    tgt = torch.tensor([tgt_in_ids], device=device)
    model(src, tgt)
    maps = {
        "encoder_self": [l.self_attn.attn_weights[0].cpu() for l in model.encoder.layers],
        "decoder_self": [l.self_attn.attn_weights[0].cpu() for l in model.decoder.layers],
        "cross": [l.cross_attn.attn_weights[0].cpu() for l in model.decoder.layers],
    }
    model.set_store_attention(False)
    return maps
