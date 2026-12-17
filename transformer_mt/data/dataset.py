"""Step 2: turn the prepared TSV files into padded tensors for the model."""
from pathlib import Path
from typing import List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .tokenizer import Tokenizer


def read_pairs(path) -> List[Tuple[str, str]]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            pairs.append((parts[0], parts[1]))
    return pairs


class TranslationDataset(Dataset):
    """Holds tokenised pairs.

        source ids : [ w1 w2 ... wn <eos> ]
        target ids : [ <bos> t1 t2 ... tm <eos> ]

    Pairs longer than `max_len` tokens are dropped (documented in the README).
    """

    def __init__(self, pairs: List[Tuple[str, str]], tokenizer: Tokenizer, max_len: int = 100):
        self.tok = tokenizer
        self.pairs, self.items = [], []
        for src_text, tgt_text in pairs:
            src_ids = tokenizer.encode(src_text) + [tokenizer.eos_id]
            tgt_ids = [tokenizer.bos_id] + tokenizer.encode(tgt_text) + [tokenizer.eos_id]
            if len(src_ids) <= max_len and len(tgt_ids) <= max_len:
                self.pairs.append((src_text, tgt_text))
                self.items.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        src, tgt = self.items[idx]
        return torch.tensor(src), torch.tensor(tgt)


def make_collate_fn(pad_id: int):
    """Pads a batch and creates the teacher-forcing pair:  decoder input = tgt[:-1],  labels = tgt[1:]."""

    def collate(batch):
        src, tgt = zip(*batch)
        src = pad_sequence(src, batch_first=True, padding_value=pad_id)
        tgt = pad_sequence(tgt, batch_first=True, padding_value=pad_id)
        return src, tgt[:, :-1], tgt[:, 1:]

    return collate


def make_loader(dataset: TranslationDataset, batch_size: int, shuffle: bool, pad_id: int, num_workers: int = 2):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate_fn(pad_id),
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())
