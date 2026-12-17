"""Joint SentencePiece (BPE) tokenizer shared by source and target languages."""
import tempfile
from pathlib import Path
from typing import List

import sentencepiece as spm

from ..config import BOS_ID, EOS_ID, PAD_ID, UNK_ID


def train_tokenizer(sentences: List[str], model_prefix: str, vocab_size: int = 8000) -> None:
    """Train a BPE model on the training sentences of BOTH languages. Writes <model_prefix>.model/.vocab."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(sentences))
        corpus = f.name
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=model_prefix, vocab_size=vocab_size, model_type="bpe",
        character_coverage=1.0, pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        input_sentence_size=1_000_000, shuffle_input_sentence=True, hard_vocab_limit=False,
    )
    Path(corpus).unlink(missing_ok=True)


class Tokenizer:
    """Thin wrapper that hides SentencePiece details from the rest of the code."""

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = PAD_ID, UNK_ID, BOS_ID, EOS_ID

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str) -> List[int]:
        return self.sp.encode(text, out_type=int)

    def decode(self, ids: List[int]) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id}
        return self.sp.decode([i for i in ids if i not in specials])

    def pieces(self, ids: List[int]) -> List[str]:
        """Readable sub-word pieces (leading '▁' marks a word start; removed for plots)."""
        names = {self.bos_id: "<bos>", self.eos_id: "<eos>", self.pad_id: "<pad>"}
        return [names.get(i) or self.sp.id_to_piece(i).replace("\u2581", "") or "\u2581" for i in ids]
