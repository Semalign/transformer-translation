"""Central place for constants and the model hyper-parameters."""
from dataclasses import asdict, dataclass

# Special token ids. SentencePiece is trained with exactly these ids (see data/tokenizer.py).
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


@dataclass
class ModelConfig:
    """Everything needed to rebuild the model. It is stored inside every checkpoint."""

    vocab_size: int = 8000
    d_model: int = 256      # width of every token vector
    n_heads: int = 8        # attention heads (d_model must be divisible by n_heads)
    d_ff: int = 1024        # hidden size of the feed-forward sub-layer
    n_layers: int = 3       # number of encoder layers AND decoder layers
    dropout: float = 0.1
    max_len: int = 128      # longest sequence the positional encoding supports
    tie_weights: bool = True  # share source/target embeddings and the output projection
    pre_norm: bool = True     # LayerNorm before each sub-layer (stabler than the original post-norm)
    pad_id: int = PAD_ID

    def to_dict(self) -> dict:
        return asdict(self)
