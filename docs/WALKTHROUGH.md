# Code walkthrough — one class at a time

A guide for explaining the code. Each class does **one job**; the "Say this" line is a one-sentence explanation
you can use on a slide. The order follows the lecture: *database lookup → scores → softmax → weighted sum → blocks → model*.

## 1. Attention (`model/attention.py`)

| Piece | Job | Say this |
|---|---|---|
| `scaled_dot_product_attention` | One function, four lines: scores → mask → softmax → weighted sum of values | "A soft database lookup: the query is compared with every key, the scores become weights, and the answer is the weighted mix of the values." |
| `MultiHeadAttention` | Projects the input into `n_heads` small spaces, runs the function above in each, concatenates | "Several lookups in parallel, each free to look for something different." |

The **same class** is used three times:

| Where | query | key / value | mask |
|---|---|---|---|
| Encoder self-attention | source | source | padding |
| Decoder masked self-attention | target | target | padding + causal |
| Decoder cross-attention | target | encoder output | source padding |

Lecture link: the query/key/value database (slides 2–4), dot-product scores (5–7), softmax instead of normalising
by the sum (8). The `/ sqrt(d_k)` keeps the dot products from growing with the dimension.

## 2. Embeddings (`model/embeddings.py`)

| Class | Job | Say this |
|---|---|---|
| `TokenEmbedding` | token id → vector | "A learned dictionary from word-pieces to vectors." |
| `SinusoidalPositionalEncoding` | adds a fixed sin/cos pattern per position | "Attention has no sense of order, so we add the position to each vector." |

## 3. Masks (`model/masks.py`)

| Function | Job | Say this |
|---|---|---|
| `padding_mask` | hides `<pad>` tokens | "Padding is only there to make batches rectangular; nobody should look at it." |
| `causal_mask` | lower-triangular matrix | "While training, the decoder sees the whole target sentence at once, so we must stop word *i* from looking at words after *i*." |
| `make_tgt_mask` | padding AND causal | → heatmap `results/decoder_self_attention.png` |

## 4. Layers (`model/layers.py`)

| Class | Job | Say this |
|---|---|---|
| `PositionwiseFeedForward` | two linear layers per position | "Attention mixes information between words; the feed-forward network processes each word on its own." |
| `SublayerConnection` | residual + LayerNorm + dropout around any sub-layer | "Wrap every sub-layer the same way so deep stacks train." |
| `EncoderLayer` | self-attention → feed-forward | "Every source word gathers context from the other source words." |
| `DecoderLayer` | masked self-attention → **cross-attention** → feed-forward | "First look at what I have written so far, then look at the source sentence, then think." |

## 5. The model (`model/transformer.py`)

| Class | Job | Say this |
|---|---|---|
| `Encoder` | N × `EncoderLayer` | "Reads the source once and produces one vector per source token (the *memory*)." |
| `Decoder` | N × `DecoderLayer` | "Produces the target one token at a time, reading the memory through cross-attention." |
| `Transformer` | embeddings + encoder + decoder + output projection; `encode`, `decode`, `forward` | "Training calls `forward` (teacher forcing). Translation calls `encode` once and `decode` repeatedly." |

## 6. Data pipeline (`data/`)

| Piece | Job |
|---|---|
| `sources.py` | load OPUS Books / IWSLT / toy / custom data, clean it, make splits, document the subset |
| `tokenizer.py` | joint SentencePiece BPE; special ids `<pad>=0 <unk>=1 <bos>=2 <eos>=3` |
| `dataset.py` | `TranslationDataset` + collate function that creates the shifted pair: decoder input `[<bos> y1 … yn]`, labels `[y1 … yn <eos>]` |

## 7. Training and generation

| Piece | Job | Say this |
|---|---|---|
| `trainer.py → Trainer` | Adam + Noam warm-up, label smoothing, AMP, early stopping, saves the best checkpoint | "Learning rate warms up, then decays; we keep the checkpoint with the lowest validation loss." |
| `inference.py → greedy_decode` | pick the most probable token each step | "Generate one token, append it, repeat until `<eos>`." |
| `inference.py → beam_search` | keep the k best partial translations | "Greedy can't undo a bad choice; beam search keeps alternatives alive." |
| `inference.py → collect_attention` | returns every layer's attention weights | feeds the heatmaps |

## Suggested live-demo order (≈10 minutes)

1. `pytest -q` — "we verified attention against PyTorch's reference and proved the causal mask blocks the future."
2. Open `attention.py` — walk through the four lines of `scaled_dot_product_attention`.
3. Show the three attention uses in the table above (`layers.py`).
4. Show `results/loss_curve.png`, then `python translate.py --examples 3`.
5. Show the two heatmaps: *hatched triangle = causal mask*, *cross-attention = which source words are read*.
6. Optional: `python translate.py --text "..."` with a sentence from the audience.
