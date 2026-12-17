# Transformer Translation from Scratch

An encoder–decoder **Transformer** ("Attention Is All You Need", Vaswani et al., 2017) for machine translation,
written in plain PyTorch. Scaled dot-product attention, multi-head attention, positional encoding, masks and the
encoder/decoder blocks are all implemented by hand — **no `nn.MultiheadAttention`, no `nn.Transformer`**.

> **Group 6 assignment** · English → French on OPUS Books (English → German on IWSLT 2017 is also supported)

**Included OPUS Books result:** BLEU 23.23 · chrF 48.35 on 5,885 held-out test sentences · 7.58 M parameters · best epoch 15
Full metrics are in [`results/metrics.json`](results/metrics.json); the trained checkpoint and tokenizer are included in `checkpoints/`.

The included run uses the full cleaned OPUS Books English→French training split. IWSLT 2017 English→German and the
synthetic toy dataset are also supported.

---

## 1. What is in the box

| Requirement of the assignment | Where it is implemented |
|---|---|
| Scaled dot-product attention | [`transformer_mt/model/attention.py`](transformer_mt/model/attention.py) → `scaled_dot_product_attention` |
| Multi-head attention (reused for self- **and** cross-attention) | same file → `MultiHeadAttention` |
| Sinusoidal positional encoding | [`model/embeddings.py`](transformer_mt/model/embeddings.py) |
| Causal and padding masks | [`model/masks.py`](transformer_mt/model/masks.py) |
| Encoder block (self-attention) | [`model/layers.py`](transformer_mt/model/layers.py) → `EncoderLayer` |
| Decoder block (masked self-attention + cross-attention) | same file → `DecoderLayer` |
| Full model | [`model/transformer.py`](transformer_mt/model/transformer.py) → `Encoder`, `Decoder`, `Transformer` |
| Data preparation (separate module) | [`data/`](transformer_mt/data) and [`prepare_data.py`](prepare_data.py) |
| Training (separate script) | [`trainer.py`](transformer_mt/trainer.py) and [`train.py`](train.py) |
| Translation (separate script, same model) | [`inference.py`](transformer_mt/inference.py) and [`translate.py`](translate.py) |
| Loss curves, examples, attention heatmaps | [`visualize.py`](visualize.py), [`translate.py --examples 3`](translate.py), [`plotting.py`](transformer_mt/plotting.py) |

`train.py`, `translate.py`, `evaluate.py` and `visualize.py` all build the model through the same `Transformer` class.
A class-by-class explanation for presenting is in [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md).

## 2. Architecture

```mermaid
flowchart LR
    S["Source tokens"] --> SE["Embedding + positional encoding"] --> ENC["Encoder x N<br/>self-attention + feed-forward"]
    T["Target tokens (shifted right)"] --> TE["Embedding + positional encoding"] --> MSA
    subgraph DEC["Decoder layer x N"]
        MSA["Masked self-attention"] --> CA["Cross-attention"] --> FF["Feed-forward"]
    end
    ENC -- "memory (keys, values)" --> CA
    FF --> OUT["Linear + softmax: next token"]
```

| Hyper-parameter | Value | | Hyper-parameter | Value |
|---|---|---|---|---|
| `d_model` | 256 | | Layers (enc / dec) | 3 / 3 |
| Heads | 8 (`d_k` = 32) | | Feed-forward size | 1024 |
| Dropout | 0.1 | | Vocabulary | 8000 joint BPE (SentencePiece) |
| Optimizer | Adam (β=0.9/0.98) + Noam warm-up (2000 steps) | | Loss | Cross-entropy, label smoothing 0.1 |

Design choices: pre-LayerNorm (more stable for short training; `--post_ln` gives the original layout), shared
source/target/output embedding matrix (joint vocabulary), gradient clipping at 1.0, mixed precision on GPU.

## 3. Setup

```bash
git clone <your-repo-url> && cd <repo-folder>
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
pytest -q                                              # attention, masks, positional encoding and model tests
```

## 4. Quick start

### A. Just try the trained model (no training, no downloads)

The folder `checkpoints/` contains the trained weights, the tokenizer and the held-out test set.

```bash
python translate.py --text "The old man walked slowly along the river."    # translate your own sentence
python translate.py --examples 3                                            # 3 held-out examples: source / reference / model
python evaluate.py                                                          # BLEU + chrF on the test set
python visualize.py                                                         # regenerate every figure in results/
```

### B. Reproduce everything from scratch

```bash
# 1) download, clean, split, train the tokenizer           (~2 min)
python prepare_data.py --dataset opus_books --src_lang en --tgt_lang fr

# 2) train (GPU recommended: ~3 min/epoch on a Colab T4)    -> checkpoints/ and results/history.json
python train.py --data_dir data/processed/opus_books_en-fr --epochs 15

# 3) evaluate, translate, plot
python evaluate.py
python translate.py --examples 3
python visualize.py
```

Other datasets

```bash
python prepare_data.py --dataset iwslt2017 --src_lang en --tgt_lang de       # TED talks, predefined splits
python prepare_data.py --dataset custom --custom_path my_tsv_folder          # your own train/valid/test.tsv
python prepare_data.py --dataset toy --vocab_size 300                        # 1-minute sanity check (reversed fake language)
```

### C. Google Colab

Open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) in Colab, switch to a GPU runtime
(*Runtime → Change runtime type → T4 GPU*) and run all cells.

## 5. Data

| | |
|---|---|
| Dataset | OPUS Books, English → French (`Helsinki-NLP/opus_books`) |
| Splits | OPUS Books provides a train split; shuffled with seed 42 and split into 90 % train / 5 % validation / 5 % test before cleaning |
| Counts after cleaning | 105,650 train; 5,908 validation; 5,885 test pairs |
| Cleaning | Empty pairs, sentences over 50 words, and pairs with word-count ratio above 2.5 are removed; pairs longer than 100 BPE tokens are skipped for model training |
| Training subset | Full cleaned training split; no subsampling |
| Tokenizer | Joint SentencePiece BPE, 8,000 pieces, trained on the training split only |
| Data card | [`results/data_card.json`](results/data_card.json) |

## 6. Results

Results below are from the included OPUS Books checkpoint. Evaluation uses greedy decoding on the complete held-out test
set; the sample translations use beam search with beam size 4.

| Metric | Result |
|---|---:|
| BLEU | 23.23 |
| chrF | 48.35 |
| Test sentences | 5,885 |
| Best epoch | 15 |
| Best validation loss | 2.0026 |
| Trainable parameters | 7,578,624 |

The training run used `d_model=256`, 8 heads, 3 encoder and decoder layers, `d_ff=1024`, batch size 64, 15 epochs,
and seed 42. Per-epoch training and validation losses are in [`results/history.json`](results/history.json).

**Training and validation loss** (`results/loss_curve.png`)

![loss curve](results/loss_curve.png)

**Three held-out examples** (`results/examples.md`)

| # | Source | Reference | Model translation |
|---|---|---|---|
| 1 | Mme. Bonacieux looked earnestly at the young man. | Mme Bonacieux regarda fixement le jeune homme. | Mme Bonacieux regarda gravement le jeune homme. |
| 2 | "Early eighteenth century, unless it is a forgery." | – Qui date du début du XVIIIe siècle, s’il ne s’agit pas d’un faux. | -- À dix-huitième siècle, si c'est un pardon. |
| 3 | At other moments, he would rise with a bound from his chair. | Dans d’autres instants, il se levait en sursaut de sa chaise. | D'autres moments, il se levait d'un bond de sa chaise. |

**Masked decoder self-attention** — the hatched upper triangle is the causal mask: a target word can never see future words.

![decoder self-attention](results/decoder_self_attention.png)

**Encoder–decoder cross-attention** — which source tokens the decoder reads while producing each target token.

![cross-attention](results/cross_attention.png)

More: `results/cross_attention_all_heads.png` (every head side by side).

## 7. Repository layout

```
.
├── prepare_data.py          # step 1: download, clean, split, train tokenizer
├── train.py                 # step 2: train
├── translate.py             # step 3: translate sentences / show held-out examples
├── evaluate.py              # BLEU + chrF on the test set
├── visualize.py             # loss curve + attention heatmaps
├── transformer_mt/
│   ├── config.py            # ModelConfig + special-token ids
│   ├── data/                # sources.py  tokenizer.py  dataset.py
│   ├── model/               # attention.py embeddings.py masks.py layers.py transformer.py
│   ├── trainer.py           # training loop, Noam schedule, early stopping
│   ├── inference.py         # greedy + beam search, attention extraction
│   ├── plotting.py          # figures
│   └── utils.py             # seeding, checkpoint save/load
├── tests/                   # pytest: attention, masks, positional encoding, full model
├── notebooks/colab_train.ipynb
├── docs/WALKTHROUGH.md      # class-by-class guide for the presentation
├── checkpoints/             # best.pt, tokenizer.model, test.tsv  (trained model)
└── results/                 # loss curve, heatmaps, metrics, examples
```

## 8. Tests

`pytest -q` checks, among other things, that our attention equals PyTorch's reference result, that the causal mask
makes the output at position *i* independent of tokens after *i*, that padding never changes the encoding of real
tokens, and that the model can overfit a tiny batch.

## 9. References

Vaswani et al., *Attention Is All You Need* (2017) · Dive into Deep Learning, ch. 10 · course slides *Attention and the Transformer*.

## License

MIT — see [LICENSE](LICENSE).
