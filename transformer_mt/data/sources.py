"""Step 1 of data preparation: get raw (source, target) sentence pairs and split them.

Supported sources
    opus_books  OPUS Books (HuggingFace: Helsinki-NLP/opus_books). Only a train split exists, so we split it ourselves.
    iwslt2017   IWSLT 2017 TED talks with the predefined train / validation / test splits.
    toy         Tiny synthetic "language" for smoke tests and quick demos (runs in minutes on CPU).
    custom      Your own tab-separated files:  <path>/train.tsv, valid.tsv, test.tsv  (source<TAB>target per line).
"""
import random
from pathlib import Path
from typing import Dict, List, Tuple

from .dataset import read_pairs

Pair = Tuple[str, str]
Splits = Dict[str, List[Pair]]


# ----------------------------------------------------------------------------------------------- loaders
def _load_opus_books(src: str, tgt: str, seed: int, valid_frac: float, test_frac: float) -> Splits:
    from datasets import load_dataset

    lang_pair = "-".join(sorted([src, tgt]))  # OPUS names pairs alphabetically, e.g. "en-fr"
    data = load_dataset("Helsinki-NLP/opus_books", lang_pair)["train"]
    pairs = [(ex["translation"][src], ex["translation"][tgt]) for ex in data]
    random.Random(seed).shuffle(pairs)
    n_valid, n_test = int(len(pairs) * valid_frac), int(len(pairs) * test_frac)
    return {
        "test": pairs[:n_test],
        "valid": pairs[n_test : n_test + n_valid],
        "train": pairs[n_test + n_valid :],
    }


def _load_iwslt2017(src: str, tgt: str) -> Splits:
    from datasets import load_dataset

    config = f"iwslt2017-{src}-{tgt}"
    last_error = None
    for repo in ("iwslt2017", "IWSLT/iwslt2017"):
        try:
            data = load_dataset(repo, config, trust_remote_code=True)
            break
        except Exception as err:  # noqa: BLE001 - try the next mirror, report the last error
            last_error = err
    else:
        raise RuntimeError(
            f"Could not load IWSLT2017 ({config}). This dataset needs `datasets<4.0`. "
            f"Try `pip install 'datasets<4.0'` or use --dataset opus_books. Original error: {last_error}"
        )
    to_pairs = lambda split: [(ex["translation"][src], ex["translation"][tgt]) for ex in data[split]]  # noqa: E731
    return {"train": to_pairs("train"), "valid": to_pairs("validation"), "test": to_pairs("test")}


def _make_toy(seed: int, n_train: int = 20000, n_valid: int = 500, n_test: int = 500) -> Splits:
    """English-like words -> made-up words, in REVERSED order.

    Reversal makes the cross-attention heatmap an anti-diagonal, a perfect sanity check that attention works.
    """
    english = ("the a one my your red blue big small old new cat dog bird fish king queen man woman child house tree river "
               "road book song moon sun star sees finds loves takes sings runs sleeps near under over quick quiet bright "
               "dark soft loud").split()
    fake = {w: w[::-1] + "ix" for w in english}  # deterministic fake translation of each word
    rng = random.Random(seed)

    def sample() -> Pair:
        words = [rng.choice(english) for _ in range(rng.randint(3, 8))]
        return " ".join(words), " ".join(fake[w] for w in reversed(words))

    make = lambda n: [sample() for _ in range(n)]  # noqa: E731
    return {"train": make(n_train), "valid": make(n_valid), "test": make(n_test)}


def _load_custom(path: str) -> Splits:
    root = Path(path)
    return {name: read_pairs(root / f"{name}.tsv") for name in ("train", "valid", "test")}


# ------------------------------------------------------------------------------------- cleaning / subset
def clean_pairs(pairs: List[Pair], max_words: int, max_ratio: float) -> List[Pair]:
    """Drop empty pairs, very long sentences and pairs whose lengths differ wildly (usually misalignments)."""
    kept = []
    for s, t in pairs:
        s, t = " ".join(s.split()), " ".join(t.split())  # also removes tabs / newlines
        ns, nt = len(s.split()), len(t.split())
        if ns == 0 or nt == 0 or ns > max_words or nt > max_words:
            continue
        if max(ns, nt) / min(ns, nt) > max_ratio:
            continue
        kept.append((s, t))
    return kept


def load_splits(dataset: str, src: str, tgt: str, seed: int = 42, valid_frac: float = 0.05, test_frac: float = 0.05,
                max_words: int = 50, max_ratio: float = 2.5, max_train_samples: int = 0,
                custom_path: str = "") -> Tuple[Splits, dict]:
    """Load, clean and (optionally) sub-sample. Returns (splits, stats) - stats are saved as the data card."""
    if dataset == "opus_books":
        splits = _load_opus_books(src, tgt, seed, valid_frac, test_frac)
    elif dataset == "iwslt2017":
        splits = _load_iwslt2017(src, tgt)
    elif dataset == "toy":
        splits = _make_toy(seed)
    elif dataset == "custom":
        splits = _load_custom(custom_path)
    else:
        raise ValueError(f"Unknown dataset '{dataset}'")

    raw_counts = {k: len(v) for k, v in splits.items()}
    # the toy data is already clean; the others get the length / ratio filter
    if dataset != "toy":
        splits = {k: clean_pairs(v, max_words, max_ratio) for k, v in splits.items()}
    after_clean = {k: len(v) for k, v in splits.items()}

    subset_note = "full training split (after cleaning)"
    if max_train_samples and len(splits["train"]) > max_train_samples:
        random.Random(seed).shuffle(splits["train"])
        splits["train"] = splits["train"][:max_train_samples]
        subset_note = f"random subset of {max_train_samples} training pairs (seed={seed})"

    stats = {
        "dataset": dataset, "src_lang": src, "tgt_lang": tgt, "seed": seed,
        "filters": {"max_words_per_sentence": max_words, "max_length_ratio": max_ratio},
        "raw_counts": raw_counts, "after_cleaning": after_clean,
        "final_counts": {k: len(v) for k, v in splits.items()}, "train_selection": subset_note,
    }
    return splits, stats


def write_tsv(pairs: List[Pair], path: Path) -> None:
    path.write_text("\n".join(f"{s}\t{t}" for s, t in pairs) + "\n", encoding="utf-8")
