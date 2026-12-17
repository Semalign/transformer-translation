"""STEP 1 - Download the dataset, clean it, split it, train the tokenizer.

Examples
    python prepare_data.py                                           # OPUS Books English->French (default)
    python prepare_data.py --dataset iwslt2017 --src_lang en --tgt_lang de
    python prepare_data.py --dataset toy --vocab_size 300            # 1-minute sanity check
"""
import argparse
from pathlib import Path

from transformer_mt.data import load_splits, train_tokenizer, write_tsv
from transformer_mt.utils import save_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="opus_books", choices=["opus_books", "iwslt2017", "toy", "custom"])
    p.add_argument("--src_lang", default="en")
    p.add_argument("--tgt_lang", default="fr")
    p.add_argument("--out_dir", default=None, help="default: data/processed/<dataset>_<src>-<tgt>")
    p.add_argument("--vocab_size", type=int, default=8000, help="size of the joint BPE vocabulary")
    p.add_argument("--max_words", type=int, default=50, help="drop sentences longer than this many words")
    p.add_argument("--max_ratio", type=float, default=2.5, help="drop pairs whose word-count ratio exceeds this")
    p.add_argument("--max_train_samples", type=int, default=0, help="0 = use all; otherwise a random subset (documented)")
    p.add_argument("--valid_frac", type=float, default=0.05, help="only for datasets without predefined splits")
    p.add_argument("--test_frac", type=float, default=0.05, help="only for datasets without predefined splits")
    p.add_argument("--custom_path", default="", help="folder with train/valid/test.tsv when --dataset custom")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"data/processed/{args.dataset}_{args.src_lang}-{args.tgt_lang}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Loading '{args.dataset}' ({args.src_lang} -> {args.tgt_lang}) ...")
    splits, stats = load_splits(args.dataset, args.src_lang, args.tgt_lang, args.seed, args.valid_frac, args.test_frac,
                                args.max_words, args.max_ratio, args.max_train_samples, args.custom_path)

    print("[2/3] Writing splits ...")
    for name, pairs in splits.items():
        write_tsv(pairs, out_dir / f"{name}.tsv")

    print(f"[3/3] Training a joint BPE tokenizer (vocab {args.vocab_size}) on the training split ...")
    sentences = [s for pair in splits["train"] for s in pair]
    train_tokenizer(sentences, str(out_dir / "spm"), args.vocab_size)
    (out_dir / "spm.vocab").unlink(missing_ok=True)
    stats["vocab_size"] = args.vocab_size
    save_json(stats, out_dir / "data_card.json")

    print("\nDone. Data card:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"\nFiles written to {out_dir}/  ->  next:  python train.py --data_dir {out_dir}")


if __name__ == "__main__":
    main()
