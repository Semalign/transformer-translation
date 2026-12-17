"""Score the trained model on the held-out test set (BLEU and chrF, via sacreBLEU).

Example
    python evaluate.py                       # greedy decoding, whole test set
    python evaluate.py --beam_size 4 --max_samples 500
"""
import argparse
from pathlib import Path

import sacrebleu

from transformer_mt.data import read_pairs
from transformer_mt.inference import translate
from transformer_mt.utils import get_device, load_model, save_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--beam_size", type=int, default=1, help="1 = greedy (fast); 4 is usually ~1 BLEU better but slower")
    p.add_argument("--max_samples", type=int, default=0, help="0 = whole test set")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    model, tok, ckpt = load_model(args.ckpt_dir, device)
    pairs = read_pairs(Path(args.ckpt_dir) / "test.tsv")
    if args.max_samples:
        pairs = pairs[: args.max_samples]

    hyps = translate(model, tok, [s for s, _ in pairs], device, args.beam_size, batch_size=args.batch_size)
    refs = [r for _, r in pairs]
    bleu, chrf = sacrebleu.corpus_bleu(hyps, [refs]), sacrebleu.corpus_chrf(hyps, [refs])

    metrics = {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2), "num_test_sentences": len(pairs),
               "decoding": "greedy" if args.beam_size <= 1 else f"beam={args.beam_size}",
               "best_epoch": ckpt["epoch"], "best_val_loss": round(ckpt["val_loss"], 4),
               "parameters": model.num_parameters(), "bleu_signature": str(bleu)}
    save_json(metrics, Path(args.results_dir) / "metrics.json")
    print(f"BLEU {metrics['bleu']} | chrF {metrics['chrf']} on {len(pairs)} test sentences ({metrics['decoding']})")
    print(f"Saved to {args.results_dir}/metrics.json")


if __name__ == "__main__":
    main()
