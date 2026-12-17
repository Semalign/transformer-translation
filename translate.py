"""STEP 3 - Translate with a trained model (it imports the SAME Transformer class as train.py).

Examples
    python translate.py --text "The old man walked slowly along the river."
    python translate.py --input_file my_sentences.txt
    python translate.py --examples 3            # 3 held-out test examples: source | reference | model translation
"""
import argparse
import json
import random
from pathlib import Path

from transformer_mt.data import read_pairs
from transformer_mt.inference import translate
from transformer_mt.utils import get_device, load_model


def pick_examples(pairs, n, seed, min_words=6, max_words=20):
    """Pick n held-out pairs of moderate length (so they read well on a slide). Deterministic for a given seed."""
    pool = [pr for pr in pairs if min_words <= len(pr[0].split()) <= max_words and len(pr[1].split()) <= max_words + 5]
    return random.Random(seed).sample(pool or pairs, min(n, len(pool or pairs)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--text", nargs="*", help="one or more sentences to translate")
    p.add_argument("--input_file", help="text file with one source sentence per line")
    p.add_argument("--examples", type=int, default=0, help="show N held-out test examples with their references")
    p.add_argument("--beam_size", type=int, default=4, help="1 = greedy search")
    p.add_argument("--max_len", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save", default="results/examples.md", help="where to write the examples table")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    model, tok, _ = load_model(args.ckpt_dir, device)
    langs = json.loads((Path(args.ckpt_dir) / "data_card.json").read_text()) if (Path(args.ckpt_dir) / "data_card.json").exists() else {}
    src_lang, tgt_lang = langs.get("src_lang", "src").upper(), langs.get("tgt_lang", "tgt").upper()

    sentences = list(args.text or [])
    if args.input_file:
        sentences += [l.strip() for l in Path(args.input_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if sentences:
        for s, t in zip(sentences, translate(model, tok, sentences, device, args.beam_size, args.max_len)):
            print(f"{src_lang}: {s}\n{tgt_lang}: {t}\n")

    if args.examples:
        pairs = pick_examples(read_pairs(Path(args.ckpt_dir) / "test.tsv"), args.examples, args.seed)
        hyps = translate(model, tok, [s for s, _ in pairs], device, args.beam_size, args.max_len)
        lines = [f"# Held-out test examples ({src_lang} -> {tgt_lang})\n",
                 f"Decoding: {'greedy' if args.beam_size <= 1 else f'beam search (beam={args.beam_size})'}\n"]
        for i, ((src, ref), hyp) in enumerate(zip(pairs, hyps), 1):
            lines += [f"## Example {i}", f"- **Source ({src_lang}):** {src}", f"- **Reference ({tgt_lang}):** {ref}",
                      f"- **Model translation:** {hyp}\n"]
            print(f"--- Example {i} ---\nSource    : {src}\nReference : {ref}\nModel     : {hyp}\n")
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text("\n".join(lines), encoding="utf-8")
        print(f"Saved to {args.save}")

    if not sentences and not args.examples:
        p.print_help()


if __name__ == "__main__":
    main()
