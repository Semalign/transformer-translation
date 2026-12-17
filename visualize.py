"""STEP 4 - Create the figures for the report / presentation.

Produces in results/
    loss_curve.png                       training vs validation loss (same chart)
    decoder_self_attention.png           shows the causal mask blocking future target tokens
    cross_attention.png                  shows which source tokens the decoder looks at
    cross_attention_all_heads.png        bonus: every head of that layer side by side
    attention_example.json               the sentence used for the heatmaps
"""
import argparse
import json
import random
from pathlib import Path

import torch

from transformer_mt.data import read_pairs
from transformer_mt.inference import beam_search, collect_attention, greedy_decode
from transformer_mt.plotting import plot_all_heads, plot_attention_heatmap, plot_loss_curves
from transformer_mt.utils import get_device, load_model, save_json


def choose_example(pairs, tok, seed, lo=6, hi=12):
    """First (shuffled) test pair whose source has between lo and hi tokens: small enough to label every cell."""
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    for src, ref in pairs:
        if lo <= len(tok.encode(src)) <= hi and len(tok.encode(ref)) <= hi + 4:
            return src, ref
    return pairs[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--layer", type=int, default=-1, help="decoder layer to plot (-1 = last)")
    p.add_argument("--head", type=int, default=0, help="attention head to plot")
    p.add_argument("--sentence", default=None, help="translate and plot this sentence instead of a test example")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--beam_size", type=int, default=1)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    model, tok, ckpt = load_model(args.ckpt_dir, device)

    # 1) loss curves ----------------------------------------------------------------------------------------
    history_path = out / "history.json"
    if history_path.exists():
        plot_loss_curves(json.loads(history_path.read_text()), str(out / "loss_curve.png"))
        print("saved", out / "loss_curve.png")
    else:
        print(f"(skipping loss curve: {history_path} not found - run train.py first)")

    # 2) attention heatmaps -----------------------------------------------------------------------------------
    if args.sentence:
        src_text, ref_text = args.sentence, ""
    else:
        src_text, ref_text = choose_example(read_pairs(Path(args.ckpt_dir) / "test.tsv"), tok, args.seed)
    src_ids = tok.encode(src_text)[: model.cfg.max_len - 1] + [tok.eos_id]
    src = torch.tensor([src_ids], device=device)
    gen = beam_search(model, src, tok, args.beam_size) if args.beam_size > 1 else greedy_decode(model, src, tok)[0]
    tgt_in, tgt_out = [tok.bos_id] + gen, gen + [tok.eos_id]

    layer = args.layer % model.cfg.n_layers
    maps = collect_attention(model, src_ids, tgt_in, device)
    src_labels, in_labels, out_labels = tok.pieces(src_ids), tok.pieces(tgt_in), tok.pieces(tgt_out)
    where = f"decoder layer {layer + 1}/{model.cfg.n_layers}, head {args.head}"

    plot_attention_heatmap(
        maps["decoder_self"][layer][args.head], in_labels, in_labels,
        "Masked decoder self-attention", "Key: earlier target tokens that can be attended to",
        "Query: target token at this position", str(out / "decoder_self_attention.png"),
        mask_future=True, subtitle=f"{where} - the causal mask blocks every future token")
    plot_attention_heatmap(
        maps["cross"][layer][args.head], src_labels, out_labels,
        "Encoder-decoder cross-attention", "Source tokens (encoder output)",
        "Target token being generated", str(out / "cross_attention.png"),
        subtitle=f"{where} - which source tokens the decoder reads")
    plot_all_heads(
        maps["cross"][layer], src_labels, out_labels, f"Cross-attention, all heads (decoder layer {layer + 1})",
        "Source tokens", "Target token being generated", str(out / "cross_attention_all_heads.png"))

    save_json({"source": src_text, "reference": ref_text, "model_translation": tok.decode(gen),
               "decoder_layer": layer + 1, "head": args.head}, out / "attention_example.json")
    print(f"Source     : {src_text}\nTranslation: {tok.decode(gen)}\nFigures saved in {out}/")


if __name__ == "__main__":
    main()
