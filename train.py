"""STEP 2 - Train the Transformer.

Example
    python train.py --data_dir data/processed/opus_books_en-fr --epochs 15
Outputs
    checkpoints/best.pt, tokenizer.model, test.tsv, run_info.json   (self-contained, ready for translate.py)
    results/history.json                                            (loss per epoch, used by visualize.py)
"""
import argparse
import shutil
from pathlib import Path

from transformer_mt.config import ModelConfig
from transformer_mt.data import Tokenizer, TranslationDataset, make_loader, read_pairs
from transformer_mt.model import Transformer
from transformer_mt.trainer import Trainer
from transformer_mt.utils import get_device, save_json, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True, help="folder created by prepare_data.py")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--results_dir", default="results")
    # model
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--post_ln", action="store_true", help="use the original post-LayerNorm layout")
    p.add_argument("--no_tie_weights", action="store_true")
    # data / optimisation
    p.add_argument("--max_tokens", type=int, default=100, help="drop training pairs longer than this many tokens")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr_factor", type=float, default=1.0, help="multiplier of the Noam learning-rate schedule")
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision on GPU")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = Path(args.data_dir)
    tok = Tokenizer(data_dir / "spm.model")

    print("Tokenising data ...")
    datasets = {s: TranslationDataset(read_pairs(data_dir / f"{s}.tsv"), tok, args.max_tokens) for s in ("train", "valid")}
    print({k: len(v) for k, v in datasets.items()}, "pairs kept (<= max_tokens)")
    train_loader = make_loader(datasets["train"], args.batch_size, True, tok.pad_id, args.num_workers)
    val_loader = make_loader(datasets["valid"], args.batch_size, False, tok.pad_id, args.num_workers)

    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_heads=args.n_heads, d_ff=args.d_ff,
                      n_layers=args.n_layers, dropout=args.dropout, pre_norm=not args.post_ln,
                      tie_weights=not args.no_tie_weights, max_len=max(128, args.max_tokens + 8))
    model = Transformer(cfg).to(device)

    trainer = Trainer(model, train_loader, val_loader, device, args.ckpt_dir, args.results_dir,
                      str(data_dir / "spm.model"), args.lr_factor, args.warmup, args.label_smoothing,
                      amp=not args.no_amp, patience=args.patience)
    trainer.fit(args.epochs)

    # make the checkpoint folder self-contained: held-out test set + information about the run
    ckpt_dir = Path(args.ckpt_dir)
    shutil.copy(data_dir / "test.tsv", ckpt_dir / "test.tsv")
    card = data_dir / "data_card.json"
    if card.exists():
        shutil.copy(card, Path(args.results_dir) / "data_card.json")
        shutil.copy(card, ckpt_dir / "data_card.json")
    save_json({"model_config": cfg.to_dict(), "train_args": vars(args)}, ckpt_dir / "run_info.json")
    print(f"\nTraining finished. Best model saved in {ckpt_dir}/best.pt")
    print("Next:  python evaluate.py && python visualize.py && python translate.py --examples 3")


if __name__ == "__main__":
    main()
