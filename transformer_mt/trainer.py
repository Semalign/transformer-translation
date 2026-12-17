"""Training loop: Noam learning-rate schedule, label smoothing, mixed precision, early stopping."""
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from .model import Transformer
from .utils import save_checkpoint, save_json


def noam_schedule(d_model: int, warmup: int, factor: float = 1.0):
    """lr(step) = factor * d_model^-0.5 * min(step^-0.5, step * warmup^-1.5): linear warm-up, then 1/sqrt decay."""

    def fn(step: int) -> float:
        step = max(step, 1)
        return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)

    return fn


class Trainer:
    def __init__(self, model: Transformer, train_loader, val_loader, device, ckpt_dir: str, results_dir: str,
                 tokenizer_path: str, lr_factor: float = 1.0, warmup: int = 2000, label_smoothing: float = 0.1,
                 grad_clip: float = 1.0, amp: bool = True, patience: int = 5):
        self.model, self.device = model, device
        self.train_loader, self.val_loader = train_loader, val_loader
        self.pad_id = model.cfg.pad_id
        self.ckpt_dir, self.results_dir, self.tokenizer_path = Path(ckpt_dir), Path(results_dir), tokenizer_path
        self.grad_clip, self.patience = grad_clip, patience
        self.amp = amp and device.type == "cuda"

        # base lr = 1.0 because the Noam lambda already returns the real learning rate
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        self.scheduler = LambdaLR(self.optimizer, noam_schedule(model.cfg.d_model, warmup, lr_factor))
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_id, label_smoothing=label_smoothing)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)

    def _run_epoch(self, loader, train: bool, desc: str) -> float:
        """Returns the average per-token cross-entropy (plain NLL, so train and validation are comparable)."""
        self.model.train(train)
        total_nll, total_tokens = 0.0, 0
        for src, tgt_in, tgt_out in tqdm(loader, desc=desc, leave=False):
            src, tgt_in, tgt_out = src.to(self.device), tgt_in.to(self.device), tgt_out.to(self.device)
            with torch.set_grad_enabled(train):
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    logits = self.model(src, tgt_in)
                flat_logits, flat_labels = logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1)
                if train:
                    loss = self.criterion(flat_logits, flat_labels)  # smoothed loss is what we optimise
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
            with torch.no_grad():
                total_nll += F.cross_entropy(flat_logits.detach(), flat_labels, ignore_index=self.pad_id,
                                             reduction="sum").item()
                total_tokens += (flat_labels != self.pad_id).sum().item()
        return total_nll / max(total_tokens, 1)

    def fit(self, epochs: int) -> List[Dict]:
        history, best_val, bad_epochs = [], float("inf"), 0
        print(f"Model parameters: {self.model.num_parameters():,} | device: {self.device} | mixed precision: {self.amp}")
        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = self._run_epoch(self.train_loader, True, f"epoch {epoch} train")
            val_loss = self._run_epoch(self.val_loader, False, f"epoch {epoch} valid")
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "val_perplexity": float(torch.exp(torch.tensor(val_loss))),
                            "lr": self.scheduler.get_last_lr()[0], "seconds": round(time.time() - start, 1)})
            save_json(history, self.results_dir / "history.json")

            improved = val_loss < best_val
            if improved:
                best_val, bad_epochs = val_loss, 0
                save_checkpoint(self.ckpt_dir, self.model, epoch, val_loss, self.tokenizer_path)
            else:
                bad_epochs += 1
            print(f"epoch {epoch:02d} | train {train_loss:.3f} | val {val_loss:.3f} | ppl {history[-1]['val_perplexity']:.1f}"
                  f" | {history[-1]['seconds']}s {'  <- saved best' if improved else ''}")
            if bad_epochs >= self.patience:
                print(f"Early stopping: no validation improvement for {self.patience} epochs.")
                break
        return history
