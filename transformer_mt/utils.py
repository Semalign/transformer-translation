"""Small helpers shared by the scripts: seeding, device, saving and loading checkpoints."""
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig
from .data.tokenizer import Tokenizer
from .model import Transformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_checkpoint(ckpt_dir: Path, model: Transformer, epoch: int, val_loss: float, tokenizer_path: str) -> None:
    """Writes best.pt (weights + model config) and a copy of the tokenizer, so the folder is self-contained."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "epoch": epoch, "val_loss": val_loss},
               ckpt_dir / "best.pt")
    target = ckpt_dir / "tokenizer.model"
    if Path(tokenizer_path).resolve() != target.resolve():
        shutil.copy(tokenizer_path, target)


def load_model(ckpt_dir: str, device: torch.device):
    """Rebuild the model from a checkpoint folder. Used by translate.py, evaluate.py and visualize.py."""
    ckpt_dir = Path(ckpt_dir)
    if not (ckpt_dir / "best.pt").exists():
        raise FileNotFoundError(f"No trained model found in '{ckpt_dir}/'. Run train.py first "
                                "(see README, section 4) or copy a trained checkpoint folder there.")
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model = Transformer(ModelConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, Tokenizer(ckpt_dir / "tokenizer.model"), ckpt


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
