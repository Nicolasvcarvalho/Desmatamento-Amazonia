"""Laço de treino e validação dos classificadores de patches."""
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.classification.metrics import evaluate
from src.config import RANDOM_SEED

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def train_one_epoch(model, loader, criterion, optimizer, device="cpu"):
    """Uma época de treino. Interrompe se a perda não for finita. Retorna a perda média."""
    model.train()
    soma, n = 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Perda não finita (NaN/inf) durante o treino.")
        loss.backward()
        optimizer.step()
        soma += loss.item() * len(y)
        n += len(y)
    return soma / n


def fit(model, loaders, run_dir, *, epochs, lr=1e-3, weight_decay=0.0,
        criterion=None, device="cpu", seed=RANDOM_SEED, config=None, verbose=True, scheduler_fn=None):
    """Treina, valida a cada época e grava histórico e checkpoints em run_dir.

    Melhor checkpoint = menor perda de validação (mais estável que o F1 com 38 patches).
    Arquivos: history.csv (a cada época), last.pt, best.pt, metrics_val.json (melhor época).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    criterion = criterion or nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = scheduler_fn(optimizer) if scheduler_fn else None
    model.to(device)

    hparams = {"epochs": epochs, "lr": lr, "weight_decay": weight_decay,
               "optimizer": "Adam", "loss": type(criterion).__name__,
               "threads": torch.get_num_threads(), **(config or {})}
    historico, melhor_loss, melhor = [], float("inf"), None
    t_total = time.time()

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        if scheduler is not None:
            scheduler.step()
        mv, _, _ = evaluate(model, loaders["val"], criterion, device)
        linha = {"epoch": ep, "train_loss": tr_loss, "val_loss": mv["loss"],
                 "val_acc": mv["accuracy"], "val_precision": mv["precision"],
                 "val_recall": mv["recall"], "val_f1": mv["f1"],
                 "val_ap": mv["average_precision"],
                 "tp": mv["tp"], "fp": mv["fp"], "fn": mv["fn"], "tn": mv["tn"],
                 "seconds": time.time() - t0}
        historico.append(linha)

        ckpt = {"state_dict": model.state_dict(), "epoch": ep, "seed": seed,
                "hparams": hparams, "val_metrics": mv, "git_hash": git_hash(),
                "torch": torch.__version__}
        torch.save(ckpt, run_dir / "last.pt")
        if mv["loss"] < melhor_loss:
            melhor_loss, melhor = mv["loss"], {"best_epoch": ep, **mv}
            torch.save(ckpt, run_dir / "best.pt")
        pd.DataFrame(historico).to_csv(run_dir / "history.csv", index=False)

        if verbose:
            print(f"ep {ep:3d} | train {tr_loss:.4f} | val {mv['loss']:.4f} | "
                  f"acc {mv['accuracy']:.3f} f1 {mv['f1']:.3f} ap {mv['average_precision']:.3f} "
                  f"| {linha['seconds']:.1f}s")

    melhor["total_seconds"] = time.time() - t_total
    melhor["hparams"] = hparams
    (run_dir / "metrics_val.json").write_text(json.dumps(melhor, indent=2, ensure_ascii=False))
    return pd.DataFrame(historico)