import json
import time
from pathlib import Path

import pandas as pd
import torch

from src.classification.train import git_hash
from src.config import RANDOM_SEED
from src.segmentation.metrics import evaluate


def train_one_epoch(model, loader, criterion, optimizer, device="cpu"):
    model.train()
    soma, n = 0.0, 0
    for x, _, m in loader:
        x, m = x.to(device), m.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), m)
        if not torch.isfinite(loss):
            raise FloatingPointError("Perda não finita (NaN/inf) durante o treino.")
        loss.backward()
        optimizer.step()
        soma += loss.item() * len(x)
        n += len(x)
    return soma / n


def fit(model, loaders, run_dir, *, epochs, criterion, lr=1e-3, weight_decay=0.0,
        device="cpu", seed=RANDOM_SEED, config=None, verbose=True, scheduler_fn=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = scheduler_fn(optimizer) if scheduler_fn else None
    hparams = {"epochs": epochs, "lr": lr, "weight_decay": weight_decay,
               "optimizer": "Adam", "batch_size": loaders["train"].batch_size,
               **(config or {})}
    rows, melhor = [], float("inf")
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        if scheduler is not None:
            scheduler.step()
        v = evaluate(model, loaders["val"], criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": v["loss"],
               "val_iou": v["iou"], "val_dice": v["dice"],
               "val_precision": v["precision"], "val_recall": v["recall"],
               "tp": v["tp"], "fp": v["fp"], "fn": v["fn"], "tn": v["tn"],
               "seconds": time.perf_counter() - t0}
        rows.append(row)
        pd.DataFrame(rows).to_csv(run_dir / "history.csv", index=False)
        ckpt = {"state_dict": model.state_dict(), "epoch": epoch, "seed": seed,
                "hparams": hparams, "val_metrics": v, "git_hash": git_hash(),
                "torch": torch.__version__}
        torch.save(ckpt, run_dir / "last.pt")
        if v["loss"] < melhor:
            melhor = v["loss"]
            torch.save(ckpt, run_dir / "best.pt")
            (run_dir / "metrics_val.json").write_text(json.dumps({"epoch": epoch, **v}, indent=2))
        if verbose:
            print(f"ep {epoch:02d} | train {train_loss:.4f} | val {v['loss']:.4f} | "
                  f"IoU {v['iou']:.4f} | Dice {v['dice']:.4f} | "
                  f"P {v['precision']:.3f} R {v['recall']:.3f} | {row['seconds']:.0f}s")
    return pd.DataFrame(rows)