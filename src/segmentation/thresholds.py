import numpy as np
import pandas as pd
import torch

from src.config import CLASS_DEFORESTATION, IGNORE_INDEX
from src.segmentation.metrics import metrics_from_counts


@torch.no_grad()
def pixel_probs(model, loader, device="cpu"):
    model.eval()
    probs, targets = [], []
    for x, _, m in loader:
        p = torch.sigmoid(model(x.to(device)).squeeze(1)).cpu()
        valid = m != IGNORE_INDEX
        probs.append(p[valid].numpy())
        targets.append((m[valid] == CLASS_DEFORESTATION).numpy())
    return np.concatenate(probs), np.concatenate(targets)


def threshold_sweep(probs, targets, thresholds):
    t = np.asarray(targets).astype(bool)
    rows = []
    for th in thresholds:
        pred = np.asarray(probs) >= th
        counts = {"tp": int((pred & t).sum()), "fp": int((pred & ~t).sum()),
                  "fn": int((~pred & t).sum()), "tn": int((~pred & ~t).sum())}
        rows.append({"limiar": float(th), **metrics_from_counts(counts)})
    return pd.DataFrame(rows)