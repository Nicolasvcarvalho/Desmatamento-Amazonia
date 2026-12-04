import torch

from src.config import CLASS_DEFORESTATION, IGNORE_INDEX


def pixel_counts(logits, mask, threshold=0.5):
    pred = torch.sigmoid(logits.squeeze(1)) >= threshold
    valid = mask != IGNORE_INDEX
    target = mask == CLASS_DEFORESTATION
    return {
        "tp": int((pred & target & valid).sum()),
        "fp": int((pred & ~target & valid).sum()),
        "fn": int((~pred & target & valid).sum()),
        "tn": int((~pred & ~target & valid).sum()),
    }


def _div(a, b):
    return float(a / b) if b > 0 else 0.0


def metrics_from_counts(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {
        **c,
        "iou": _div(tp, tp + fp + fn),
        "dice": _div(2 * tp, 2 * tp + fp + fn),
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
    }


@torch.no_grad()
def evaluate(model, loader, criterion=None, device="cpu", threshold=0.5):
    model.eval()
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    soma_loss, n = 0.0, 0
    for x, _, m in loader:
        x, m = x.to(device), m.to(device)
        logits = model(x)
        if criterion is not None:
            soma_loss += criterion(logits, m).item() * len(x)
        n += len(x)
        for k, v in pixel_counts(logits, m, threshold).items():
            total[k] += v
    out = metrics_from_counts(total)
    if criterion is not None:
        out["loss"] = soma_loss / n
    return out