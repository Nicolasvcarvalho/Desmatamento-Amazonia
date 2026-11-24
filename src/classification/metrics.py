"""Métricas de classificação binária de patches e função de avaliação."""
import numpy as np
import torch


def confusion_counts(y_true, y_pred):
    """Contagens TP, FP, FN, TN (positivo = classe 1)."""
    t = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((t == 1) & (p == 1)).sum()),
        "fp": int(((t == 0) & (p == 1)).sum()),
        "fn": int(((t == 1) & (p == 0)).sum()),
        "tn": int(((t == 0) & (p == 0)).sum()),
    }


def _div(a, b):
    return float(a / b) if b > 0 else 0.0


def classification_metrics(y_true, y_prob, threshold=0.5):
    """Accuracy, precision, recall, F1 e contagens. Predição positiva se prob >= limiar."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    c = confusion_counts(y_true, y_pred)
    precision = _div(c["tp"], c["tp"] + c["fp"])
    recall = _div(c["tp"], c["tp"] + c["fn"])
    return {
        **c,
        "accuracy": _div(c["tp"] + c["tn"], sum(c.values())),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
        "threshold": threshold,
    }


def average_precision(y_true, y_score):
    """Área sob a curva Precision-Recall (AP, soma por degraus; equivale ao sklearn)."""
    t = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    n_pos = t.sum()
    if n_pos == 0:
        return 0.0
    ordem = np.argsort(-s, kind="stable")
    t, s = t[ordem], s[ordem]
    tp = np.cumsum(t)
    fp = np.cumsum(1 - t)
    # um ponto por score distinto (trata empates)
    idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, fp = tp[idx], fp[idx]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_ant = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_ant) * precision))


@torch.no_grad()
def evaluate(model, loader, criterion=None, device="cpu", threshold=0.5):
    """Avalia o modelo em um DataLoader (sem gradiente, modo eval).

    Retorna (metricas, y_true, y_prob). `metricas` inclui 'loss' (se houver criterion),
    as métricas do limiar dado e 'average_precision'.
    """
    model.eval()
    soma_loss, n = 0.0, 0
    ys, probs = [], []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        logits = model(x)
        if criterion is not None:
            soma_loss += criterion(logits, y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        probs.append(torch.sigmoid(logits).cpu().numpy())
    y_true, y_prob = np.concatenate(ys), np.concatenate(probs)
    m = classification_metrics(y_true, y_prob, threshold)
    m["average_precision"] = average_precision(y_true, y_prob)
    if criterion is not None:
        m["loss"] = soma_loss / n
    return m, y_true, y_prob