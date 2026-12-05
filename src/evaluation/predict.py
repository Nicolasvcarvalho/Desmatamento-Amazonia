import pandas as pd
import torch

from src.config import CLASS_DEFORESTATION, IGNORE_INDEX


def load_model(model, checkpoint_path, device="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["epoch"]


@torch.no_grad()
def predict_probs(model, loader, device="cpu"):
    model.eval()
    probs = torch.cat([torch.sigmoid(model(batch[0].to(device))).cpu() for batch in loader]).numpy()
    return probs[:, 0] if probs.ndim == 4 else probs


def pixel_counts_per_patch(probs, mask, threshold=0.5):
    valid = mask != IGNORE_INDEX
    true = mask == CLASS_DEFORESTATION
    pred = probs >= threshold
    axes = (1, 2)
    return pd.DataFrame({
        "tp": (pred & true & valid).sum(axis=axes),
        "fp": (pred & ~true & valid).sum(axis=axes),
        "fn": (~pred & true & valid).sum(axis=axes),
        "tn": (~pred & ~true & valid).sum(axis=axes),
    })