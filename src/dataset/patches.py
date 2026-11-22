"""Extração e leitura de patches"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PATCH_SIZE


def extract_patches(img, mask, meta, patch_size=PATCH_SIZE):
    """Recorta (bandas, P, P) da imagem e (P, P) da máscara para cada linha de `meta`."""
    n = len(meta)
    X = np.empty((n, img.shape[0], patch_size, patch_size), dtype=img.dtype)
    M = np.empty((n, patch_size, patch_size), dtype=mask.dtype)
    for k, (y, x) in enumerate(meta[["row_px", "col_px"]].itertuples(index=False)):
        X[k] = img[:, y:y + patch_size, x:x + patch_size]
        M[k] = mask[y:y + patch_size, x:x + patch_size]
    return X, M


def save_patches(pasta, split, X, M, y, meta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    np.save(pasta / f"{split}_X.npy", X)
    np.save(pasta / f"{split}_mask.npy", M)
    np.save(pasta / f"{split}_y.npy", y)
    meta.to_csv(pasta / f"{split}_meta.csv", index=False)


def load_patches(pasta, split, mmap=True):
    """Retorna (X, M, y, meta). Com mmap=True os arrays grandes não vão inteiros para a RAM."""
    pasta = Path(pasta)
    modo = "r" if mmap else None
    return (np.load(pasta / f"{split}_X.npy", mmap_mode=modo),
            np.load(pasta / f"{split}_mask.npy", mmap_mode=modo),
            np.load(pasta / f"{split}_y.npy"),
            pd.read_csv(pasta / f"{split}_meta.csv"))