import json
from pathlib import Path

import numpy as np

from src.config import BANDS, IGNORE_INDEX


def fit_normalizer(refl, mask, cobertura_treino):
    sel = cobertura_treino & (mask != IGNORE_INDEX)
    media = [float(refl[i][sel].mean(dtype=np.float64)) for i in range(refl.shape[0])]
    desvio = [float(refl[i][sel].std(dtype=np.float64)) for i in range(refl.shape[0])]
    return {"bands": list(BANDS), "mean": media, "std": desvio, "n_pixels": int(sel.sum())}


def apply_normalizer(refl, norm):
    media = np.asarray(norm["mean"], dtype="float32")[:, None, None]
    desvio = np.asarray(norm["std"], dtype="float32")[:, None, None]
    return (refl - media) / desvio


def save_normalizer(norm, caminho, extra=None):
    Path(caminho).write_text(json.dumps({**norm, **(extra or {})}, indent=2, ensure_ascii=False))


def load_normalizer(caminho):
    return json.loads(Path(caminho).read_text())