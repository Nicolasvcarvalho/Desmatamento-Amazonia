"""Divisão geográfica da área piloto por faixas de linhas, com zona de separação (Fase 3.3)."""
import pandas as pd
import numpy as np

from src.config import PATCH_SIZE, MIN_VALID_FRACTION, POSITIVE_PATCH_THRESHOLD
from src.dataset.preprocessing import grade_patches

# Índices de linha da grade 128x128 (norte -> sul). Faixas inclusivas.
SPLIT_ROWS = {
    "train": [(0, 1), (6, 11), (17, 18)],
    "val": [(3, 4)],
    "test": [(13, 15)],
}
BUFFER_ROWS = [2, 5, 12, 16]  # nunca usadas
STRIDE = {"train": PATCH_SIZE // 2, "val": PATCH_SIZE, "test": PATCH_SIZE}


def build_patch_index(mask, patch_size=PATCH_SIZE):
    """Tabela de patches (split, row_px, col_px, frac_valid, frac_deforestation, label).

    Um patch só entra se estiver inteiro dentro de uma faixa do seu conjunto e tiver
    fração de pixels válidos >= MIN_VALID_FRACTION. Rótulo 1 se >= 5% dos válidos.
    """
    registros = []
    for split, faixas in SPLIT_ROWS.items():
        passo = STRIDE[split]
        fv, fd = grade_patches(mask, patch_size, passo)
        for r0, r1 in faixas:
            y_ini, y_fim = r0 * patch_size, (r1 + 1) * patch_size
            for i in range(fv.shape[0]):
                y = i * passo
                if y < y_ini or y + patch_size > y_fim:
                    continue
                for j in range(fv.shape[1]):
                    if fv[i, j] < MIN_VALID_FRACTION:
                        continue
                    registros.append({
                        "split": split, "row_px": y, "col_px": j * passo,
                        "frac_valid": round(float(fv[i, j]), 4),
                        "frac_deforestation": round(float(fd[i, j]), 4),
                        "label": int(fd[i, j] >= POSITIVE_PATCH_THRESHOLD),
                    })
    return pd.DataFrame(registros)

def coverage_mask(indice, split, shape, patch_size=PATCH_SIZE):
    """Máscara booleana dos pixels cobertos por pelo menos um patch do conjunto."""
    cobertura = np.zeros(shape, dtype=bool)
    for y, x in indice.loc[indice.split == split, ["row_px", "col_px"]].itertuples(index=False):
        cobertura[y:y + patch_size, x:x + patch_size] = True
    return cobertura