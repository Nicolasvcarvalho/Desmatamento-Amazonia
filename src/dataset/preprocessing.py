import numpy as np

from src.config import IGNORE_INDEX, CLASS_DEFORESTATION


def to_reflectance(dn, offset, quant):
    """DN L2A (baseline >= 04.00) -> reflectância; valores negativos viram 0."""
    refl = (dn.astype("float32") + offset) / quant
    return np.maximum(refl, 0.0)


def grade_patches(mask, patch_size, passo):
    """Fração de pixels válidos e de desmatamento (entre válidos) de cada janela.

    Retorna duas matrizes (linhas x colunas da grade) para janelas patch_size x patch_size
    com o passo dado. A janela (i, j) começa no pixel (i * passo, j * passo).
    """
    valido = (mask != IGNORE_INDEX).astype("int32")
    desm = (mask == CLASS_DEFORESTATION).astype("int32")
    sat = lambda a: np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sv, sd = sat(valido), sat(desm)
    h, w = mask.shape
    r = np.arange(0, h - patch_size + 1, passo)[:, None]
    c = np.arange(0, w - patch_size + 1, passo)[None, :]
    soma = lambda s: s[r + patch_size, c + patch_size] - s[r, c + patch_size] \
        - s[r + patch_size, c] + s[r, c]
    nv, nd = soma(sv), soma(sd)
    frac_valido = nv / (patch_size ** 2)
    frac_desm = np.divide(nd, nv, out=np.zeros(nv.shape), where=nv > 0)
    return frac_valido, frac_desm