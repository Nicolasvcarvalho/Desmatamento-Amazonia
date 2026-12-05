import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.config import CLASS_DEFORESTATION, CLASS_FOREST, IGNORE_INDEX

ERROR_NAMES = ["TN", "TP", "FP", "FN", "ignorado", "sem patch"]
ERROR_CMAP = ListedColormap(["#e8e8e8", "#2ca02c", "#d62728", "#1f77b4", "#555555", "#ffffff"])
REF_CMAP = ListedColormap(["#1b5e20", "#ffcc33", "#555555"])


def error_map(prob, mask, threshold=0.5):
    pred = prob >= threshold
    out = np.zeros(mask.shape, dtype=np.uint8)
    out[(mask == CLASS_DEFORESTATION) & pred] = 1
    out[(mask == CLASS_FOREST) & pred] = 2
    out[(mask == CLASS_DEFORESTATION) & ~pred] = 3
    out[mask == IGNORE_INDEX] = 4
    return out


def near_edge(mask, radius=2):
    def dilate(a):
        t = torch.from_numpy(a.astype("float32"))[:, None]
        return F.max_pool2d(t, 2 * radius + 1, stride=1, padding=radius)[:, 0].numpy() > 0

    return dilate(mask == CLASS_DEFORESTATION) & dilate(mask == CLASS_FOREST) & (mask != IGNORE_INDEX)


def composite(refl, bands, vmax):
    return np.clip(refl[list(bands)].transpose(1, 2, 0) / vmax, 0, 1)


def reference_image(mask):
    return np.where(mask == IGNORE_INDEX, 2, mask)


def plot_patches(refl, mask, probs, indices, titles, path, threshold=0.5):
    columns = ["RGB", "B12-B8-B4", "referência", "predição U-Net", "erros"]
    fig, axes = plt.subplots(len(indices), 5, figsize=(15, 3.1 * len(indices)), squeeze=False)
    for row, (i, title) in enumerate(zip(indices, titles)):
        pred = np.where(mask[i] == IGNORE_INDEX, 2, probs[i] >= threshold)
        axes[row, 0].imshow(composite(refl[i], (2, 1, 0), 0.2))
        axes[row, 1].imshow(composite(refl[i], (5, 3, 2), 0.45))
        axes[row, 2].imshow(reference_image(mask[i]), cmap=REF_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[row, 3].imshow(pred, cmap=REF_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[row, 4].imshow(error_map(probs[i], mask[i], threshold), cmap=ERROR_CMAP, vmin=0, vmax=5,
                            interpolation="nearest")
        for col, ax in enumerate(axes[row]):
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col])
        axes[row, 0].set_ylabel(title, fontsize=9)
    handles = [Patch(color=ERROR_CMAP(k), label=ERROR_NAMES[k]) for k in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.5 / (3.1 * len(indices)), 1, 1))
    fig.savefig(path, dpi=130)
    plt.show()