import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import BANDS, RANDOM_SEED
from src.dataset.normalization import load_normalizer
from src.dataset.patches import load_patches


class PatchDataset(Dataset):

    def __init__(self, patches_dir, split, normalizer_path, return_mask=False, transform=None):
        X, M, y, meta = load_patches(patches_dir, split, mmap=False)
        norm = load_normalizer(normalizer_path)
        assert norm["bands"] == list(BANDS), "ordem das bandas difere do normalizador"

        offset, quant = norm["boa_add_offset"], norm["boa_quantification"]
        mean = np.asarray(norm["mean"], dtype=np.float32)[None, :, None, None]
        std = np.asarray(norm["std"], dtype=np.float32)[None, :, None, None]

        refl = np.maximum((X.astype(np.float32) + offset) / quant, 0.0)
        self.X = torch.from_numpy((refl - mean) / std)
        del refl
        self.M = torch.from_numpy(np.array(M))
        self.y = torch.from_numpy(y.astype(np.float32))
        self.meta = meta
        self.split = split
        self.return_mask = return_mask
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, y = self.X[i], self.y[i]
        if self.return_mask:
            m = self.M[i]
            if self.transform is not None:
                x, m = self.transform(x, m)
            return x, y, m
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def make_loaders(patches_dir, normalizer_path, batch_size=32, splits=("train", "val"),
                 return_mask=False, num_workers=0, seed=RANDOM_SEED):
    loaders = {}
    for s in splits:
        ds = PatchDataset(patches_dir, s, normalizer_path, return_mask=return_mask)
        gerador = torch.Generator().manual_seed(seed) if s == "train" else None
        loaders[s] = DataLoader(ds, batch_size=batch_size, shuffle=(s == "train"),
                                generator=gerador, num_workers=num_workers)
    return loaders


def pos_weight_from(y):
    n_pos = float(y.sum())
    return torch.tensor((len(y) - n_pos) / n_pos)