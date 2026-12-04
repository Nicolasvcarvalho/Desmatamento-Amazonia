import torch

from src.config import RANDOM_SEED


def dihedral(t, k, flip):
    t = torch.rot90(t, k, dims=(-2, -1))
    return torch.flip(t, dims=(-1,)) if flip else t


class RandomDihedral:
    def __init__(self, seed=RANDOM_SEED):
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, x, m=None):
        k = int(torch.randint(4, (1,), generator=self.generator))
        flip = bool(torch.randint(2, (1,), generator=self.generator))
        if m is None:
            return dihedral(x, k, flip)
        return dihedral(x, k, flip), dihedral(m, k, flip)