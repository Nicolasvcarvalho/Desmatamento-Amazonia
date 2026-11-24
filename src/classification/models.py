"""Modelos de classificação de patches."""
import torch.nn as nn


def _bloco(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Baseline: 4 blocos Conv-BN-ReLU-MaxPool (6->32->64->128->256), GAP, Dropout, Linear.

    Entrada (B, 6, 128, 128); saída (B,) com um logit por patch.
    """

    def __init__(self, in_channels=6, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _bloco(in_channels, 32), _bloco(32, 64), _bloco(64, 128), _bloco(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x))).squeeze(1)