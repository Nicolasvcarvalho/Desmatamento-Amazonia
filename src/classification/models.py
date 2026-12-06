import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def _bloco(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):

    def __init__(self, in_channels=6, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _bloco(in_channels, 32), _bloco(32, 64), _bloco(64, 128), _bloco(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x))).squeeze(1)


def build_resnet18_6ch(pretrained=False):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    antigo = m.conv1
    novo = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            w = antigo.weight
            novo.weight[:, 0] = w[:, 2]
            novo.weight[:, 1] = w[:, 1]
            novo.weight[:, 2] = w[:, 0]
            media = w.mean(dim=1)
            for c in (3, 4, 5):
                novo.weight[:, c] = media
            novo.weight.mul_(3.0 / 6.0)
    m.conv1 = novo
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 1), nn.Flatten(0))
    return m