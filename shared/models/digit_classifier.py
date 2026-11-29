"""The unchanged architecture used by the existing state dictionary."""
import torch
from torch import nn


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x)


def load_model(path, device="cpu"):
    model = DigitClassifier()
    # weights_only was introduced after the Windows target's PyTorch 2.0.1.
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()
