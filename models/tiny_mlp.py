import torch.nn as nn


class TinyMLP(nn.Module):
    """小型多层神经网络：1 个隐藏层基线。"""

    def __init__(self, hidden_size=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x)

