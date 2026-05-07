import torch
import torch.nn as nn


class PolynomialRegression3(nn.Module):
    """三次多项式：t_c = w3 * u^3 + w2 * u^2 + w1 * u + b"""

    def __init__(self):
        super().__init__()
        self.w3 = nn.Parameter(torch.randn(1) * 0.01)
        self.w2 = nn.Parameter(torch.randn(1) * 0.01)
        self.w1 = nn.Parameter(torch.randn(1) * 0.01)
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.w3 * x.pow(3) + self.w2 * x.pow(2) + self.w1 * x + self.b

