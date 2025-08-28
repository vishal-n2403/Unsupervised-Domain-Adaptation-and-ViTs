import torch
import torch.nn as nn

class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None

class GRL(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha
    def forward(self, x):
        return GradientReversalFn.apply(x, self.alpha)

class DANNHead(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.grl = GRL()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 2)
        )
    def forward(self, feat, alpha=1.0):
        self.grl.alpha = alpha
        return self.net(self.grl(feat))
