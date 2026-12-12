"""Compare two equivalent score-masking expressions with a precomputed mask."""
import torch
from torch import nn


class MaskedFill(nn.Module):
    def __init__(self, length: int = 2048):
        super().__init__()
        self.register_buffer("mask", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, scores):
        return scores.masked_fill(self.mask, -torch.inf)


class Where(MaskedFill):
    def forward(self, scores):
        return torch.where(self.mask, -torch.inf, scores)
