"""WaveNet with an optional, strictly autoregressive attention readout."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class GatedBlock(nn.Module):
    def __init__(self, width, dilation, last=False):
        super().__init__()
        self.dilation = dilation
        # Concatenate the two taps of a causal width-2 dilated convolution.
        self.taps = nn.Linear(2 * width, 2 * width)
        self.last = last
        self.project = nn.Linear(width, width if last else 2 * width)

    def forward(self, x):
        past = F.pad(x, (0, 0, self.dilation, 0))[:, :x.size(1)]
        a, b = self.taps(torch.cat([past, x], dim=-1)).chunk(2, -1)
        out = self.project(a.tanh() * b.sigmoid())
        if self.last:
            return x, out
        res, skip = out.chunk(2, -1)
        return x + res, skip


class CausalAttention(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, h):
        q, k, v = self.qkv(h).chunk(3, -1)
        scores = q @ k.transpose(1, 2) / math.sqrt(h.size(-1))
        n = h.size(1)
        weights = scores.masked_fill(self.future[:n, :n], -math.inf).softmax(-1)
        return self.out(weights @ v)


class WaveNet(nn.Module):
    def __init__(self, attention=False, width=32, layers=6, context=256):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(256, width)
        self.blocks = nn.ModuleList(GatedBlock(width, 2**i, last=i == layers - 1) for i in range(layers))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                  nn.Linear(width, 256))
        # Initialized last to keep shared weights identical for paired seeds.
        self.attention = CausalAttention(width, context) if attention else None

    def forward(self, tokens, *, bypass=False):
        if tokens.ndim != 2 or not 0 < tokens.size(1) <= self.context:
            raise ValueError("Expected [batch, time] with 1 <= time <= context")
        x = self.embed(tokens)
        skips = []
        for block in self.blocks:
            x, skip = block(x)
            skips.append(skip)
        h = sum(skips) / math.sqrt(len(skips))
        if self.attention is not None and not bypass:
            h = h + self.attention(h)
        return self.head(h)
