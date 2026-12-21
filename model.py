import math

import torch
from torch import nn

VOCAB = 64
WIDTH = 64
HEADS = 2
MAX_LENGTH = 48


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.position = nn.Parameter(torch.zeros(HEADS, MAX_LENGTH))

        positions = torch.arange(MAX_LENGTH)
        distance = positions[:, None] - positions[None, :]
        self.register_buffer("distance", distance, persistent=False)

    def forward(self, x, disable=None):
        batch, length, _ = x.shape
        size = WIDTH // HEADS
        q, k, v = self.qkv(x).view(batch, length, 3, HEADS, size).permute(2, 0, 3, 1, 4)

        # each head learns a bias for how far back a token is
        distance = self.distance[:length, :length]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(size)
        scores = scores + self.position[:, distance.clamp(min=0)]
        scores = scores.masked_fill(distance < 0, -torch.inf)
        weights = scores.softmax(dim=-1)

        values = weights @ v
        if disable is not None:
            # remove the head before mixing its output with the other head
            values[:, disable] = 0

        values = values.transpose(1, 2).reshape(batch, length, WIDTH)
        return self.output(values), weights


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(2)])
        self.layers = nn.ModuleList([Attention() for _ in range(2)])
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, tokens, ablate=None):
        x = self.embedding(tokens)
        attention = []
        for i, layer in enumerate(self.layers):
            disable = ablate[1] if ablate and ablate[0] == i else None
            change, weights = layer(self.norms[i](x), disable)
            x = x + change
            attention.append(weights)
        return self.readout(self.norm(x)), attention


def load_model(path="checkpoints/model.pt"):
    model = Transformer()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
