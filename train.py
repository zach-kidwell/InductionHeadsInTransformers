import random
from pathlib import Path

import torch
from torch.nn import functional as F

from model import Transformer, VOCAB


def make_batch(batch_size, length):
    block = torch.randint(VOCAB, (batch_size, length))
    return torch.cat([block, block], dim=1)


def train():
    torch.manual_seed(42)
    random.seed(42)
    torch.set_num_threads(4)
    model = Transformer()
    Path("checkpoints").mkdir(exist_ok=True)

    # positional biases start at zero and need larger steps than the projections
    weights = [p for name, p in model.named_parameters() if not name.endswith("position")]
    optimizer = torch.optim.Adam([
        {"params": weights, "lr": 0.003},
        {"params": [layer.position for layer in model.layers], "lr": 0.04}
    ])

    for step in range(1, 2001):
        length = random.randint(8, 20)
        tokens = make_batch(64, length)
        logits, _ = model(tokens[:, :-1])
        targets = tokens[:, 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            correct = logits.argmax(-1) == targets
            accuracy = correct[:, length:].float().mean()
            print(f"Step {step}: loss {loss.item():.3f}, repeat accuracy {accuracy:.1%}")

        if step % 500 == 0:
            torch.save(model.state_dict(), f"checkpoints/step_{step}.pt")

    torch.save(model.state_dict(), "checkpoints/model.pt")


if __name__ == "__main__":
    train()
