import json
from pathlib import Path

import torch

from model import VOCAB, load_model


@torch.no_grad()
def export():
    torch.manual_seed(90)
    model = load_model()
    # distinct tokens make it easy to see which token should follow
    blocks = torch.stack([torch.randperm(VOCAB)[:8] for _ in range(64)])
    prompts = torch.cat([blocks, blocks[:, :3]], dim=1)
    examples = [{"tokens": block.tolist()} for block in blocks]

    for name, heads in [("full", None), ("L1H1", (0, 0)), ("L1H2", (0, 1)),
                        ("L2H1", (1, 0)), ("L2H2", (1, 1)), ("both", (1, [0, 1]))]:
        logits, _ = model(prompts, ablate=heads)
        probabilities = logits[:, -1].softmax(-1)
        for example, probs in zip(examples, probabilities):
            target = example["tokens"][3]
            example[name] = [probs.argmax().item(), round(100 * probs[target].item(), 2)]

    Path("docs/examples.json").write_text(json.dumps(examples, indent=2))


if __name__ == "__main__":
    export()
