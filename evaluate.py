import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import HEADS, VOCAB, load_model


def dataset(count=1024, length=16, gap=0, seed=123):
    rng = torch.Generator().manual_seed(seed)
    first = torch.randint(VOCAB, (count, length), generator=rng)
    middle = torch.randint(VOCAB, (count, gap), generator=rng)
    other = torch.randint(VOCAB, (count, length), generator=rng)
    repeated = torch.cat([first, middle, first], dim=1)
    control = torch.cat([first, middle, other], dim=1)
    return repeated, control


@torch.no_grad()
def evaluate(model, length=16, gap=0, seed=123):
    repeated, control = dataset(length=length, gap=gap, seed=seed)
    start = length + gap
    # at the second A in A B ... A, look for attention to the first B
    query = torch.arange(start, start + length - 1)
    key = torch.arange(1, length)
    logits, patterns = model(repeated[:, :-1])
    random_logits, random_patterns = model(control[:, :-1])

    def accuracy(output, tokens, positions):
        correct = output[:, positions].argmax(-1) == tokens[:, positions + 1]
        return correct.float().mean().item()

    base = accuracy(logits, repeated, query)
    first = accuracy(logits, repeated, torch.arange(length - 1))
    unrelated = accuracy(random_logits, control, query)
    rows = []
    for layer, weights in enumerate(patterns):
        for head in range(HEADS):
            disabled, _ = model(repeated[:, :-1], ablate=(layer, head))
            score = accuracy(disabled, repeated, query)
            rows.append({
                "head": f"L{layer + 1}H{head + 1}",
                "previous": weights[:, head, query, query - 1].mean().item(),
                "induction": weights[:, head, query, key].mean().item(),
                "control": random_patterns[layer][:, head, query, key].mean().item(),
                "ablated": score,
                "drop_pp": 100 * (base - score)
            })
    disabled, _ = model(repeated[:, :-1], ablate=(1, [0, 1]))
    both = accuracy(disabled, repeated, query)
    return first, base, unrelated, both, rows


def heatmap(patterns, tokens):
    labels = [str(int(t)) for t in tokens]
    fig, axes = plt.subplots(2, HEADS, figsize=(7, 6), layout="constrained")
    for layer, weights in enumerate(patterns):
        for head in range(HEADS):
            ax = axes[layer, head]
            matrix = weights[0, head].detach().cpu().numpy()
            ticks = np.arange(len(labels))
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Greys", interpolation="nearest")
            ax.set_xticks(ticks, labels, fontsize=8, rotation=90)
            ax.set_yticks(ticks, labels, fontsize=8)
            ax.set_title(f"Layer {layer + 1}, head {head + 1}")
            ax.axhline(len(labels) / 2 - 0.5, color="grey", lw=0.7)
    fig.supxlabel("Token attended to")
    fig.supylabel("Current token")
    fig.colorbar(image, ax=axes, shrink=0.65, label="Attention weight")
    return fig


def print_results(first, repeat, unrelated, both, rows):
    print(f"First block: {first:.2%}   Repeat: {repeat:.2%}   Unrelated: {unrelated:.2%}")
    print("Head    Induction    Control    Accuracy without head")
    for row in rows:
        print(f"{row['head']}    {row['induction']:9.2%}   {row['control']:8.2%}   {row['ablated']:22.2%}")
    print(f"Both layer 2 heads disabled: {both:.2%}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = load_model()
    with open("results.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Gap in tokens", "Head disabled", "Accuracy", "Induction score", "Control score"])
        for gap in [0, 7]:
            first, base, unrelated, both, rows = evaluate(model, gap=gap)
            print(f"\nGap of {gap} tokens")
            print_results(first, base, unrelated, both, rows)
            writer.writerow([gap, "None", f"{base:.2%}", "", ""])
            for row in rows:
                writer.writerow([gap, row["head"], f"{row['ablated']:.2%}",
                                 f"{row['induction']:.2%}", f"{row['control']:.2%}"])
            writer.writerow([gap, "Both layer 2 heads", f"{both:.2%}", "", ""])
