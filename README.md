# Induction Heads in Transformers

[Try the demo](https://zach-kidwell.github.io/InductionHeadsInTransformers/)

I trained a small transformer to predict the next token in random sequences that repeat. If the model sees `12 7 31 12`, can it use the first occurrence of `12` to predict `7`?

## Model

I wrote the causal attention calculation in PyTorch. The model has two attention layers, two heads per layer, 64-dimensional token embeddings and 41,536 trainable parameters. Each head learns a bias for the distance between tokens. The layers use pre-layer normalization and residual connections. There are no feed-forward layers.

Each training example repeats a random block of 8 to 20 tokens from a vocabulary of 64. I used Adam for 2,000 steps with 64 sequences per batch and cross-entropy loss on every next-token prediction. The block length varies between batches.

## Results

I tested 1,024 sequences and scored 15 predictions per block. The model got 1.55% right on the first block and 99.49% when it repeated. With an unrelated second block, it got 1.68% right.

I disabled each head and tested the same sequences again. I also tried putting seven random tokens between the two copies.

| Head disabled | Accuracy without a gap | Accuracy with a 7-token gap |
| --- | ---: | ---: |
| None | 99.49% | 60.29% |
| Layer 1, head 1 | 94.39% | 54.56% |
| Layer 1, head 2 | 74.85% | 2.53% |
| Layer 2, head 1 | 88.14% | 66.26% |
| Layer 2, head 2 | 97.77% | 27.95% |
| Both layer 2 heads | 1.53% | 1.54% |

In the example above, an induction head would look from the second `12` back to the `7` that followed the first one. On repeats without a gap, the two heads in layer 2 put 94.59% and 95.80% of their attention on that position on average.

Disabling both brought accuracy down to about the same as guessing (1 in 64). With the gap, disabling just the first head in layer 2 actually improved accuracy. The copies were 23 tokens apart, farther than anything the model saw during training.

## Run it

I used Python 3.12. From the project folder, install the dependencies and run the saved model.

    python -m pip install -r requirements.txt
    python evaluate.py
    python -m unittest
    jupyter notebook induction_heads.ipynb

Run `python train.py` to train from scratch. It saves weights every 500 steps and replaces `checkpoints/model.pt` at the end. Run `python evaluate.py` again to update `results.csv`. The notebook shows the attention heatmaps.

The demo shows 64 saved examples with distinct tokens in the first block so the pattern is easy to follow. Run `python export_demo.py` to regenerate them.
