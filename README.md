# Induction Heads in Transformers

[Try the demo](https://zach-kidwell.github.io/InductionHeadsInTransformers/) | [Open the notebook](induction_heads.ipynb)

I trained a small transformer to predict the next token in random sequences that repeat. If the model sees `12 7 31 12`, can it use the first occurrence of `12` to predict `7`?

## Model

I wrote the causal attention calculation in PyTorch. The model has two attention layers, two heads per layer, 64-dimensional token embeddings and 41,536 trainable parameters. Each head learns a bias for the distance between tokens. The layers use pre-layer normalization and residual connections. There are no feed-forward layers.

Each training example repeats a random block of 8 to 20 tokens from a vocabulary of 64. I used Adam for 2,000 steps with 64 sequences per batch and cross-entropy loss on every next-token prediction. The block length varies between batches.

## Results

I tested 1,024 new sequences with 16 tokens per block. I scored the 15 predictions within each block, excluding the transition between blocks. Accuracy was **1.55% on the first copy and 99.49% on the second**. When I replaced the second copy with unrelated tokens, accuracy was 1.68%.

An induction head looks at the token that followed an earlier match. In the example above, that's the attention from the second `12` to `7`. I measured the average attention weight on that position, then zeroed each head's output before the output projection and ran the same inputs again.

| Head | Attention to earlier successor | Accuracy with head disabled |
| --- | ---: | ---: |
| Layer 1, head 1 | 0.15% | 94.39% |
| Layer 1, head 2 | 1.56% | 74.85% |
| Layer 2, head 1 | 94.59% | 88.14% |
| Layer 2, head 2 | 95.80% | 97.77% |

Both second-layer heads showed the induction pattern. Disabling both dropped accuracy to **1.53%**, close to random guessing (1.56%). Each head could still do much of the work when the other was disabled.

The model was sensitive to distance. Inserting seven random tokens between copies put them 23 positions apart, outside the training range. Accuracy fell to 60.29%. These results are from one training run on synthetic sequences.

[Attention maps](docs/attention.png) | [Ablation plot](docs/ablation.png) | [Raw results](results.csv)

## Run it

I used Python 3.12. From the project folder, install the dependencies and run the saved model.

    python -m pip install -r requirements.txt
    python evaluate.py
    python -m unittest
    jupyter notebook induction_heads.ipynb

Run `python train.py` to train from scratch. It saves weights every 500 steps and replaces `checkpoints/model.pt` at the end. Run `python evaluate.py` again to update the results and plots.

The demo shows 64 saved examples with distinct tokens in the first block so the pattern is easy to follow. Run `python export_demo.py` to regenerate them.
