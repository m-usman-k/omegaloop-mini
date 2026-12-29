# omegaloop-mini

A small PyTorch version of the two main ideas in Baidu's [OmegaLoop paper](https://arxiv.org/abs/2612.35519). When I made the video about it there was no official code or weights, so I wrote the parts I wanted to test myself.

A looped model sends the text through the same middle layers several times. The paper does two things with that:

1. It trains with a mix of depths, so the model gives good answers after one loop and after four.
2. It runs the loops side by side in one batch, so extra loops cost almost no time.

## Training with mixed depths

Two copies of a tiny character model, trained on 498,553 characters of Python source code. One always loops four times. The other splits every batch 28/16/12/8 over one to four loops. Both get 38,400 passes through the core. The numbers are the error on code it has not seen, so lower is better.

| Loops | Always 4 | Mixed |
|---|---|---|
| 1 | 2.611 | 2.185 |
| 2 | 2.457 | 2.171 |
| 3 | 2.409 | 2.177 |
| 4 | 2.400 | 2.187 |

The mixed model takes twice as many training steps for the same number of passes, because most of its batch is shallow. That helps it here too, so not all of the gap comes from the mixing. "The same compute" in the video means these passes through the core. With the first and last block counted too, the mixed model did about 20% more work.

## Running the loops side by side

An 11-layer stack on the CPU, median of 50 runs, one text at a time.

| Loops | One after another | Side by side |
|---|---|---|
| 1 | 6.46 ms | 6.62 ms |
| 2 | 12.60 ms | 5.78 ms |
| 3 | 17.80 ms | 7.07 ms |
| 4 | 22.81 ms | 7.88 ms |

With 16 texts at a time the gain at four loops drops from 2.9x to 2.1x. This part only measures speed. The weights are random and the attention is replaced by a simple gate.

## Run it

```
pip install -r requirements.txt
python train.py      # about a minute on 8 CPU threads
python latency.py
```

The training text is your own Python standard library, so another Python version gives slightly different numbers. I used Python 3.13.

This is a toy, not a copy of Baidu's model.
