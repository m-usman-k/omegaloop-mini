"""Train the same small looped model in two ways and test it at every depth.

fixed:  every sequence goes through the core 4 times (150 steps)
mixed:  each batch of 64 is split 28/16/12/8 over depths 1 to 4 (300 steps)

Both see 38,400 core passes in total. The text is source code from the Python
standard library, so the exact numbers depend a little on your Python version.
"""
import collections
import dataclasses
import difflib
import hashlib
import heapq
import inspect
import json
import pathlib
import shutil
import textwrap
import time
import urllib.parse

import torch
import torch.nn.functional as F

from model import LoopedLM

MODULES = (collections, dataclasses, difflib, hashlib, heapq, inspect, json,
           pathlib, shutil, textwrap, urllib.parse)
SEQ_LEN = 48
BATCH = 64
DEPTHS = (1, 2, 3, 4)
SPLIT = {1: 28, 2: 16, 3: 12, 4: 8}


def load_text():
    text = "\n".join(inspect.getsource(m) for m in MODULES)
    index = {c: i for i, c in enumerate(sorted(set(text)))}
    ids = torch.tensor([index[c] for c in text])
    cut = int(len(ids) * 0.9)
    return ids[:cut], ids[cut:], len(index)


def sample(data, n, gen):
    starts = torch.randint(0, len(data) - SEQ_LEN - 1, (n,), generator=gen)
    x = torch.stack([data[i:i + SEQ_LEN] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + SEQ_LEN] for i in starts])
    return x, y


def loss_at(model, x, y, k):
    return F.cross_entropy(model(x, k).flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, y = sample(data, 128, torch.Generator().manual_seed(999))
    return {k: round(loss_at(model, x, y, k).item(), 4) for k in DEPTHS}


def train(data, vocab, steps, mixed):
    torch.manual_seed(11)
    gen = torch.Generator().manual_seed(42)
    model = LoopedLM(vocab, seq_len=SEQ_LEN)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    for _ in range(steps):
        x, y = sample(data, BATCH, gen)
        if mixed:
            loss, start = 0.0, 0
            for k, n in SPLIT.items():
                part = slice(start, start + n)
                loss = loss + loss_at(model, x[part], y[part], k) * (n / BATCH)
                start += n
        else:
            loss = loss_at(model, x, y, 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def main():
    torch.set_num_threads(8)
    train_ids, test_ids, vocab = load_text()
    print(f"{len(train_ids) + len(test_ids):,} characters, {vocab} different ones")

    results = {}
    for name, steps, mixed in (("fixed", 150, False), ("mixed", 300, True)):
        t0 = time.perf_counter()
        results[name] = evaluate(train(train_ids, vocab, steps, mixed), test_ids)
        print(f"{name} trained in {time.perf_counter() - t0:.0f} s")

    print("\ndepth   fixed    mixed")
    for k in DEPTHS:
        print(f"{k:5}  {results['fixed'][k]:.4f}  {results['mixed'][k]:.4f}")
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/training.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
