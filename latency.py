"""Time one step of an 11-layer stack (1 prelude, 8 core, 2 coda) on the CPU.

sequential:   run the core k times, one after the other
side by side: put the k passes in one batch and run the core once

This only measures speed. The weights are random and the attention is replaced
by a simple gate, because one new token at a time is all that is timed here.
"""
import json
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm

DIM = 512


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = RMSNorm(DIM)
        self.qkv = nn.Linear(DIM, DIM * 3, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)
        self.n2 = RMSNorm(DIM)
        self.w1 = nn.Linear(DIM, DIM * 2, bias=False)
        self.w2 = nn.Linear(DIM * 2, DIM, bias=False)

    def forward(self, x):
        q, _, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        x = x + self.out(v * torch.sigmoid(q))
        return x + self.w2(F.silu(self.w1(self.n2(x))))


def timed(fn, *args):
    t0 = time.perf_counter()
    fn(*args)
    return (time.perf_counter() - t0) * 1000


@torch.no_grad()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    prelude, norm = Layer(), RMSNorm(DIM)
    core = nn.Sequential(*[Layer() for _ in range(8)])
    coda = nn.Sequential(*[Layer() for _ in range(2)])

    def sequential(x, shifts, k):
        s = prelude(x)
        for _ in range(k):
            s = s + core(norm(s))
        return coda(s)

    def side_by_side(x, shifts, k):
        s = prelude(x)
        r = core(torch.cat([norm(s + shifts[j]) for j in range(k)]))
        return coda(s + r.view(k, *x.shape).sum(0))

    results = {}
    print("batch  loops  sequential  side by side")
    for batch in (1, 16):
        x = torch.randn(batch, 1, DIM)
        shifts = [torch.randn(batch, 1, DIM) for _ in range(4)]
        for k in (1, 2, 3, 4):
            for _ in range(10):  # warm up
                sequential(x, shifts, k)
                side_by_side(x, shifts, k)
            pairs = [(timed(sequential, x, shifts, k), timed(side_by_side, x, shifts, k))
                     for _ in range(50)]
            a, b = (round(median(t), 2) for t in zip(*pairs))
            results[f"batch {batch}, {k} loops"] = {"sequential_ms": a, "side_by_side_ms": b}
            print(f"{batch:5}  {k:5}  {a:7.2f} ms  {b:9.2f} ms")
    Path("results").mkdir(exist_ok=True)
    Path("results/latency.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
