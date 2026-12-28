import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, bias=False)
        self.n2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, dim * 2, bias=False)
        self.w2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x, mask):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False, is_causal=True)
        x = x + a
        return x + self.w2(F.silu(self.w1(self.n2(x))))


class LoopedLM(nn.Module):
    """One prelude block, two core blocks that are reused k times, one coda block."""

    def __init__(self, vocab, dim=96, heads=4, core_layers=2, seq_len=48):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.prelude = Block(dim, heads)
        self.core_norm = RMSNorm(dim)
        self.core = nn.ModuleList([Block(dim, heads) for _ in range(core_layers)])
        self.coda = Block(dim, heads)
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids, k):
        steps = ids.shape[1]
        mask = torch.triu(torch.full((steps, steps), float("-inf")), diagonal=1)
        s = self.prelude(self.emb(ids) + self.pos(torch.arange(steps)), mask)
        for _ in range(k):
            h = self.core_norm(s)
            for block in self.core:
                h = block(h, mask)
            s = s + h  # cross-loop residual, equation 3 in the paper
        return self.head(self.out_norm(self.coda(s, mask)))
