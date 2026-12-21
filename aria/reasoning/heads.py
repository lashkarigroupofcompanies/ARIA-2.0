"""Frozen R3 readers. Small CPU helpers, never overwrite the main model's tensors."""

import hashlib
from functools import lru_cache
from pathlib import Path
import re
import torch
from torch import nn
from torch.nn import functional as F

DIGESTS = {
    "clauses": "0e2276afab009b1fb3929fd25b95a12afc14b7b8cd976ada59b70adb8ee1137e",
    "spans": "44dd6527d5abfb57422de32f8a8a779349064c6830b6c065fd77e98d7ec37e47",
}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequence = nn.GRU(32, 32, batch_first=True)
        self.query = nn.Linear(32, 32, bias=False)
        self.mix = nn.Sequential(nn.Linear(64, 32), nn.Tanh())
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, x, null):
        h, _ = self.sequence(x)
        return x + self.gain * self.mix(torch.cat([h, null.expand_as(h)], -1))


class Core(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.words = nn.Embedding(n, 32)
        self.layers = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(32)
        self.pre = nn.LayerNorm(32)
        self.att = nn.MultiheadAttention(32, 4, batch_first=True)

    def forward(self, x):
        h = self.words(x)
        for layer in self.layers:
            h = layer(h, self.words.weight[0])
        a = self.pre(h)
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
        return self.norm(
            h
            + self.att(
                a, a, a, attn_mask=mask, key_padding_mask=x.eq(0), need_weights=False
            )[0]
        )


class Clause(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = Core(n)
        self.head = nn.Linear(32, 8)

    def forward(self, x):
        scores = self.head(self.encoder(x)[0, -1])
        return [z.softmax(0).max(0) for z in scores.split((4, 2, 2))]


class Span(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.core = Core(n)
        self.begin = nn.Linear(32, 1)
        self.continue_head = nn.Linear(64, 1)
        self.null = nn.Linear(32, 1)

    def forward(self, x):
        h = self.core(x)
        scores = torch.cat([self.null(h[:, -1]), self.begin(h).squeeze(-1)], 1)
        start = int(scores.argmax()) - 1
        if start < 0:
            return None
        more = self.continue_head(torch.cat([h, F.pad(h[:, 1:], (0, 0, 0, 1))], -1))[
            0, :, 0
        ]
        end = start + 1
        while end < len(more) and more[end - 1] > 0:
            end += 1
        return start, end


@lru_cache(maxsize=2)
def load(name):
    p = Path(__file__).with_name("heads") / (name + ".pt")
    if hashlib.sha256(p.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError("R3 reader checksum mismatch")
    saved = torch.load(p, map_location="cpu", weights_only=True)
    ids = {w: i for i, w in enumerate(saved["items"])}
    with torch.random.fork_rng(devices=[]):
        net = (Clause if name == "clauses" else Span)(len(ids))
    net.load_state_dict(saved["weights"])
    return net.eval(), ids


@torch.inference_mode()
def clause(line):
    if not re.fullmatch(r"[A-Za-z0-9 ]+", line):
        return None
    terms = line.split()
    names = [w for w in terms if w[0].isupper()]
    if len(names) != 2 or len(terms) > 12:
        return None
    net, ids = load("clauses")
    tokens = ["name" if w[0].isupper() else w for w in terms] + ["done"]
    if any(w not in ids for w in tokens):
        return None
    scores = net(torch.tensor([[ids[w] for w in tokens]]))
    if min(float(p) for p, _ in scores) < 0.85:
        return None
    r, inv, neg = [int(k) for _, k in scores]
    if r == 3:
        return None
    return names[inv], ("mentor", "coach", "manager")[r], names[1 - inv], bool(neg)


@torch.inference_mode()
def span(line):
    """Only allow a copy when the complete extracted span matches its evidence."""
    match = re.fullmatch(
        r"we (?:now |actually )?(?:store|keep) (.+?)(?: in the east room)?", line, re.I
    )
    if not match:
        return None
    tokens = line.split() + [".", "what", "is", "stored", "?"]
    net, ids = load("spans")
    bounds = net(torch.tensor([[ids.get(t.lower(), 1) for t in tokens]]))
    if bounds:
        copied = " ".join(tokens[slice(*bounds)])
        if copied == match[1]:
            return copied
    return None
