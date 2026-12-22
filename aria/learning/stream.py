"""Windowed graph scoring with strictly ordered edge visibility."""

import math

import torch
from torch.nn import functional as F

from .rank import _kernel, ranked_paths
from .scan import scan
from .window import Window


class StreamWindow(Window):
    def __init__(self):
        super().__init__()
        self.pending = []

    def queue(self, word, source, target, size):
        self.pending.append((word, source, []))
        self.targets.append(target or 0)
        self.sizes.append(size)

    def observe(self, memory, source, target, relation=None):
        # A newly registered target flushes the pending predictions first.
        # In that case its edge can be applied immediately.
        if self.pending:
            self.pending[-1][2].append((source, target, relation))
        elif relation is None:
            memory.observe(source, target)
        else:
            memory.link(source, target, relation)

    @torch.no_grad()
    def paths_in_order(self, model, words, hidden, initial, anchors):
        contexts = words + torch.cat((initial[None], hidden[:-1]))
        queries = model.blocks[0].query(contexts)
        weight = model.words.weight[:model.last_id + 1]
        # Bound the transient score slab to about 16 MiB for float32. No
        # vocabulary truncation. Each token still selects its own two hops.
        tile = max(1, (4 << 20) // len(weight))
        paths = []
        insert = _kernel()
        for start in range(0, len(queries), tile):
            scores = F.linear(queries[start:start+tile], weight).cpu().numpy()
            for j, score in enumerate(scores, start):
                _, source, events = self.pending[j]
                if source and source not in anchors:
                    anchors = (*anchors, source)
                if insert is None:
                    paths.append(model.retrieve(anchors, None, _scores=score))
                else:
                    paths.append(ranked_paths(model.memory, anchors, score, insert))
                # Apply this transition only AFTER its own prediction. Later
                # rows see it, including repeated targets and negation links.
                for src, dst, kind in events:
                    if kind is None:
                        model.memory.observe(src, dst)
                    else:
                        model.memory.link(src, dst, kind)
        return paths, anchors

    def finish(self, model, states):
        if not self.pending:
            return states
        hidden, anchors, history = states or ([], (), ())
        inputs = torch.stack([item[0] for item in self.pending])
        past = torch.stack(history) if history else inputs.new_empty((0, 32))
        initial = hidden[0] if hidden else inputs.new_zeros(32)
        words, recurrent = scan(model, inputs, past, initial)
        paths, anchors = self.paths_in_order(model, words, recurrent, initial, anchors)
        self.pending.clear()

        # Exactly one null row per token. Padding is masked before softmax
        # and does not contribute to the loss or the embedding gradient.
        length = max(map(len, paths)) + 1
        ids, signs, sizes = [], [], []
        for row in paths:
            sizes.append(len(row) + 1)
            ids.append(0)
            signs.append(1)
            for nodes, relations in row:
                ids.append(nodes[-1])
                signs.append(-1 if "inhibits" in relations else 1)
            pad = length - len(row) - 1
            ids.extend([0] * pad)
            signs.extend([1] * pad)
        evidence = self.lookup(model.words.weight, ids)
        if -1 in signs:
            evidence = evidence * words.new_tensor(signs)[:, None]
        evidence = evidence.reshape(len(paths), length, 32)
        mask = None
        if min(sizes) != length:
            limits = torch.tensor(sizes, device=words.device)
            mask = torch.arange(length, device=words.device) >= limits[:, None]
        block = model.blocks[0]
        scores = torch.bmm(evidence, block.query(recurrent).unsqueeze(-1)).squeeze(-1)
        scores = scores / math.sqrt(32)
        if mask is not None:
            scores = scores.masked_fill(mask, -torch.inf)
        read = torch.bmm(scores.softmax(-1).unsqueeze(1), evidence).squeeze(1)
        out = words + block.gain * block.mix(torch.cat((recurrent, read), dim=-1))
        last = [recurrent[-1]]
        for i in range(1, len(model.blocks)):
            block = model.blocks[i]
            device = block.gain.device
            prev = hidden[i][None] if hidden else None
            evidence = evidence.to(device)
            mask = mask.to(device) if mask is not None else None
            out, h = block.forward_window(out.to(device), prev, evidence, mask)
            last.append(h)
        self.outputs.extend(out.to(inputs.device).unbind(0))
        return last, anchors, (*history, *recurrent.unbind(0))
