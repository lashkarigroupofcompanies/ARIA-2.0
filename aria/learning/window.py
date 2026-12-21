"""Batched vocabulary projection for a single truncated-BPTT update.

The first recurrent layer and retrieval advance in stream order. Later layers
consume the corresponding evidence rows as a unidirectional sequence. A row sees the
vocabulary size that existed immediately before its own target was registered.
"""

import torch
from torch.nn import functional as F


class Window:
    defer_tail = True

    def __init__(self):
        self.tail_evidence = []
        self.reads = []
        self.outputs = []
        self.targets = []
        self.sizes = []
        self.spelling = {}
        self.inputs = {}

    def lookup(self, weight, indices):
        # Separate small leaves avoid one full embedding gradient per read.
        # Once the projection gradient is ready we sum every read back into it.
        # A scalar source is already known on the host. Slice its row without
        # launching index_select or sending a one-element index to the GPU.
        if len(indices) == 1:
            rows = weight.detach().narrow(0, indices[0], 1)
        else:
            ix = torch.as_tensor(indices, device=weight.device, dtype=torch.long)
            rows = weight.detach().index_select(0, ix)
        rows.requires_grad_(True)
        self.reads.append((tuple(indices), rows))
        return rows

    def prime_inputs(self, model, words):
        """Fuse the known source embeddings and xyz projections for this update.

        These rows and coordinates are constant until the next optimizer step.
        Lookups never register future vocabulary or alter the evidence graph.
        """
        registry = model.memory.frequency
        ids, spellings = [], []
        for word in words:
            idx = registry.lookup(word)
            if idx is not None:
                ids.append(idx)
                spellings.append(self.spelling[word])
        if len(ids) < 2:
            return
        rows = self.lookup(model.words.weight, ids)
        position = rows.new_tensor([registry.position(i) for i in ids])
        encoded = torch.stack(spellings)
        if model.width != 32:
            encoded = F.pad(encoded, (0, model.width - 32))
        values = rows + encoded + model.xyz(position)
        self.inputs.update(zip(ids, values.unbind(0)))

    def predict(self, hidden, token, size):
        self.outputs.append(hidden)
        self.targets.append(token)
        self.sizes.append(size)

    def flush_tail(self, blocks, states):
        """Finish pending predictions before an update or spelling loss."""
        count = len(self.tail_evidence)
        if not count:
            return
        hidden = states[0]
        pending = self.outputs[-count:]
        if count == 1 and not pending[0].is_cuda:
            # A short segment (often a new word) needs no padding or packing.
            word = pending[0]
            evidence = self.tail_evidence[0]
            for i in range(1, len(blocks)):
                block = blocks[i]
                word = word.to(block.gain.device)
                state = hidden[i] if i < len(hidden) else torch.zeros_like(word)
                word, state, _ = block(word, state, evidence.to(word.device))
                if i < len(hidden):
                    hidden[i] = state
                else:
                    hidden.append(state)
            self.outputs[-1] = word.to(pending[0].device)
        else:
            words = torch.stack(pending)
            lengths = [x.size(0) for x in self.tail_evidence]
            padded = min(lengths) != max(lengths)
            if padded:
                evidence = torch.nn.utils.rnn.pad_sequence(
                    self.tail_evidence, batch_first=True
                )
            else:
                evidence = torch.stack(self.tail_evidence)
            for i in range(1, len(blocks)):
                block = blocks[i]
                device = block.gain.device
                words = words.to(device)
                evidence = evidence.to(device)
                mask = None
                if padded:
                    size = torch.tensor(lengths, device=device)
                    mask = torch.arange(evidence.size(1), device=device) >= size[:, None]
                initial = hidden[i][None] if i < len(hidden) else None
                words, last = block.forward_window(words, initial, evidence, mask)
                if i < len(hidden):
                    hidden[i] = last
                else:
                    hidden.append(last)
            self.outputs[-count:] = words.to(pending[0].device).unbind(0)
        self.tail_evidence.clear()

    def objective(self, weight, extra):
        parts = [x for x in extra if x is not None]
        if self.outputs:
            n = self.sizes[-1]
            logits = F.linear(torch.stack(self.outputs), weight[:n])
            if self.sizes[0] != n:
                size = torch.tensor(self.sizes, device=logits.device)
                logits.masked_fill_(
                    torch.arange(n, device=logits.device)[None, :] >= size[:, None],
                    -torch.inf,
                )
            target = torch.tensor(self.targets, device=logits.device, dtype=torch.long)
            parts.append(F.cross_entropy(logits, target, reduction="sum"))
        # An initial OOV spelling example is one update slot; a later OOV is
        # part of the same slot as its next-token loss.
        return torch.stack(parts).sum()

    @torch.no_grad()
    def merge(self, weight):
        entries = [(ix, w.grad) for ix, w in self.reads if w.grad is not None]
        if not entries:
            return
        if weight.grad is None:
            weight.grad = torch.zeros_like(weight)
        ix, grads = zip(*entries)
        ids = torch.tensor([i for group in ix for i in group], device=weight.device, dtype=torch.long)
        weight.grad.index_add_(0, ids, torch.cat(grads))
