"""Batched vocabulary projection for a single truncated-BPTT update.

Only the output linear layer and cross entropy move past graph writes. The
recurrent state and retrieval still advance in stream order. A row sees the
vocabulary size that existed immediately before its own target was registered.
"""

import torch
from torch.nn import functional as F


class Window:
    def __init__(self):
        self.reads = []
        self.outputs = []
        self.targets = []
        self.sizes = []
        self.spelling = {}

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

    def predict(self, hidden, token, size):
        self.outputs.append(hidden)
        self.targets.append(token)
        self.sizes.append(size)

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
