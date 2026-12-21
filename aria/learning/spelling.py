"""Shared surface-form model for UTF-8 words. 256 delimits a word."""
import torch
from torch import nn
from torch.nn import functional as F


class Spelling(nn.Module):
    def __init__(self):
        super().__init__()
        self.bytes = nn.Embedding(257, 32)
        self.sequence = nn.GRU(32, 32)
        self.output = nn.Linear(32, 257)

    def ids(self, word):
        return torch.tensor(list(word.encode("utf-8")), device=self.bytes.weight.device)

    def encode(self, word):
        _, state = self.sequence(self.bytes(self.ids(word))[:, None])
        return state[0, 0]

    def encode_many(self, words):
        """Independent UTF-8 sequences, one GRU call per group of normal words."""
        # Do not pad a whole window up to a single very long URL or identifier.
        data = {w: w.encode("utf-8") for w in words}
        normal = [w for w, b in data.items() if 0 < len(b) <= 64]
        if len(normal) < 2:
            return {w: self.encode(w) for w in data}
        lengths = [len(data[w]) for w in normal]
        width = max(lengths)
        device = self.bytes.weight.device
        ids = torch.tensor(
            [list(data[w].ljust(width, b"\0")) for w in normal],
            dtype=torch.long, device=device,
        )
        # The GRU is unidirectional. Select the last real output, before padding.
        outputs, _ = self.sequence(self.bytes(ids.T))
        rows = torch.tensor(lengths, device=device) - 1
        states = outputs[rows, torch.arange(len(normal), device=device)]
        result = dict(zip(normal, states.unbind(0)))
        for w in data:
            if w not in result:
                result[w] = self.encode(w)
        return result

    def loss(self, word, context):
        data = self.ids(word)
        boundary = data.new_tensor([256])
        inputs = self.bytes(torch.cat((boundary, data)))[:, None]
        states, _ = self.sequence(inputs, context.reshape(1, 1, 32))
        return F.cross_entropy(self.output(states[:, 0]), torch.cat((data, boundary)))

    def generate(self, context, limit=128):
        state = context.reshape(1, 1, 32)
        token = 256
        data = bytearray()
        for _ in range(limit+1):
            output, state = self.sequence(self.bytes.weight[token].reshape(1, 1, 32), state)
            token = int(self.output(output[0, 0]).argmax())
            if token == 256:
                try:
                    word = data.decode("utf-8")
                except UnicodeDecodeError:
                    return None
                return word if word and word.isprintable() and not any(c.isspace() for c in word) else None
            data.append(token)
        return None
