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
