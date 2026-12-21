"""Causal residual attention + weakly supervised fact objectives."""

import torch
from torch import nn
from torch.nn import functional as F

from .language import RELATIONS


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.MultiheadAttention(32, 4, batch_first=True)
        # A zero output projection keeps the entire legacy decoder unchanged at handoff.
        nn.init.zeros_(self.context.out_proj.weight)
        self.relation = nn.Embedding(len(RELATIONS), 32)
        self.predicate = nn.Linear(64, len(RELATIONS))
        self.polarity = nn.Linear(96, 1)
        self.transition = nn.GRUCell(32, 32)
        self.value = nn.Linear(32, 32)

    def attend(self, word, past):
        # Same 32-channel interface as ARIA's history_gain, including after widening.
        # Share the view so PyTorch fuses key and value projection.
        history = past[None]
        residual, _ = self.context(
            word[:32][None, None, :], history, history, need_weights=False
        )
        extra = residual[0, 0]
        if word.numel() != 32:
            extra = F.pad(extra, (0, word.numel() - 32))
        return word + extra

    def project(self, subject, path):
        state = subject
        for rel in path:
            state = self.transition(self.relation.weight[RELATIONS.index(rel)], state)
        return self.value(state)

    def objective(self, subject, path, value, negatives, negative=False):
        prediction = self.project(subject, path)
        if len(path) == 1:
            rel = RELATIONS.index(path[0])
            pair = torch.cat([subject, value])
            relation_loss = F.cross_entropy(
                self.predicate(pair), pair.new_tensor(rel, dtype=torch.long)
            )
            sign = self.polarity(torch.cat([pair, self.relation.weight[rel]])).squeeze()
            sign_loss = F.binary_cross_entropy_with_logits(
                sign, sign.new_tensor(float(not negative))
            )
            loss = relation_loss + sign_loss
        else:
            loss = subject.new_zeros(())
        # Never train a negated example as the desired missing value.
        scores = F.cosine_similarity(
            prediction.unsqueeze(0), torch.stack([value, *negatives]), dim=-1
        )
        if negative:
            loss = loss + F.relu(scores[0])
        else:
            loss = loss + 1 - scores[0]
            if negatives:
                loss = loss + F.cross_entropy(
                    scores * 6, scores.new_zeros((), dtype=torch.long)
                )
        return loss
