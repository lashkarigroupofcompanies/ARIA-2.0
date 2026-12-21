"""Causal recurrent graph decoder with transactionally saved training state."""

import numpy as np
import heapq
import io
import math
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F
from .spelling import Spelling
from .window import Window
from ..reasoning import enabled
from ..reasoning.adapter import Adapter

END, ASK, REPLY = "<end>", "<user>", "<assistant>"


def compact_script(char):
    name = unicodedata.name(char, "")
    return name.startswith(
        ("CJK UNIFIED", "CJK COMPATIBILITY IDEOGRAPH", "HIRAGANA", "KATAKANA")
    )


def tokenize(text):
    tokens, word = [], []
    for i, char in enumerate(text):
        mark = unicodedata.category(char).startswith("M")
        apostrophe = (
            char in ("'", "\u2019") and i + 1 < len(text) and text[i + 1].isalnum()
        )
        if compact_script(char):
            if word:
                tokens.append("".join(word))
                word.clear()
            tokens.append(char)
        elif char.isalnum() or char == "_" or (word and (mark or apostrophe)):
            word.append(char)
        else:
            if word:
                tokens.append("".join(word))
                word.clear()
            if not char.isspace():
                tokens.append(char)
    if word:
        tokens.append("".join(word))
    return tokens


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.sequence = nn.GRUCell(width, width)
        self.query = nn.Linear(width, width, bias=False)
        self.mix = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh())
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, word, state, evidence):
        state = self.sequence(word, state)
        weights = (evidence @ self.query(state) / math.sqrt(state.numel())).softmax(0)
        return (
            word + self.gain * self.mix(torch.cat((state, weights @ evidence))),
            state,
            weights,
        )


class Learner(nn.Module):
    def __init__(self, memory, *, blocks=None, width=32, devices=("cpu",), lr=0.05):
        super().__init__()
        self.engine = "auto"
        self.memory = memory
        self.db = memory.frequency.guard
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS decoder (id INTEGER PRIMARY KEY, data BLOB)"
        )
        row = self.db.execute("SELECT data FROM decoder WHERE id=1").fetchone()
        saved = (
            torch.load(io.BytesIO(row[0]), weights_only=True, map_location="cpu")
            if row
            else {}
        )
        self.enhanced = enabled(self.db)
        if saved and saved.get("reasoning_version", 0) != int(self.enhanced):
            raise ValueError("Decoder and reasoning ledger versions disagree")
        old_depth = saved.get("depth", 0)
        depth = old_depth if blocks is None else blocks
        if depth < max(old_depth, 1) or not devices or len(devices) > depth:
            raise ValueError(
                "Choose a positive depth covering every device and all saved blocks"
            )
        self.devices = tuple(devices)
        self.width = saved.get("width", width)
        if self.width < 32:
            raise ValueError("Minimum feature width is 32")
        self.lr = saved.get("lr", lr)
        self.last_id = self.db.execute(
            "SELECT coalesce(max(id),0) FROM words"
        ).fetchone()[0]
        capacity = saved.get("capacity", max(64, self.last_id + 1))
        self.words = nn.Embedding(capacity, self.width, device=devices[0])
        nn.init.normal_(self.words.weight, std=0.1)
        self.xyz = nn.Linear(3, self.width, bias=False, device=devices[0])
        self.blocks = nn.ModuleList(
            Block(self.width).to(devices[i * len(devices) // depth])
            for i in range(depth)
        )
        self.spelling = Spelling().to(devices[0])
        self.history_gain = nn.Parameter(self.words.weight.new_zeros(()))
        self.spelling_ready = saved.get("spelling_ready", False)
        if self.enhanced:
            self.reasoner = Adapter().to(devices[0])
        if saved:
            if self.enhanced:
                # Preserve Part 1 rows verbatim. Only append the six new relations.
                for key in (
                    "reasoner.relation.weight",
                    "reasoner.predicate.weight",
                    "reasoner.predicate.bias",
                ):
                    old = saved["weights"][key]
                    dest = self.state_dict()[key]
                    if old.shape[0] == 10 and old.shape != dest.shape:
                        if old.shape[1:] != dest.shape[1:]:
                            raise ValueError("Incompatible relation dimensions")
                        expanded = dest.detach().cpu().clone()
                        expanded[:10].copy_(old)
                        saved["weights"][key] = expanded
            missing, extra = self.load_state_dict(saved["weights"], strict=False)
            expected = {
                k
                for k in self.state_dict()
                if k.startswith("blocks.") and int(k.split(".")[1]) >= old_depth
            }
            if "spelling_ready" not in saved:
                expected.update(
                    k for k in self.state_dict() if k.startswith("spelling.")
                )
            if "history_gain" not in saved["weights"]:
                expected.add("history_gain")
            if set(missing) != expected or extra:
                raise ValueError("Incompatible checkpoint")
            for block in self.blocks[old_depth:]:
                block.gain.data.zero_()
        self.ensure_capacity(self.last_id)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

    def upgrade(self):
        """Explicitly upgrade a disposable copy with the original model already loaded."""
        if self.enhanced or not self.db.in_transaction or not enabled(self.db):
            raise RuntimeError("Initialize reasoning schema on a legacy copy first")
        self.enhanced = True
        self.reasoner = Adapter().to(self.devices[0])
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)
        self.save()

    @torch.no_grad()
    def ensure_capacity(self, word_id):
        old = self.words
        if word_id < old.num_embeddings:
            return
        self.words = nn.Embedding(
            max(word_id + 1, 2 * old.num_embeddings),
            self.width,
            device=old.weight.device,
        )
        generator = torch.Generator(device=old.weight.device).manual_seed(
            old.num_embeddings
        )
        self.words.weight.normal_(std=0.1, generator=generator)
        self.words.weight[: old.num_embeddings].copy_(old.weight)
        if hasattr(self, "optimizer"):
            self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

    @torch.no_grad()
    def widen(self):
        """Double capacity. Embed the old function in the first half of each layer."""
        d = self.width
        w = 2 * d
        words = nn.Embedding(
            self.words.num_embeddings, w, device=self.words.weight.device
        )
        words.weight.zero_()
        words.weight[:, :d].copy_(self.words.weight)
        xyz = nn.Linear(3, w, bias=False, device=words.weight.device)
        xyz.weight[:d].copy_(self.xyz.weight)
        blocks = nn.ModuleList()
        for old in self.blocks:
            new = Block(w).to(old.gain.device)
            new.gain.copy_(old.gain)
            for name, param in old.sequence.named_parameters():
                dest = getattr(new.sequence, name)
                for i in range(3):
                    section = dest[i * w : i * w + d]
                    original = param[i * d : (i + 1) * d]
                    if param.ndim == 2:
                        section.zero_()
                        section[:, :d].copy_(original)
                    else:
                        section.copy_(original)
            new.query.weight[:d].zero_()
            new.query.weight[:d, :d].copy_(math.sqrt(2) * old.query.weight)
            new.query.weight[d:].zero_()
            new.mix[0].weight[:d].zero_()
            new.mix[0].weight[:d, :d].copy_(old.mix[0].weight[:, :d])
            new.mix[0].weight[:d, w : w + d].copy_(old.mix[0].weight[:, d:])
            new.mix[0].bias[:d].copy_(old.mix[0].bias[:d])
            blocks.append(new)
        self.width, self.words, self.xyz, self.blocks = w, words, xyz, blocks
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

    def save(self):
        if not self.db.in_transaction:
            raise RuntimeError("Save inside Memory.batch")
        buffer = io.BytesIO()
        torch.save(
            dict(
                reasoning_version=int(self.enhanced),
                depth=len(self.blocks),
                width=self.width,
                capacity=self.words.num_embeddings,
                lr=self.lr,
                spelling_ready=self.spelling_ready,
                weights=self.state_dict(),
            ),
            buffer,
        )
        self.db.execute(
            "INSERT OR REPLACE INTO decoder VALUES (1,?)", (buffer.getvalue(),)
        )

    @torch.no_grad()
    def retrieve(self, anchors, context, budget=8, *, local=False):
        if not anchors or budget <= 0:
            return []
        kinds = ("sequence", "inhibits", "bridge")
        # For sparse CPU graphs, score reachable rows instead of every word.
        # Keep the original CUDA path to avoid a second device synchronization.
        weight = self.words.weight[: self.last_id + 1]
        sparse = local and not weight.is_cuda and self.last_id >= 4096
        scores = None if sparse else (weight @ context).cpu().numpy()

        def hop(prefixes):
            nonlocal scores
            winners = []
            edges = [
                (nodes, relations, *self.memory.retrieval_edges(nodes[-1]))
                for nodes, relations in prefixes
            ]
            if not edges:
                return []
            if scores is None:
                size = sum(len(ids) for _, _, ids, _ in edges)
                if not size:
                    return []
                if size > len(weight) // 3:
                    scores = (weight @ context).detach().numpy()
                else:
                    ix = torch.from_numpy(np.concatenate([e[2] for e in edges]))
                    selected = (weight.index_select(0, ix) @ context).detach().numpy()
            offset = 0
            for nodes, relations, ids, types in edges:
                if scores is None:
                    values = selected[offset : offset + len(ids)]
                    offset += len(ids)
                else:
                    values = scores[ids]
                for n in nodes:
                    values[ids == n] = -np.inf
                if len(values) > budget:
                    cut = np.partition(values, -budget)[-budget]
                    indexes = np.flatnonzero((values >= cut) & (values > -np.inf))
                else:
                    indexes = np.flatnonzero(values > -np.inf)
                winners.extend(
                    (
                        float(values[i]),
                        (nodes + (int(ids[i]),), relations + (kinds[types[i]],)),
                    )
                    for i in indexes
                )
            return [p for _, p in heapq.nlargest(budget, winners)]

        first = hop([((n,), ()) for n in anchors])
        return first + hop(first)

    def spelling_context(self, states):
        if states is None:
            return self.words.weight.new_zeros(32)
        return states[0][-1][:32].to(self.words.weight.device)

    def step(self, source, states=None, surface=None, *, _batch=None):
        hidden, anchors, occurrences = states if states else ([], (), ())
        if source and source not in anchors:
            anchors = (*anchors, source)
        word = (
            self.words.weight[source]
            if _batch is None
            else _batch.lookup(self.words.weight, [source])[0]
        )
        if source and self.spelling_ready and surface is None:
            surface = self.db.execute(
                "SELECT token FROM words WHERE id=?", (source,)
            ).fetchone()[0]
        if surface and self.spelling_ready and surface not in (ASK, REPLY, END):
            if _batch is None:
                encoded = self.spelling.encode(surface)
            else:
                if surface not in _batch.spelling:
                    _batch.spelling[surface] = self.spelling.encode(surface)
                encoded = _batch.spelling[surface]
            word = word + F.pad(encoded, (0, self.width - 32))
        if source:
            word = word + self.xyz(
                word.new_tensor(self.memory.frequency.position(source))
            )
        if occurrences:
            past = torch.stack(occurrences)
            scores = past @ word[:32] / math.sqrt(32)
            recalled = scores.softmax(0) @ past
            word = word + self.history_gain * F.pad(recalled, (0, self.width - 32))
            if self.enhanced:
                word = self.reasoner.attend(word, past)
        context = word if not hidden else word + hidden[0].to(word.device)
        with torch.no_grad():
            query = self.blocks[0].query(context)
            paths = (
                self.retrieve(anchors, query)
                if _batch is None
                else self.retrieve(anchors, query, local=True)
            )
        ids = [0] + [nodes[-1] for nodes, _ in paths]
        signs = [1] + [-1 if "inhibits" in kinds else 1 for _, kinds in paths]
        rows = (
            self.words.weight[ids]
            if _batch is None
            else _batch.lookup(self.words.weight, ids)
        )
        features = rows * word.new_tensor(signs)[:, None]
        next_states = []
        for i, block in enumerate(self.blocks):
            word = word.to(block.gain.device)
            state = hidden[i] if hidden else torch.zeros_like(word)
            word, state, attention = block(word, state, features.to(word.device))
            next_states.append(state)
        final = word.to(self.words.weight.device)
        logits = (
            final
            if _batch is not None
            else self.words.weight[: self.last_id + 1] @ final
        )
        return (
            logits,
            (next_states, anchors, (*occurrences, next_states[0][:32])),
            paths,
            attention,
        )

    def train_record(self, raw, stream, byte, *, jsonl=False, window=32):
        """Train from UTF-8 row bytes inside the caller's cursor transaction."""
        from ..reasoning.training import train_record

        return train_record(self, raw, stream, byte, jsonl, window)

    def train_document(self, tokens, window=32):
        if not self.db.in_transaction or window < 1:
            raise ValueError("Training requires an active batch and a positive window")
        states = previous = lexical_anchor = pending_negative = None
        losses = []
        total = count = 0

        if self.engine not in ("reference", "auto", "window"):
            raise ValueError("Unknown training engine")
        fast = self.engine == "window" or (
            self.engine == "auto" and self.last_id >= 4096
        )
        batch = Window() if fast else None
        previous_surface = None

        def update():
            nonlocal batch, total
            self.optimizer.zero_grad(set_to_none=True)
            if batch is None:
                torch.stack(losses).mean().backward()
            else:
                value = batch.objective(self.words.weight, losses)
                (value / len(losses)).backward()
                batch.merge(self.words.weight)
                total += value.detach().item()
                batch = Window()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            losses.clear()
            if states is None:
                return None
            hidden, anchors, occurrences = states
            return (
                [state.detach() for state in hidden],
                anchors,
                tuple(x.detach() for x in occurrences),
            )

        def scheduled_tokens():
            # Only independent spelling inputs are batched. Token registration,
            # retrieval, evidence and optimizer steps stay strictly sequential.
            from itertools import islice

            iterator = iter(tokens)
            while True:
                chunk = list(islice(iterator, min(64, window - len(losses))))
                if not chunk:
                    return
                if self.spelling_ready:
                    surfaces = [previous_surface, *chunk[:-1]]
                    words = dict.fromkeys(
                        s for s in surfaces if s and s not in (ASK, REPLY, END)
                        and s not in batch.spelling
                    )
                    if len(words) > 1:
                        batch.spelling.update(self.spelling.encode_many(words))
                # A capacity expansion can end a window early. update() replaces
                # batch, so remaining tokens then use fresh single-word lookups.
                yield from chunk

        for token in scheduled_tokens() if fast else tokens:
            target = self.memory.frequency.lookup(token)
            if (
                target is None
                and self.last_id + 1 >= self.words.num_embeddings
                and losses
            ):
                states = update()
            if target is None:
                self.ensure_capacity(self.last_id + 1)
            if previous is not None:
                if batch is None:
                    logits, states, _, _ = self.step(previous, states)
                    loss = F.cross_entropy(
                        logits[None], logits.new_tensor([target or 0], dtype=torch.long)
                    )
                    losses.append(loss)
                    total += loss.detach().item()
                else:
                    hidden, states, _, _ = self.step(
                        previous, states, previous_surface, _batch=batch
                    )
                    batch.predict(hidden, target or 0, self.last_id + 1)
                    losses.append(None)
                count += 1
            if target is None:
                if token not in (ASK, REPLY, END):
                    spelling_loss = self.spelling.loss(
                        token, self.spelling_context(states)
                    )
                    if previous is None:
                        losses.append(spelling_loss)
                        if batch is None:
                            total += spelling_loss.detach().item()
                        count += 1
                    else:
                        losses[-1] = (
                            spelling_loss
                            if batch is not None
                            else losses[-1] + spelling_loss
                        )
                        if batch is None:
                            total += spelling_loss.detach().item()
                    self.spelling_ready = True
                target = self.memory.frequency.encode([token])[0]
                self.last_id = target
            if previous is not None:
                self.memory.observe(previous, target)
            normalized = token.casefold()
            if normalized in ("not", "never", "nahi", "nahin", "नहीं"):
                pending_negative = lexical_anchor
            elif not any(char.isalnum() for char in token) or token in (
                END,
                ASK,
                REPLY,
            ):
                lexical_anchor = pending_negative = None
            elif normalized not in (
                "do",
                "does",
                "did",
                "is",
                "are",
                "was",
                "were",
                "can",
            ):
                if pending_negative is not None:
                    self.memory.link(pending_negative, target, "inhibits")
                lexical_anchor, pending_negative = target, None
            previous = target
            previous_surface = token
            if len(losses) == window:
                states = update()
        if losses:
            update()
        return total, count
