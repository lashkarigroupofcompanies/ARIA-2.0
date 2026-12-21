"""Autoregressive read-only dialogue over an ARIA decoder checkpoint."""

import re
import torch
from ..learning import ASK, END, REPLY, compact_script, tokenize


class Query:
    def __init__(self, learner):
        self.model = learner
        self.history = []

    @torch.inference_mode()
    def answer(
        self,
        text,
        *,
        max_tokens=64,
        dialogue=True,
        trace=False,
        grounded=None,
        scope="global",
    ):
        if max_tokens < 1 or not text.strip():
            raise ValueError("Provide a question and positive token limit")
        if grounded or (grounded is None and self.model.enhanced and dialogue):
            from ..reasoning import Evidence

            if not self.model.enhanced:
                raise ValueError("Use a prepared reasoning copy")
            from ..reasoning.correction import decode
            from ..reasoning.language import chain

            result = Evidence(self.model.db).ask(text, scope)
            if (
                grounded
                or result["method"] != "abstain"
                or result["stop"] == "ambiguous"
                or chain(text)
            ):
                result = decode(self.model, result, max_tokens)
                if not trace:
                    result["trace"] = []
                return result
        tokens = tokenize(text)
        if not tokens or max_tokens < 1:
            raise ValueError("Provide a question and a positive generation limit")
        lookup = self.model.memory.frequency.lookup
        if dialogue and any(lookup(t) is None for t in (ASK, REPLY)):
            raise ValueError(
                "Dialogue requires question/answer training records; use completion mode for plain text"
            )
        prefix = [*self.history, ASK, *tokens, REPLY] if dialogue else tokens
        unknown = list(dict.fromkeys(t for t in tokens if lookup(t) is None))
        content = [t for t in tokens if any(c.isalnum() for c in t)] or tokens
        if not self.model.spelling_ready and all(lookup(t) is None for t in content):
            return dict(answer="", stop="unknown_prompt", unknown=unknown, trace=[])
        states = None
        for t in prefix:
            logits, states, paths, weights = self.model.step(lookup(t) or 0, states, t)
        output, evidence = [], []
        stop = "limit"
        for _ in range(max_tokens):
            index = int(logits.argmax())
            if not index:
                word = (
                    self.model.spelling.generate(self.model.spelling_context(states))
                    if self.model.spelling_ready
                    else None
                )
                if word is None:
                    stop = "novel_token"
                    break
                index = lookup(word) or 0
            else:
                word = self.model.db.execute(
                    "SELECT token FROM words WHERE id=?", (index,)
                ).fetchone()[0]
            if word in (END, ASK, REPLY):
                stop = "boundary"
                break
            output.append(word)
            if trace:
                evidence.append(
                    dict(
                        token=word,
                        paths=[nodes for nodes, _ in paths],
                        relations=[kinds for _, kinds in paths],
                        attention=weights[1:].tolist(),
                    )
                )
            logits, states, paths, weights = self.model.step(index, states, word)
        if dialogue and output:
            self.history.extend([ASK, *tokens, REPLY, *output, END])
        pieces = []
        for i, word in enumerate(output):
            if i and not (
                compact_script(output[i - 1][-1]) and compact_script(word[0])
            ):
                pieces.append(" ")
            pieces.append(word)
        answer = re.sub(r"\s+([.,!?:;。，！？、।])", r"\1", "".join(pieces))
        return dict(answer=answer, stop=stop, unknown=unknown, trace=evidence)
