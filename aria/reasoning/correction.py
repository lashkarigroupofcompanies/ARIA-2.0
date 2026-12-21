"""Learn sparse decoder adjustments at write time. Never override contradictory evidence."""

import json
import torch
from torch.nn import functional as F
from .extension import available


def prefix(model, subject, relation):
    from ..learning import tokenize, REPLY

    state = None
    for token in [*tokenize(subject), relation, REPLY]:
        z, state, *_ = model.step(
            model.memory.frequency.lookup(token) or 0, state, token
        )
    return z, state


def fit_patch(model, key, fact):
    from ..learning import tokenize, END

    if fact.negative:
        return
    tokens = tokenize(fact.value) + [END]
    ids = model.memory.frequency.encode(tokens)
    model.last_id = max(model.last_id, max(ids))
    model.ensure_capacity(model.last_id)
    with torch.no_grad():
        z, state = prefix(model, fact.subject.casefold(), fact.relation)
        margins = []
        for token, idx in zip(tokens, ids):
            z = z.detach().float().clone()
            v = z[idx].clone()
            z[idx] = -torch.inf
            margins.append(v - z.logsumexp(0))
            if token != END:
                z, state, *_ = model.step(idx, state, token)
    # One coefficient per answer position (including EOS), instead of a dense
    # vocabulary row for each subject. Gradients never enter the base decoder.
    margin = torch.stack(margins).cpu()
    if torch.all(margin >= 1.5):
        return
    delta = torch.zeros_like(margin, requires_grad=True)
    for _ in range(24):
        loss = F.softplus(-margin - delta).sum()
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta.sub_(grad * 2)
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite correction")
    model.db.execute(
        "UPDATE episode_info SET patch=? WHERE episode=?",
        (json.dumps([ids, delta.tolist()]), key),
    )


@torch.inference_mode()
def decode(model, result, limit):
    from ..learning import tokenize, END

    if not result["answer"]:
        return result
    expected = tokenize(result["answer"])
    if len(expected) > limit:
        return dict(result, answer="", stop="limit", confidence="insufficient")
    result["decoder"] = "evidence copy"
    if not available(model.db) or not result["trace"]:
        return result
    source = result["trace"][-1]["evidence"][0]
    if source["label"] != result["answer"]:
        return result
    row = model.db.execute(
        "SELECT patch FROM episode_info WHERE episode=?", (source["id"],)
    ).fetchone()
    if not row or not row[0]:
        return result
    ids, delta = json.loads(row[0])
    if len(ids) != len(expected) + 1 or len(ids) != len(delta):
        return result
    z, state = prefix(model, source["subject"], source["relation"])
    out = []
    for idx, bias in zip(ids, delta):
        if not 0 < idx < len(z):
            return result
        z = z.clone()
        z[idx] += bias
        pred = int(z.argmax())
        if pred != idx:
            return result
        word = model.db.execute(
            "SELECT token FROM words WHERE id=?", (pred,)
        ).fetchone()[0]
        if word == END:
            if out == expected:
                result["decoder"] = "protected residual"
            return result
        out.append(word)
        z, state, *_ = model.step(pred, state, word)
    return result
