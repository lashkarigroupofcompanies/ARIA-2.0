"""Post-document extraction. Training never sees an example's answer before LM prediction."""

import json

import torch
from torch.nn import functional as F

from .language import extract, norm, parse_question
from .store import Evidence


def vector(model, label):
    from ..learning import tokenize

    ids = [model.memory.frequency.lookup(t) for t in tokenize(label)]
    if not ids or not all(ids):
        return None
    return model.words.weight[ids, :32].mean(0)


def auxiliary(model, evidence, subject, path, value, negative, scope):
    s, v = vector(model, subject), vector(model, value)
    if s is None or v is None:
        return None
    negatives, seen = [], {norm(value)}
    # Distractors are prior observed values of this relation from other subjects.
    for label, key in evidence.db.execute(
        """SELECT label,value FROM episodes
            WHERE scope=? AND rel=? AND subject!=? AND negative=0 ORDER BY id DESC LIMIT 64""",
        (scope, path[-1], norm(subject)),
    ):
        if key in seen:
            continue
        seen.add(key)
        candidate = vector(model, label)
        if candidate is not None:
            negatives.append(candidate)
        if len(negatives) == 8:
            break
    return model.reasoner.objective(s, path, v, negatives, negative)


def records(text, jsonl, scope):
    from dataclasses import replace

    if not jsonl:
        return list(extract(text, scope))
    obj = json.loads(text)
    if not isinstance(obj, dict) or "fact" not in obj:
        return None
    if set(obj) - {"fact", "scope", "version", "expires"} or not isinstance(
        obj["fact"], str
    ):
        raise ValueError("Unexpected fact format")
    domain = obj.get("scope", scope)
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("Invalid scope")
    facts = list(extract(obj["fact"], domain))
    if len(facts) != 1 or facts[0].text != obj["fact"].strip():
        raise ValueError("Expected exactly one recognized fact")
    return [replace(facts[0], version=obj.get("version"), expires=obj.get("expires"))]


def tokens(raw, jsonl):
    from ..learning import ASK, END, REPLY, tokenize

    text = raw.decode("utf8").strip()
    if not text:
        return
    if jsonl:
        obj = json.loads(text)
        if isinstance(obj, dict) and "fact" in obj:
            yield from tokenize(obj["fact"])
            yield END
            return
        for turn in obj if isinstance(obj, list) else [obj]:
            yield ASK
            yield from tokenize(turn["question"])
            yield REPLY
            yield from tokenize(turn["answer"])
            yield END
    else:
        yield from tokenize(text)
        yield END


def train_record(model, raw, stream, byte, jsonl=False, window=32):
    if not model.db.in_transaction:
        raise RuntimeError("Use Memory.batch")
    if not model.enhanced:
        if jsonl and raw.strip():
            obj = json.loads(raw)
            if isinstance(obj, dict) and "fact" in obj:
                raise ValueError("Structured facts require --reasoning")
        return (*model.train_document(tokens(raw, jsonl), window), 0, 0)
    text = raw.decode("utf8").strip()
    if not text:
        return 0.0, 0, 0, 0
    facts = records(text, jsonl, "global")
    # Structured edits, explicit revisions and withdrawals must never update
    # shared decoder parameters. Mixed lines are indexed as one protected unit.
    protect = facts is not None and (
        jsonl or any(f.revision or f.retract for f in facts)
    )
    result = (0.0, 0) if protect else model.train_document(tokens(raw, jsonl), window)
    n, learned = ingest(
        model.db, raw, jsonl, stream, byte, model=model, facts=facts, protect=protect
    )
    return (*result, n, learned)


def ingest(
    db,
    raw,
    jsonl,
    stream,
    byte,
    *,
    model=None,
    scope="global",
    facts=None,
    protect=False,
):
    """Index one record atomically. Only QA demonstrations can teach question routing."""
    evidence = Evidence(db)
    text = raw.decode("utf8").strip()
    if not text:
        return 0, 0
    losses = []
    patch_queue = []
    n = 0
    if facts is None:
        facts = records(text, jsonl, scope)
    if facts is None:
        turns = json.loads(text)
        for i, turn in enumerate(turns if isinstance(turns, list) else [turns]):
            question, answer = turn["question"], turn["answer"].strip().rstrip(".")
            teaching = evidence.teach(question, answer, scope, stream, byte, i)
            if teaching:
                n += 1
                # Recover original spelling for the permanent registry.
                s, path = teaching
                start = question.casefold().find(s)
                subject = question[start : start + len(s)]
            else:
                parsed = parse_question(question)
                if not parsed or parsed[2] or parsed[3] is not None:
                    continue
                subject, path = parsed[:2]
                result = evidence.follow(subject, path, scope)
                if not result["answer"] or norm(result["answer"]) != norm(answer):
                    continue
            if model is not None:
                losses.append(
                    auxiliary(model, evidence, subject, path, answer, False, scope)
                )
    else:
        for i, fact in enumerate(facts):
            if model is not None and not protect:
                losses.append(
                    auxiliary(
                        model,
                        evidence,
                        fact.subject,
                        (fact.relation,),
                        fact.value,
                        fact.negative,
                        scope,
                    )
                )
            key = evidence.add(fact, stream, byte, i)
            if model is not None and not fact.negative:
                patch_queue.append((key, fact))
            n += 1
    losses = [x for x in losses if x is not None]
    if losses:
        model.optimizer.zero_grad(set_to_none=True)
        (0.1 * torch.stack(losses).mean()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        model.optimizer.step()
    # Calibrate only after ordinary gradients have been applied.
    if patch_queue:
        from .correction import fit_patch

        for key, fact in patch_queue:
            fit_patch(model, key, fact)
    return n, len(losses)


@torch.inference_mode()
def rank(model, subject, path, candidates):
    """Probe neural recall separately from the evidence answer. No database writes."""
    s = vector(model, subject)
    if s is None:
        return []
    prediction = model.reasoner.project(s, path)
    scored = []
    for label in candidates:
        v = vector(model, label)
        if v is not None:
            scored.append((label, float(F.cosine_similarity(prediction, v, dim=0))))
    return sorted(scored, key=lambda row: -row[1])
