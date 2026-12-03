"""Online sequence and context attention over one or more named ARIA memories."""

from collections import deque
from dataclasses import dataclass
from heapq import nlargest
from itertools import chain
import math
import json
from .reader import Reader


@dataclass(frozen=True)
class Step:
    model: str
    word_id: int
    token: str
    kind: str
    logit: float = 0.0
    log_probability: float = 0.0


@dataclass(frozen=True)
class Path:
    steps: tuple[Step, ...]
    log_probability: float


class Attention:
    """Named memories keep independent vocabularies, evidence and transactions."""

    def __init__(self, models):
        self.models = dict(models)
        for memory in self.models.values():
            db = memory.frequency.guard
            for statement in (
                "CREATE TABLE IF NOT EXISTS attention_reader (id INTEGER PRIMARY KEY, weights BLOB NOT NULL)",
                """CREATE TABLE IF NOT EXISTS attention_progress (
                    name TEXT PRIMARY KEY, doc INTEGER, pos INTEGER, recent TEXT
                ) WITHOUT ROWID""",
                "CREATE TABLE IF NOT EXISTS attention_docs (id INTEGER PRIMARY KEY)",
                """CREATE TABLE IF NOT EXISTS attention_first (
                    doc INTEGER, cue INTEGER, pos INTEGER, PRIMARY KEY(doc,cue)
                ) WITHOUT ROWID""",
            ):
                db.execute(statement)

    def learn(self, model, tokens, *, history=(), document=None):
        """Consume one ordered chunk inside Memory.batch; return continuation history.

        Pass the tail for a continuation, or omit it at a document boundary.
        For streaming, pass a stable document key (including epoch) at every
        chunk. That mode persists the offset and returns only the recent tail.
        """
        memory = self.models[model]
        db = memory.frequency.guard
        if not db.in_transaction:
            raise RuntimeError("Learn inside Memory.batch")
        if isinstance(history, (str, bytes)):
            raise TypeError("history must contain tokens")
        tail = list(history)
        if document is not None and (tail or not isinstance(document, str) or not document):
            raise ValueError("Provide a nonempty document key and omit history")
        state = db.execute("SELECT doc,pos,recent FROM attention_progress WHERE name=?",
                           (document,)).fetchone()
        doc = state[0] if state else db.execute("INSERT INTO attention_docs DEFAULT VALUES").lastrowid
        previous = deque(maxlen=5)
        for pos, token in enumerate(tail):
            word_id = memory.frequency.lookup(token)
            if word_id is None:
                raise ValueError("Continuation token missing from this memory")
            previous.append(word_id)
            db.execute("INSERT OR IGNORE INTO attention_first VALUES (?,?,?)", (doc, word_id, pos))
        pos = len(tail)
        if state:
            pos = state[1]
            previous.extend(json.loads(state[2]))
        reader = Reader(db)
        sums = list(db.execute("""
            SELECT coalesce(sum(x),0),coalesce(sum(y),0),coalesce(sum(z),0),count(*)
            FROM attention_first f JOIN words w ON w.id=f.cue WHERE doc=?
        """, (doc,)).fetchone())
        if isinstance(tokens, (str, bytes)):
            raise TypeError("Pass an ordered token sequence")
        for token in tokens:
            if not isinstance(token, str) or not token:
                raise ValueError("Each token must be a nonempty string")
            target = memory.frequency.lookup(token)
            if previous:
                mean = tuple(v / sums[3] for v in sums[:3])
                features, query = reader.query(memory.frequency.position(previous[-1]), mean)
                reader.train_next(features, query, target)
            if target is None:
                target = memory.frequency.encode([token])[0]
            if previous:
                memory.add_edges([(previous[-1], target, 1.0)])
            inserted = db.execute("INSERT OR IGNORE INTO attention_first VALUES (?,?,?)",
                                  (doc, target, pos))
            if inserted.rowcount:
                for i, coordinate in enumerate(memory.frequency.position(target)):
                    sums[i] += coordinate
                sums[3] += 1
            if document is None:
                tail.append(token)
            previous.append(target)
            pos += 1
        reader.save()
        if document is not None:
            db.execute("INSERT OR REPLACE INTO attention_progress VALUES (?,?,?,?)",
                       (document, doc, pos, json.dumps(list(previous))))
            return tuple(db.execute("SELECT token FROM words WHERE id=?", (i,)).fetchone()[0]
                         for i in previous)
        return tuple(tail)

    def _query(self, memory, reader, source, cues):
        ids = {source}
        ids.update(memory.frequency.lookup(token) for token in cues)
        ids.discard(None)
        total = [0., 0., 0.]
        for word_id in ids:
            for i, coordinate in enumerate(memory.frequency.position(word_id)):
                total[i] += coordinate
        mean = tuple(v / len(ids) for v in total)
        return reader.query(memory.frequency.position(source), mean)[1]

    def predict_next(self, model, token, *, context=(), width=8):
        """Return top (token, probability) pairs; None represents a novel token."""
        if type(width) is not int or width < 1 or isinstance(context, (str, bytes)):
            raise ValueError("Provide a positive width and a sequence of context words")
        memory = self.models[model]
        source = memory.frequency.lookup(token)
        if source is None:
            return []
        reader = Reader(memory.frequency.guard)
        query = self._query(memory, reader, source, context)
        log_z, _ = reader.partition(query)
        return nlargest(width, ((word, math.exp(score-log_z))
                                for _, word, _, score in reader.outputs(query)),
                        key=lambda item: item[1])

    def _choices(self, step, cues, visited, cross_model):
        memory = self.models[step.model]
        db = memory.frequency.guard
        reader = Reader(db)
        query = self._query(memory, reader, step.word_id, cues)
        rows = db.execute("""
            SELECT w.id,w.token,w.x,w.y,w.z FROM edges e JOIN words w ON w.id=e.target
            WHERE e.source=? AND e.weight>0
        """, (step.word_id,))
        for target, token, x, y, z in rows:
            if (step.model, target) not in visited:
                yield Step(step.model, target, token, "edge", reader.score(query, (x,y,z)))
        if not cross_model:
            return
        for name, other in self.models.items():
            if name != step.model:
                target = other.frequency.lookup(step.token)
                if target is not None and (name, target) not in visited:
                    yield Step(name, target, step.token, "shared_token")

    def trace(self, model, token, *, context=(), hops=3, width=8, cross_model=False):
        """Return best prefixes at each depth. Normalize over all eligible moves."""
        if type(hops) is not int or hops < 1 or type(width) is not int or width < 1:
            raise ValueError("hops and width must be positive integers")
        if isinstance(context, (str, bytes)):
            raise TypeError("context must contain tokens")
        cues = tuple(dict.fromkeys(context))
        start = self.models[model].frequency.lookup(token)
        if start is None:
            return []
        beam = [Path((Step(model, start, token, "start"),), 0.0)]
        results = []
        for _ in range(hops):
            candidates = []
            for path in beam:
                last = path.steps[-1]
                seen = {(s.model, s.word_id) for s in path.steps}
                # A bridge changes namespace but does not consume a context token.
                trail = [s.token for s in path.steps if s.kind != "shared_token"]
                active = tuple(chain(cues, trail[:-1]))
                maximum = -math.inf
                total = 0.0

                def normalized_choices():
                    nonlocal maximum, total
                    for move in self._choices(last, active, seen, cross_model):
                        if move.logit > maximum:
                            total *= math.exp(maximum - move.logit)
                            maximum = move.logit
                        total += math.exp(move.logit - maximum)
                        yield move

                for move in nlargest(width, normalized_choices(), key=lambda s: s.logit):
                    log_p = move.logit - maximum - math.log(total)
                    scored = Step(move.model, move.word_id, move.token, move.kind,
                                  move.logit, log_p)
                    candidates.append(Path((*path.steps, scored), path.log_probability + log_p))
            beam = nlargest(width, candidates, key=lambda p: p.log_probability)
            results.extend(beam)
            if not beam:
                break
        return results

    def attend_many(self, model, tokens, *, width=8, hops=1):
        """Rank targets by mean strongest path probability from each distinct anchor.

        Each anchor contributes its top-width paths. Omitted contributions count
        as zero. Return (mean score, supporting paths) for each retained target.
        """
        if isinstance(tokens, (str, bytes)):
            raise TypeError("Pass an ordered sequence of query tokens")
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        registry = self.models[model].frequency
        anchors = [word for word in dict.fromkeys(tokens) if registry.lookup(word) is not None]
        support = {}
        for anchor in anchors:
            cues = [word for word in anchors if word != anchor]
            strongest = {}
            for path in self.trace(model, anchor, context=cues, hops=hops, width=width):
                target = path.steps[-1].word_id
                if target not in strongest or path.log_probability > strongest[target].log_probability:
                    strongest[target] = path
            for target, path in strongest.items():
                support.setdefault(target, []).append(path)
        ranked = ((sum(math.exp(p.log_probability) for p in paths) / len(anchors), paths)
                  for paths in support.values())
        return nlargest(width, ranked, key=lambda item: item[0])
