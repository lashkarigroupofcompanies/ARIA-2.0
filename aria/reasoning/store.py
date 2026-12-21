"""Append-only evidence and a small supervised question-to-path learner."""

from .language import RELATIONS, entity, norm, parse_question, stored_value, chain
from . import extension

VERSION = 1
DDL = (
    "CREATE TABLE reasoning_meta(version INTEGER PRIMARY KEY, origin TEXT NOT NULL)",
    """CREATE TABLE episodes(
       id INTEGER PRIMARY KEY, scope TEXT NOT NULL, subject TEXT NOT NULL, rel TEXT NOT NULL,
       value TEXT NOT NULL, label TEXT NOT NULL, negative INTEGER NOT NULL, revision INTEGER NOT NULL,
       excerpt TEXT NOT NULL, stream TEXT NOT NULL, byte INTEGER NOT NULL, ordinal INTEGER NOT NULL,
       UNIQUE(stream, byte, ordinal))""",
    "CREATE INDEX by_subject ON episodes(scope,subject,rel,id)",
    "CREATE INDEX by_relation ON episodes(scope,rel,id)",
    """CREATE TABLE demonstrations(
       scope TEXT, pattern TEXT, path TEXT, subject TEXT, stream TEXT, byte INTEGER, ordinal INTEGER,
       PRIMARY KEY(stream,byte,ordinal)) WITHOUT ROWID""",
    "CREATE INDEX by_question ON demonstrations(scope,pattern,path,subject)",
)


def enabled(db):
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='reasoning_meta'"
    ).fetchone():
        return False
    if db.execute("SELECT version FROM reasoning_meta").fetchall() != [(VERSION,)]:
        raise ValueError("Unsupported ARIA reasoning schema")
    return True


def initialize(db, origin):
    if not db.in_transaction:
        raise RuntimeError("Initialize inside a transaction")
    if not enabled(db):
        for sql in DDL:
            db.execute(sql)
        db.execute("INSERT INTO reasoning_meta VALUES (?,?)", (VERSION, origin))
    extension.ensure(db)


def patterns(text):
    # Mask one contiguous entity span. No answer text participates at inference.
    parts = norm(text.strip().rstrip("?.")).split()
    if len(parts) > 48:
        return
    for i in range(len(parts)):
        for j in range(i + 1, min(i + 4, len(parts)) + 1):
            s = " ".join(parts[i:j])
            if entity(s):
                yield s, " ".join(parts[:i] + ["@"] + parts[j:])


def equivalent_frames(pattern):
    """Keep argument direction. Map a small set of active and passive capability questions."""
    import re

    match = re.fullmatch(r"(?:what|which) (\w+) can @ (\w+)", pattern)
    if not match:
        passive = re.fullmatch(r"(?:what|which) (\w+) is (\w+) by @", pattern)
        if not passive:
            return
        noun, adjective = passive.groups()
        if adjective.endswith("able"):
            stems = [adjective[:-4], adjective[:-4] + "e"]
        elif adjective.endswith("ible"):
            stems = [adjective[:-4]]
        elif adjective.endswith("ed"):
            stems = [adjective[:-2], adjective[:-1]]
        else:
            return
    else:
        noun, verb = match.groups()
        stems = [verb]
    for stem in stems:
        if len(stem) >= 3:
            for wh in ("what", "which"):
                yield f"{wh} {noun} can @ {stem}"


class Evidence:
    def __init__(self, db):
        self.db = db

    def add(self, fact, stream, byte, ordinal):
        if not self.db.in_transaction:
            raise RuntimeError("Only ingest inside a training or indexing transaction")
        if (
            fact.relation not in RELATIONS
            or not entity(fact.subject)
            or not (
                stored_value(fact.value)
                if fact.relation == "stores"
                else entity(fact.value)
            )
        ):
            raise ValueError("Invalid structured fact")
        values = (
            fact.scope,
            norm(fact.subject),
            fact.relation,
            norm(fact.value),
            fact.value,
            int(fact.negative),
            int(fact.revision),
            fact.text,
            stream,
            byte,
            ordinal,
        )
        extension.ensure(self.db)
        for number in (fact.version, fact.expires):
            if number is not None and (type(number) != int or not 0 <= number < 2**63):
                raise ValueError("Version and expiry must be nonnegative integers")
        key = self.db.execute(
            "INSERT INTO episodes VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?)", values
        ).lastrowid
        self.db.execute(
            "INSERT INTO episode_info VALUES(?,?,?,?,NULL)",
            (key, fact.version, fact.expires, int(fact.retract)),
        )
        return key

    def resolve(self, subject, relation, scope="global", prior=False, check=None):
        return extension.resolve(self, subject, relation, scope, prior, check)

    def follow(self, subject, path, scope="global", prior=False, check=None):
        if not 1 <= len(path) <= 6 or any(r not in RELATIONS for r in path):
            raise ValueError("Expected 1–6 supported relations")
        trace, current = [], subject
        for idx, rel in enumerate(path):
            status, current, support = self.resolve(
                current,
                rel,
                scope,
                prior and idx == 0,
                check if idx == len(path) - 1 else None,
            )
            trace.append(dict(relation=rel, evidence=support, status=status))
            if status != "supported":
                break
        return dict(
            answer=current or "",
            stop=status,
            trace=trace,
            path=list(path),
            confidence=("direct evidence" if len(path) == 1 else "composed evidence")
            if status == "supported"
            else "insufficient",
        )

    def paths(self, subject, scope, max_depth=2):
        """Enumerate only unambiguous, positive paths for supervised learning."""
        queue = [(subject, (), {norm(subject)})]
        while queue:
            start, prefix, seen = queue.pop()
            for (rel,) in self.db.execute(
                "SELECT DISTINCT rel FROM episodes WHERE scope=? AND subject=? ORDER BY rel",
                (scope, norm(start)),
            ):
                status, value, _ = self.resolve(start, rel, scope)
                if status != "supported" or norm(value) in seen:
                    continue
                path = prefix + (rel,)
                yield path, value
                if len(path) < max_depth:
                    queue.append((value, path, seen | {norm(value)}))

    def teach(self, question, answer, scope, stream, byte, ordinal):
        """Induce a path label only if prior evidence uniquely explains this QA."""
        if not self.db.in_transaction:
            raise RuntimeError("Teach inside a transaction")
        if not entity(answer) or parse_question(question):
            return None
        if chain(question):
            return extension.learn_chain(self, question, answer, scope)
        candidates = [
            (s, pattern, path)
            for s, pattern in patterns(question)
            for path, value in self.paths(s, scope)
            if norm(value) == norm(answer)
        ]
        if len(candidates) != 1:
            return None
        s, pattern, path = candidates[0]
        self.db.execute(
            "INSERT INTO demonstrations VALUES(?,?,?,?,?,?,?)",
            (scope, pattern, "/".join(path), s, stream, byte, ordinal),
        )
        return s, path

    def ask(self, text, scope="global", learned=True):
        parsed = parse_question(text)
        if parsed:
            s, path, prior, check = parsed
            return dict(self.follow(s, path, scope, prior, check), method="grammar")
        if not parsed and (" and " in norm(text) or " or " in norm(text)):
            return dict(
                answer="",
                stop="ambiguous",
                trace=[],
                path=[],
                confidence="insufficient",
                method="abstain",
            )
        if learned and chain(text):
            route = extension.inferred_chain(self.db, text, scope)
            if route:
                return dict(self.follow(*route, scope), method="composed learned cues")
        # Rank by distinct teaching subjects rather than repeated exposures.
        votes = {}
        if learned:
            for s, pattern in patterns(text):
                for path, n in self.db.execute(
                    """SELECT path,count(DISTINCT subject)
                        FROM demonstrations WHERE scope=? AND pattern=? GROUP BY path""",
                    (scope, pattern),
                ):
                    votes[(s, path)] = n
        generalized = False
        if learned and not votes:
            for s, pattern in patterns(text):
                for alt in equivalent_frames(pattern):
                    for path, n in self.db.execute(
                        """SELECT path,count(DISTINCT subject)
                            FROM demonstrations WHERE scope=? AND pattern=? GROUP BY path""",
                        (scope, alt),
                    ):
                        votes[(s, path)] = max(n, votes.get((s, path), 0))
                        generalized = True
        ordered = sorted(votes.items(), key=lambda item: -item[1])
        if (
            ordered
            and ordered[0][1] >= 2
            and (len(ordered) == 1 or ordered[0][1] > ordered[1][1])
        ):
            (s, path), n = ordered[0]
            result = self.follow(s, path.split("/"), scope)
            if result["answer"]:
                result["confidence"] = "inferred from examples"
            return dict(
                result,
                method="normalized learned pattern"
                if generalized
                else "learned pattern",
                support_subjects=n,
            )
        return dict(
            answer="",
            stop="ambiguous" if len(ordered) > 1 else "unknown",
            trace=[],
            path=[],
            confidence="insufficient",
            method="abstain",
        )
