"""Atomic R4 extensions. The original evidence and word IDs remain stable."""

from collections import defaultdict
from .language import ROLES, chain, norm

DDL = (
    """CREATE TABLE IF NOT EXISTS episode_info(
    episode INTEGER PRIMARY KEY REFERENCES episodes(id), version INTEGER,
    expires INTEGER, retract INTEGER NOT NULL, patch TEXT)""",
    """CREATE TABLE IF NOT EXISTS cue_examples(
    scope TEXT, cue TEXT, relation TEXT, subject TEXT, context TEXT,
    PRIMARY KEY(scope,cue,relation,subject,context)) WITHOUT ROWID""",
)


def available(db):
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_info'"
        ).fetchone()
        is not None
    )


def ensure(db):
    if not db.in_transaction:
        raise RuntimeError("Require transaction")
    if not available(db):
        for query in DDL:
            db.execute(query)


def learn_chain(reader, text, answer, scope):
    """Only learn ordered role cues if the answer uniquely identifies a path."""
    result = chain(text)
    if not result:
        return None
    subject, cues = result
    if len(cues) > 6 or len(set(cues)) != len(cues):
        return None
    candidates = [(subject, ())]
    for cue in cues:
        nxt = []
        for source, path in candidates:
            for rel in [cue] if cue in ROLES else sorted(ROLES):
                status, value, _ = reader.resolve(source, rel, scope)
                if status == "supported":
                    nxt.append((value, path + (rel,)))
                if len(nxt) > 64:
                    return None
        candidates = nxt
    paths = {p for v, p in candidates if norm(v) == norm(answer)}
    if len(paths) != 1:
        return None
    path = paths.pop()
    ensure(reader.db)
    for i, (cue, r) in enumerate(zip(cues, path)):
        if cue not in ROLES:
            context = "/".join(cues[:i] + ("@",) + cues[i + 1 :])
            reader.db.execute(
                "INSERT OR IGNORE INTO cue_examples VALUES(?,?,?,?,?)",
                (scope, cue, r, norm(subject), context),
            )
    return subject, path


def inferred_chain(db, text, scope):
    parsed = chain(text)
    if not parsed or not available(db):
        return None
    subject, cues = parsed
    path = []
    for cue in cues:
        if cue in ROLES:
            path.append(cue)
            continue
        votes = db.execute(
            """SELECT relation,count(distinct subject),count(distinct context)
            FROM cue_examples WHERE scope=? AND cue=? GROUP BY relation""",
            (scope, cue),
        ).fetchall()
        if len(votes) != 1 or max(votes[0][1:]) < 2:
            return None
        path.append(votes[0][0])
    return subject, tuple(path)


def resolve(reader, subject, relation, scope, prior, check):
    import time

    db = reader.db
    extra = available(db)
    fields = "m.version,m.expires,m.retract" if extra else "NULL,NULL,0"
    join = "LEFT JOIN episode_info m ON m.episode=e.id" if extra else ""
    rows = db.execute(
        f"""SELECT e.id,subject,rel,value,label,negative,revision,excerpt,stream,byte,{fields}
        FROM episodes e {join} WHERE scope=? AND subject=? AND rel=? ORDER BY e.id DESC""",
        (scope, norm(subject), relation),
    )
    cols = "id subject relation value label negative revision excerpt stream byte version expires retract".split()
    # Explicit monotone versions outrank unversioned stream history. Group equal
    # versions before checking expiry so a superseded record can never come back.
    versions = defaultdict(list)
    groups = [[]]
    for row in rows:
        item = dict(zip(cols, row))
        if item["version"] is not None:
            versions[item["version"]].append(item)
        else:
            groups[-1].append(item)
            if item["revision"]:
                groups.append([])
    groups = [versions[v] for v in sorted(versions, reverse=True)] + [
        g for g in groups if g
    ]
    if len(groups) <= int(prior):
        return "unknown", None, []
    chosen = groups[int(prior)]
    now = int(time.time())
    current = [r for r in chosen if r["expires"] is None or r["expires"] > now]
    if not current:
        return "expired", None, chosen
    group = []
    removed = set()
    for r in current:
        if r["value"] in removed:
            continue
        if r["retract"]:
            removed.add(r["value"])
        group.append(r)
    pos = {r["value"] for r in group if not r["negative"]}
    neg = {r["value"] for r in group if r["negative"]}
    if pos & neg:
        return "conflict", None, group
    if check is not None:
        target = norm(check)
        if target in pos or target in neg:
            return (
                "supported",
                ("yes" if target in pos else "no"),
                [r for r in group if r["value"] == target],
            )
        return "unknown", None, group
    if len(pos) > 1:
        return "ambiguous", None, group
    if not pos:
        return "unknown", None, group
    evidence = [r for r in group if not r["negative"]]
    return "supported", evidence[0]["label"], evidence
