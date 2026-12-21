"""Read-only audit, ordered data checks and copy-only checkpoint upgrade."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from ..learning import Learner
from ..memory import Memory
from .store import enabled, initialize
from .training import ingest


def readonly(path):
    return sqlite3.connect(
        Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30
    )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def integrity(db):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity check failed")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Foreign key check failed")
    tables = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    required = {
        "words",
        "edges",
        "relations",
        "cursors",
        "decoder",
        "graph_clock",
        "single_use",
        "dormant_edges",
    }
    if (
        not required <= tables
        or not db.execute("SELECT 1 FROM decoder WHERE id=1").fetchone()
    ):
        raise ValueError("Expected a trained ARIA 2.0 SQLite checkpoint")


def sources_for(files):
    sources = [(p, digest(p)) for p in files]
    if not sources or len({p.name for p, _ in sources}) != len(sources):
        raise ValueError("Use distinct input filenames in original order")
    return sources


def validate(db, sources, epochs, *, bind=False):
    """Check every past training stream. Ignore non-file keys such as bridge and maintenance."""
    import re

    known = {
        s: n
        for s, n in db.execute("SELECT stream,next_offset FROM cursors")
        if not s.startswith("maintenance:") and re.fullmatch(r".+:[a-f0-9]{64}:\d+", s)
    }
    if bind and not known:
        raise ValueError("No compatible training cursors found, refusing to restart")
    expected = [(p.name, h) for p, h in sources]
    if not expected or len({p for p, _ in expected}) != len(expected):
        raise ValueError("Duplicate input names or empty training schedule")
    if epochs < 1:
        raise ValueError("Positive epoch count required")
    if enabled(db):
        meta = json.loads(db.execute("SELECT origin FROM reasoning_meta").fetchone()[0])
        manifest = meta.get("files", [])
        if manifest and [list(item) for item in expected[: len(manifest)]] != manifest:
            raise ValueError("Original input order, name or hash changed")
    pending, offsets = False, []
    for epoch in range(epochs):
        for path, h in sources:
            stream = f"{path.name}:{h}:{epoch}"
            pos = known.pop(stream, 0)
            size = path.stat().st_size
            if pos < 0 or pos > size or (pending and pos):
                raise ValueError(
                    "Noncontiguous progress. Check file order and saved epochs."
                )
            if 0 < pos < size:
                with path.open("rb") as f:
                    f.seek(pos - 1)
                    if f.read(1) != b"\n":
                        raise ValueError("Cursor not at record boundary")
            offsets.append((path, stream, pos, size))
            pending |= pos < size
    if known:
        raise ValueError(
            f"Unmatched committed streams. Verify names, hashes and epochs: {list(known)}"
        )
    return offsets


def summarize(offsets):
    for p, s, pos, size in offsets:
        if pos == size:
            print(f"{p.name} pass={s.rsplit(':', 1)[1]} complete bytes={size}")
        elif pos == 0:
            print(f"{p.name} not started")
        else:
            with p.open("rb") as f:
                lines = 0
                while f.tell() < pos:
                    lines += f.read(min(1 << 20, pos - f.tell())).count(b"\n")
            print(f"{p.name} committed bytes={pos}/{size} next line={lines + 1}")


def prepare(source, out, files, epochs=1):
    """Open original read-only. Build in private temp folder and publish without overwrites."""
    import os
    import tempfile

    if epochs < 1 or out.exists() or out.is_symlink():
        raise ValueError("Use a fresh output path and a positive epoch count")
    sources = sources_for(files)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "copy.db"
        with closing(readonly(source)) as src, closing(sqlite3.connect(stage)) as dest:
            src.backup(dest)
            integrity(dest)
            import io

            saved = torch.load(
                io.BytesIO(
                    dest.execute("SELECT data FROM decoder WHERE id=1").fetchone()[0]
                ),
                weights_only=True,
                map_location="cpu",
            )
            last = dest.execute("SELECT max(id) FROM words").fetchone()[0]
            if (
                not last
                or saved["capacity"] <= last
                or saved["weights"]["words.weight"].shape[0] != saved["capacity"]
            ):
                raise ValueError("Stale decoder or incompatible word registry")
            del saved
            if enabled(dest):
                raise ValueError("Already upgraded. Resume the existing upgraded copy.")
            offsets = validate(dest, sources, epochs, bind=True)
            summarize(offsets)
            before = list(dest.execute("SELECT * FROM cursors ORDER BY stream"))
        memory = Memory(str(stage))
        try:
            db = memory.frequency.guard
            model = Learner(memory)
            if model.last_id >= model.words.num_embeddings:
                raise ValueError("Decoder vocabulary mismatch")
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            db.execute("BEGIN IMMEDIATE")
            try:
                initialize(
                    db,
                    json.dumps(
                        dict(files=[(p.name, h) for p, h in sources], cursors=before)
                    ),
                )
                model.upgrade()
                restored = Learner(memory)
                if any(
                    not torch.equal(t, restored.state_dict()[k])
                    for k, t in state.items()
                ):
                    raise ValueError("Weights changed in upgrade")
                if before != list(db.execute("SELECT * FROM cursors ORDER BY stream")):
                    raise ValueError("Cursor changed in upgrade")
                db.commit()
            except BaseException:
                db.rollback()
                raise
            integrity(db)
            print(
                f"Checked {len(state)} original tensors, width={model.width}, depth={len(model.blocks)}, words={model.last_id}"
            )
        finally:
            memory.close()
        # Atomic create-if-absent on local NTFS/Linux. Both paths share the output filesystem.
        os.link(stage, out)
    print(f"Prepared {out.resolve()}. Keep the original backup.")


def index_prefix(db, sources, epochs=1, batch=1000):
    """Replay only committed *pre-upgrade* text to the ledger, never the decoder."""
    if not enabled(db) or batch < 1:
        raise ValueError("Upgrade a copy first and choose a positive batch size")
    offsets = validate(db, sources, epochs, bind=True)
    origin = json.loads(db.execute("SELECT origin FROM reasoning_meta").fetchone()[0])
    saved = dict(origin["cursors"])
    # Order matters for revisions. Never append historic corrections after new events.
    if list(db.execute("SELECT * FROM cursors ORDER BY stream")) != [
        tuple(x) for x in origin["cursors"]
    ]:
        raise ValueError("Index the prefix before continuing training")
    db.execute(
        "CREATE TABLE IF NOT EXISTS indexed_prefix(stream TEXT PRIMARY KEY,pos INTEGER)"
    )
    for path, stream, _, _ in offsets:
        limit = saved.get(stream, 0)
        while True:
            db.execute("BEGIN IMMEDIATE")
            try:
                if list(db.execute("SELECT * FROM cursors ORDER BY stream")) != [
                    tuple(x) for x in origin["cursors"]
                ]:
                    raise ValueError("Trainer has advanced. Stop concurrent indexing.")
                row = db.execute(
                    "SELECT pos FROM indexed_prefix WHERE stream=?", (stream,)
                ).fetchone()
                pos = row[0] if row else 0
                if pos == limit:
                    db.rollback()
                    break
                if not 0 <= pos < limit:
                    raise ValueError("Invalid index progress")
                with path.open("rb") as f:
                    f.seek(pos)
                    for _ in range(batch):
                        start = f.tell()
                        if start == limit:
                            break
                        raw = f.readline()
                        if not raw or f.tell() > limit:
                            raise ValueError("Truncated prefix")
                        ingest(db, raw, path.suffix.lower() == ".jsonl", stream, start)
                    db.execute(
                        "INSERT OR REPLACE INTO indexed_prefix VALUES (?,?)",
                        (stream, f.tell()),
                    )
                db.commit()
            except BaseException:
                db.rollback()
                raise


def assert_index_complete(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='indexed_prefix'").fetchone():
        metadata = json.loads(
            db.execute("SELECT origin FROM reasoning_meta").fetchone()[0]
        )
        indexed = dict(db.execute("SELECT stream,pos FROM indexed_prefix"))
        for stream, pos in metadata["cursors"]:
            if (
                any(stream.startswith(p + ":" + h + ":") for p, h in metadata["files"])
                and indexed.get(stream, 0) != pos
            ):
                raise ValueError("Finish interrupted prefix indexing before training")
