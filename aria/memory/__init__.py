"""Disk-backed directed graph. One transaction owns each training batch."""

from contextlib import contextmanager
from collections import OrderedDict
import numpy as np
import math
import sqlite3

from ..frequency import Frequency


_UPSERT = (
    "INSERT INTO edges VALUES (?, ?, ?) ON CONFLICT(source, target) "
    "DO UPDATE SET weight = edges.weight + excluded.weight"
)
_CACHE_LIMIT = 32 * 1024**2


class Memory:
    def __init__(self, path):
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._db = sqlite3.connect(path, isolation_level=None, timeout=30)
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self.frequency = Frequency(self._db)
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS edges (
                    source INTEGER NOT NULL REFERENCES words(id),
                    target INTEGER NOT NULL REFERENCES words(id),
                    weight REAL NOT NULL CHECK (abs(weight) <= 1.7976931348623157e308),
                    PRIMARY KEY (source, target)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS cursors (
                    stream TEXT PRIMARY KEY, next_offset INTEGER NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS relations (
                    source INTEGER NOT NULL REFERENCES words(id),
                    target INTEGER NOT NULL REFERENCES words(id),
                    kind TEXT NOT NULL CHECK(kind IN ('inhibits','bridge')),
                    PRIMARY KEY(source,target,kind)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS graph_clock (
                    id INTEGER PRIMARY KEY, tick INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS single_use (
                    source INTEGER, target INTEGER, tick INTEGER NOT NULL,
                    PRIMARY KEY(source,target)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS single_use_age ON single_use(tick);
                CREATE TABLE IF NOT EXISTS dormant_edges (
                    source INTEGER, target INTEGER, weight REAL NOT NULL,
                    PRIMARY KEY(source,target)
                ) WITHOUT ROWID;
            """)
        except BaseException:
            self.close()
            raise

    def _discard(self, source):
        item = self._cache.pop(source, None)
        if item is not None:
            self._cache_bytes -= item[2]

    def retrieval_edges(self, source):
        if source in self._cache:
            self._cache.move_to_end(source)
            return self._cache[source][:2]
        rows = self._db.execute("""SELECT * FROM (
                   SELECT target, CASE WHEN weight<0 THEN 1 ELSE 0 END
                   FROM edges WHERE source=? AND weight!=0 ORDER BY target
               )
               UNION ALL SELECT target, CASE kind WHEN 'inhibits' THEN 2 ELSE 3 END
               FROM relations WHERE source=?""", (source, source)).fetchall()
        ids = np.fromiter((r[0] for r in rows), np.int64, len(rows))
        types = np.fromiter((r[1] for r in rows), np.uint8, len(rows))
        # Keep the numeric/explicit boundary so inserts can preserve edge
        # order, including distinct relations pointing to the same target.
        numeric = len(ids)
        if numeric and types[-1] >= 2:
            numeric = int(np.argmax(types >= 2))
            types[numeric:] -= 1
        cost = ids.nbytes + types.nbytes + 512
        limit = _CACHE_LIMIT
        if self._db.in_transaction and cost <= limit:
            while self._cache_bytes + cost > limit:
                self._discard(next(iter(self._cache)))
            self._cache[source] = ids, types, cost, numeric
            self._cache_bytes += cost
        return ids, types

    def close(self):
        self._db.close()

    def offset(self, stream):
        row = self._db.execute(
            "SELECT next_offset FROM cursors WHERE stream = ?", (stream,)
        ).fetchone()
        return row[0] if row else 0

    @contextmanager
    def batch(self, stream, start, end):
        """Use a dataset-version/epoch stream key and half-open input offsets."""
        if not isinstance(stream, str) or not stream:
            raise ValueError("A stream key is required")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Expected integer offsets 0 <= start < end")
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self.frequency._begin_batch()
            if self.offset(stream) != start:
                raise ValueError("Batch start differs from the committed cursor")
            yield self
            self._db.execute(
                "INSERT INTO cursors VALUES (?, ?) ON CONFLICT(stream) "
                "DO UPDATE SET next_offset = excluded.next_offset", (stream, end)
            )
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise
        finally:
            self.frequency._end_batch()
            self._cache.clear()
            self._cache_bytes = 0

    def add_edges(self, updates):
        """Stream (source ID, target ID, signed weight delta) inside batch()."""
        if not self._db.in_transaction:
            raise RuntimeError("Edge updates require an active batch")

        def rows():
            for source, target, delta in updates:
                if not math.isfinite(delta):
                    raise ValueError("Edge delta must be finite")
                entry = self._cache.get(source)
                if entry is not None and (delta <= 0 or not np.any((entry[0] == target) & (entry[1] == 0))):
                    self._discard(source)
                yield source, target, delta

        self._db.executemany(_UPSERT, rows())

    def neighbours(self, source):
        """Iterate outgoing (target ID, weight) rows using the primary key."""
        return self._db.execute(
            "SELECT target, weight FROM edges WHERE source = ? ORDER BY target", (source,)
        )

    def link(self, source, target, kind):
        if not self._db.in_transaction:
            raise RuntimeError("Write relations inside a batch")
        self._discard(source)
        pairs = [(source, target, kind)]
        if kind == "bridge":
            self._discard(target)
            pairs.append((target, source, kind))
        self._db.executemany("INSERT OR IGNORE INTO relations VALUES (?,?,?)", pairs)

    def observe(self, source, target):
        """Reactivate archived evidence and track first observations for optional aging."""
        if not self._db.in_transaction:
            raise RuntimeError("Edge updates require an active batch")
        old = self._db.execute("DELETE FROM dormant_edges WHERE source=? AND target=? RETURNING weight",
                               (source,target)).fetchone()
        delta = 1. + (old[0] if old else 0.)
        if not math.isfinite(delta):
            raise ValueError("Edge delta must be finite")
        entry = self._cache.get(source)
        if entry is None or entry[3] < 128:
            # Single updates need neither a Python generator nor two vector
            # comparisons over all neighbours. Numeric IDs are sorted.
            if entry is not None:
                ids, types, _, numeric = entry
                at = int(ids[:numeric].searchsorted(target))
                if delta <= 0 or at == numeric or ids[at] != target or types[at] != 0:
                    self._discard(source)
            self._db.execute(_UPSERT, (source, target, delta))
        else:
            # A common token can have tens of thousands of outgoing edges.
            # Avoid rebuilding all those Python rows after seeing one new edge.
            ids, types, cost, numeric = entry
            at = int(ids[:numeric].searchsorted(target))
            exists = at < numeric and ids[at] == target
            self._discard(source)
            weight = self._db.execute(
                _UPSERT + " RETURNING weight", (source, target, delta)
            ).fetchone()[0]
            if weight == 0:
                return self._finish_observation(source, target)
            kind = int(weight < 0)
            if not exists:
                ids = np.insert(ids, at, target)
                types = np.insert(types, at, kind)
                numeric += 1
                cost = ids.nbytes + types.nbytes + 512
            elif types[at] != kind:
                types = types.copy()
                types[at] = kind
            if self._cache_bytes + cost <= _CACHE_LIMIT:
                self._cache[source] = ids, types, cost, numeric
                self._cache_bytes += cost
        self._finish_observation(source, target)

    def _finish_observation(self, source, target):
        self._db.execute("INSERT INTO graph_clock VALUES (1,1) ON CONFLICT(id) DO UPDATE SET tick=tick+1")
        self._db.execute("DELETE FROM single_use WHERE source=? AND target=?", (source,target))
        self._db.execute("""INSERT INTO single_use SELECT source,target,tick FROM edges,graph_clock
                            WHERE source=? AND target=? AND weight=1 AND graph_clock.id=1""", (source,target))

    def prune(self, threshold=0.05, *, inactive_after=None):
        """Prune weak signed numeric edges; preserve explicit relations and stable IDs."""
        if not self._db.in_transaction or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Prune inside a batch with a finite nonnegative threshold")
        self._cache.clear()
        self._cache_bytes = 0
        removed = self._db.execute("DELETE FROM edges WHERE abs(weight) < ?", (threshold,)).rowcount
        if inactive_after is not None:
            if inactive_after < 1:
                raise ValueError("inactive_after must be positive")
            cutoff = self._db.execute("SELECT coalesce(max(tick),0)-? FROM graph_clock", (inactive_after,)).fetchone()[0]
            self._db.execute("""INSERT OR REPLACE INTO dormant_edges
                SELECT s.source,s.target,e.weight FROM single_use s JOIN edges e USING(source,target)
                WHERE s.tick<=? AND e.weight=1""", (cutoff,))
            removed += self._db.execute("""DELETE FROM edges WHERE weight=1 AND (source,target)
                IN (SELECT source,target FROM single_use WHERE tick<=?)""", (cutoff,)).rowcount
            self._db.execute("DELETE FROM single_use WHERE tick<=?", (cutoff,))
        return removed
