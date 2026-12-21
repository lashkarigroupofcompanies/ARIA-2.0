"""Register ordered, already-tokenized input in ARIA's word registry."""

import hashlib
import math
import sqlite3
import struct


class Frequency:
    def __init__(self, guard: sqlite3.Connection):
        """Use a caller-owned Guard database and its transaction boundary."""
        self.guard = guard
        self._ids = self._positions = None
        guard.execute(
            "CREATE TABLE IF NOT EXISTS words ("
            "id INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL, "
            "x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL)"
        )

    def _begin_batch(self):
        # Memory.batch holds a write lock. Never carry IDs or coordinates
        # over the commit / rollback boundary, where IDs may be re-used.
        self._ids = {}
        self._positions = {}

    def _end_batch(self):
        self._ids = self._positions = None

    def position(self, word_id: int) -> tuple[float, float, float]:
        """Read the latest coordinates using the permanent word ID."""
        if self._positions is not None:
            cached = self._positions.get(word_id)
            if cached is not None:
                return cached
        row = self.guard.execute(
            "SELECT x, y, z FROM words WHERE id = ?", (word_id,)
        ).fetchone()
        if row is None:
            raise KeyError(word_id)
        if self._positions is not None and len(self._positions) < 16384:
            self._positions[word_id] = tuple(row)
        return tuple(row)

    def update_position(self, word_id: int, x: float, y: float, z: float) -> None:
        """Store training's coordinates within the caller's transaction."""
        if not all(math.isfinite(axis) for axis in (x, y, z)):
            raise ValueError("Coordinates must be finite")
        updated = self.guard.execute(
            "UPDATE words SET x = ?, y = ?, z = ? WHERE id = ?", (x, y, z, word_id)
        )
        if self._positions is not None:
            self._positions.pop(word_id, None)
        if updated.rowcount == 0:
            raise KeyError(word_id)

    def encode(self, tokens):
        """Return one ID per occurrence, preserving spelling, order and repeats."""
        return [word_id for batch in self.encode_batches(tokens) for word_id in batch]

    def lookup(self, token: str):
        """Find an existing token without registering a query as training data."""
        if self._ids is not None:
            cached = self._ids.get(token)
            if cached is not None:
                return cached
        row = self.guard.execute("SELECT id FROM words WHERE token = ?", (token,)).fetchone()
        if row is None:
            return None
        if self._ids is not None and len(self._ids) < 16384 and isinstance(token, str) and len(token) <= 128:
            self._ids[token] = row[0]
        return row[0]

    def encode_batches(self, tokens, batch_size=4096):
        """Yield bounded lists of IDs, caching repeated tokens within each batch."""
        if isinstance(tokens, (str, bytes)):
            raise TypeError("Pass a sequence of tokens, such as ['river', 'bank']")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        ids = []
        known = {}
        for token in tokens:
            if not isinstance(token, str) or not token:
                raise ValueError("Each token must be a nonempty string")
            word_id = known.get(token)
            if word_id is None:
                word_id = self.lookup(token)
            if word_id is None:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                position = [2 * n / 0xffffffff - 1 for n in struct.unpack(">III", digest[:12])]
                self.guard.execute(
                    "INSERT INTO words(token, x, y, z) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(token) DO NOTHING", (token, *position)
                )
                word_id = self.lookup(token)
            known[token] = word_id
            ids.append(word_id)
            if len(ids) == batch_size:
                yield ids
                ids = []
                known.clear()
        if ids:
            yield ids
