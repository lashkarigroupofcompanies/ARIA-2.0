import sqlite3
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from aria.reasoning.checkpoint import digest
from kaggle_part1 import NAMES, check_progress


class Kaggle(TestCase):
    def test_minimum_saved_progress(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            directory = Path(tmp)
            files = [directory / n for n in [*NAMES, *[str(i) + ".txt" for i in range(11)]]]
            for i, p in enumerate(files):
                p.write_bytes(b"x\n" * (180620 if i == 2 else 2))
            src = directory / "aria_2.db"
            with closing(sqlite3.connect(src, isolation_level=None)) as db:
                for name in [
                    "words",
                    "edges",
                    "relations",
                    "single_use",
                    "graph_clock",
                    "dormant_edges",
                ]:
                    db.execute(f"CREATE TABLE {name}(id INTEGER)")
                db.execute("CREATE TABLE decoder(id INTEGER)")
                db.execute("INSERT INTO decoder VALUES(1)")
                db.execute("CREATE TABLE cursors(stream TEXT,next_offset INTEGER)")
                for p in files[:2]:
                    db.execute("INSERT INTO cursors VALUES(?,4)", (p.name + ":" + digest(p) + ":0",))
                with self.assertRaisesRegex(ValueError, "predates"):
                    check_progress(src, files)
                db.execute(
                    "INSERT INTO cursors VALUES(?,?)",
                    (files[2].name + ":" + digest(files[2]) + ":0", 177536 * 2),
                )
                self.assertFalse(check_progress(src, files))
                db.execute("UPDATE cursors SET next_offset=3 WHERE next_offset=4")
                with self.assertRaisesRegex(ValueError, "boundary"):
                    check_progress(src, files)
