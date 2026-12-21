import contextlib
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

import run
from aria.learning import Learner, tokenize
from aria.memory import Memory
from aria.reasoning import Evidence
from aria.reasoning.checkpoint import (
    assert_index_complete,
    digest,
    index_prefix,
    prepare,
    sources_for,
)
from aria.reasoning.training import ingest


class Resume(TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = self.root / "source.db"
        self.copy = self.root / "new.db"
        self.corpus = self.root / "test.txt"
        self.rows = [
            (s + "\r\n").encode()
            for s in (
                "Zoë holds Red.",
                "Red opens East.",
                "Zoë lives in Surat.",
                "Zoë moved to Pune.",
                "Mira holds Gold.",
                "Gold opens West.",
            )
        ]
        self.corpus.write_bytes(b"".join(self.rows))
        self.sources = sources_for([self.corpus])
        self.key = "test.txt:" + digest(self.corpus) + ":0"
        self.start = sum(map(len, self.rows[:2]))
        with contextlib.closing(Memory(str(self.old))) as m:
            a = Learner(m, blocks=2)
            with m.batch(self.key, 0, self.start):
                for row in self.rows[:2]:
                    a.train_document(run.record(row, False))
                a.save()
        self.original = digest(self.old)
        self.upgrade(self.copy)

    def tearDown(self):
        self.assertEqual(self.original, digest(self.old))

    def upgrade(self, db):
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(self.old, db, [self.corpus])

    @contextlib.contextmanager
    def model(self, db):
        with contextlib.closing(Memory(str(db))) as m:
            yield Learner(m)

    def train(self, path):
        with (
            mock.patch.object(
                sys,
                "argv",
                [
                    "run.py",
                    "--db",
                    str(path),
                    "train",
                    "--reasoning",
                    "--batch-lines",
                    "2",
                    str(self.corpus),
                ],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.main()

    def test_upgrade_identity(self):
        with self.model(self.copy) as new, self.model(self.old) as old:
            for table in (
                "words",
                "edges",
                "relations",
                "cursors",
                "single_use",
                "dormant_edges",
                "graph_clock",
            ):
                self.assertEqual(
                    list(old.db.execute("select * from " + table)),
                    list(new.db.execute("select * from " + table)),
                )
            self.assertTrue(new.enhanced)
            for k, t in old.state_dict().items():
                self.assertTrue(torch.equal(t, new.state_dict()[k]), k)
            with torch.no_grad():
                a = b = None
                for token in tokenize("Zoë holds Red."):
                    idx = old.memory.frequency.lookup(token)
                    left, a, *_ = old.step(idx, a, token)
                    right, b, *_ = new.step(idx, b, token)
                    self.assertTrue(torch.equal(left, right))
            self.assertEqual(new.memory.offset(self.key), self.start)

    def test_index_no_replay(self):
        with self.model(self.copy) as new:
            db = new.db
            before = db.execute("select data from decoder").fetchone()
            for _ in range(2):
                index_prefix(db, self.sources, batch=1)
            self.assertEqual(before, db.execute("select data from decoder").fetchone())
            self.assertEqual(db.execute("select count(*) from episodes").fetchone()[0], 2)
            self.assertEqual(new.memory.offset(self.key), self.start)
            self.assertEqual(Evidence(db).ask("Which gate can Zoë open?")["answer"], "East")
        self.train(self.copy)
        with self.model(self.copy) as new:
            self.assertEqual(new.db.execute("select count(*) from episodes").fetchone()[0], 6)
            self.assertEqual(Evidence(new.db).ask("Where does Zoë live?")["answer"], "Pune")
            self.assertEqual(Evidence(new.db).ask("Which gate can Zoë open?")["answer"], "East")
            self.assertEqual(new.memory.offset(self.key), self.corpus.stat().st_size)
            with self.assertRaises(ValueError):
                index_prefix(new.db, self.sources)

    def test_guard_bad_sources(self):
        with self.assertRaises(ValueError):
            self.upgrade(self.copy)
        self.corpus.write_bytes(self.corpus.read_bytes() + b"changed\n")
        with self.assertRaises(ValueError):
            self.train(self.copy)
        with self.assertRaises(ValueError):
            self.upgrade(self.root / "wrong.db")
        self.assertFalse((self.root / "wrong.db").exists())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.train(self.root / "absent.db")
        self.assertFalse((self.root / "absent.db").exists())

    def test_partial_index_blocks_training(self):
        with self.model(self.copy) as new:
            calls = []

            def interrupt(*args, **kwargs):
                if calls:
                    raise KeyboardInterrupt
                calls.append(1)
                return ingest(*args, **kwargs)

            with (
                mock.patch("aria.reasoning.checkpoint.ingest", interrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                index_prefix(new.db, self.sources, batch=1)
            with self.assertRaises(ValueError):
                assert_index_complete(new.db)
            index_prefix(new.db, self.sources, batch=1)
            assert_index_complete(new.db)

    def test_resume_matches_uninterrupted(self):
        reference = self.root / "reference.db"
        import shutil

        shutil.copyfile(self.copy, reference)
        self.train(reference)
        original = Learner.save
        calls = []

        def fail(model):
            original(model)
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt

        with mock.patch.object(Learner, "save", fail), self.assertRaises(KeyboardInterrupt):
            self.train(self.copy)
        with self.model(self.copy) as part:
            self.assertEqual(part.memory.offset(self.key), sum(map(len, self.rows[:4])))
            self.assertEqual(part.db.execute("select count(*) from episodes").fetchone()[0], 2)
        self.train(self.copy)
        self.train(self.copy)
        with self.model(self.copy) as new, self.model(reference) as ref:
            for table in (
                "episodes",
                "words",
                "edges",
                "relations",
                "cursors",
                "graph_clock",
                "single_use",
            ):
                self.assertEqual(
                    list(new.db.execute("select * from " + table)),
                    list(ref.db.execute("select * from " + table)),
                )
            for key, v in ref.state_dict().items():
                self.assertTrue(torch.equal(v, new.state_dict()[key]), key)
            self.assertTrue(new.reasoner.context.out_proj.weight.abs().sum() > 0)
            self.assertEqual(new.db.execute("select count(*) from episodes").fetchone()[0], 4)

    def test_widen_and_reopen(self):
        with self.model(self.copy) as new:
            new.widen()
            with new.memory.batch("manual-width-test", 0, 1):
                new.save()
        self.train(self.copy)
        with self.model(self.copy) as model:
            self.assertEqual(model.width, 64)
            self.assertTrue(torch.isfinite(model.reasoner.context.out_proj.weight).all())
