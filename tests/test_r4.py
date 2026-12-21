import json, sqlite3, torch, unittest, io, sys
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from aria.memory import Memory
from aria.learning import Learner
from aria.query import Query
from aria.reasoning import Evidence, initialize
from aria.reasoning.checkpoint import digest
from aria.reasoning.heads import load
import run


class Combined(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(912)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.file = self.folder / "fresh.db"
        self.m = Memory(str(self.file))
        self.addCleanup(self.m.close)
        self.db = self.m.frequency.guard
        self.db.execute("BEGIN")
        initialize(self.db, "{}")
        self.net = Learner(self.m, blocks=2)
        self.net.save()
        self.db.commit()
        self.ev = Evidence(self.db)

    def feed(self, *items):
        for row in items:
            isjson = not isinstance(row, str)
            raw = ((json.dumps(row) if isjson else row) + "\n").encode()
            pos = self.m.offset("input")
            with self.m.batch("input", pos, pos + len(raw)):
                self.net.train_record(raw, "input", pos, jsonl=isjson)
                self.net.save()

    def ask(self, q, **kw):
        return Query(self.net).answer(q, trace=True, **kw)

    def test_six_steps_and_reversal(self):
        self.feed(
            "Nia reports to Dev. Mira mentors Dev. Tara coaches Mira.",
            "Tara reports to Jay. Jay reports to Bo. Bo reports to Pia.",
        )
        r = self.ask(
            "Who is the manager of the manager of the manager of the coach of the mentor of the manager of Nia?"
        )
        self.assertEqual((r["answer"], len(r["trace"])), ("Pia", 6))
        self.assertEqual(
            self.ask("Who is Nia's manager's mentor's coach?")["answer"], "Tara"
        )
        self.assertFalse(self.ask("Who is the mentor of Mira?")["answer"])
        self.assertEqual(
            self.ask("Starting with Nia, find the manager then the mentor.")["answer"],
            "Mira",
        )

    def test_sparse_protected_updates_and_reload(self):
        self.feed("Priya lives in Surat. Mira holds a key.")
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        old = self.net.last_id
        self.feed("Correction: Priya lives in New Delhi.")
        for k, v in self.net.state_dict().items():
            if k == "words.weight":
                self.assertTrue(torch.equal(v[: old + 1], before[k][: old + 1]))
            else:
                self.assertTrue(torch.equal(v, before[k]), k)
        self.net = Learner(self.m)
        r = self.ask("Where does Priya live?")
        self.assertEqual(
            (r["answer"], r["decoder"]), ("New Delhi", "protected residual")
        )
        self.assertEqual(self.ask("Where did Priya live before?")["answer"], "Surat")
        self.assertEqual(self.ask("What does Mira hold?")["answer"], "key")
        self.assertEqual(
            self.ask("Where does Priya live?", max_tokens=1)["stop"], "limit"
        )

    def test_conflicts_older_and_expired_records(self):
        self.feed(
            {"fact": "Mira holds Gold.", "version": 4},
            {"fact": "Mira holds Jade.", "version": 2},
        )
        self.assertEqual(self.ask("What does Mira hold?")["answer"], "Gold")
        self.feed({"fact": "Mira holds Blue.", "version": 4})
        self.assertEqual(self.ask("What does Mira hold?")["stop"], "ambiguous")
        self.feed({"fact": "Mira holds Pink.", "version": 5, "expires": 1})
        self.assertEqual(self.ask("What does Mira hold?")["stop"], "expired")
        self.feed({"fact": "Mira holds Peach.", "version": 6})
        self.assertEqual(self.ask("What does Mira hold?")["answer"], "Peach")

    def test_independent_scopes_and_contradiction(self):
        self.feed(
            {"fact": "Ari owns Wheat.", "scope": "story"},
            "Ari owns Copper.",
            "Ari does not own Copper.",
        )
        self.assertEqual(
            self.ask("What does Ari own?", scope="story")["answer"], "Wheat"
        )
        self.assertEqual(self.ask("What does Ari own?")["stop"], "conflict")

    def test_retract_only_specific_value(self):
        self.feed("Pia coaches Isha. Nia coaches Isha. Nia no longer coaches Isha.")
        self.assertEqual(self.ask("Who is the coach of Isha?")["answer"], "Pia")

    def test_multiword_and_ambiguity(self):
        self.feed("We store mist blue paper lanterns.")
        self.assertEqual(
            self.ask("What is stored?")["answer"], "mist blue paper lanterns"
        )
        self.feed("We store red shoes.")
        self.assertEqual(self.ask("What is stored?")["stop"], "ambiguous")

    def test_contrasting_demonstrations(self):
        self.feed(
            "Nia reports to Tom. Pia reports to Liv. Dev reports to Bo. Tara mentors Bo.",
            {"question": "Who is the chief of Nia?", "answer": "Tom"},
        )
        self.assertFalse(self.ev.ask("Who is the chief of Dev?")["answer"])
        self.feed({"question": "Who is the chief of Pia?", "answer": "Liv"})
        r = self.ask("Who is the mentor of the chief of Dev?")
        self.assertEqual(r["answer"], "Tara")
        self.assertEqual(r["method"], "composed learned cues")

    def test_atomic_failure(self):
        self.feed("Mira holds Gold.")
        count = self.db.execute(
            "SELECT count(*) FROM episode_info WHERE patch IS NOT NULL"
        ).fetchone()[0]
        start = self.m.offset("input")
        with (
            self.assertRaises(KeyboardInterrupt),
            self.m.batch("input", start, start + 10),
        ):
            self.net.train_record(b"Correction: Mira holds Ruby.", "input", start)
            self.net.save()
            raise KeyboardInterrupt()
        self.net = Learner(self.m)
        self.assertEqual(self.ask("What does Mira hold?")["answer"], "Gold")
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM episode_info WHERE patch IS NOT NULL"
            ).fetchone()[0],
            count,
        )
        self.assertEqual(self.m.offset("input"), start)

    def test_bad_scope_or_version_rolled_back(self):
        for row in (
            {"fact": "Pia owns Gold.", "version": -1},
            {"fact": "Pia owns Gold.", "scope": ""},
            {"fact": "Pia owns Gold. Bad."},
        ):
            with self.assertRaises(ValueError):
                self.feed(row)
        self.assertEqual(self.m.offset("input"), 0)

    def test_readers_rng_isolated(self):
        load.cache_clear()
        state = torch.random.get_rng_state()
        load("clauses")
        load("spans")
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_part1_tensor_expansion(self):
        d = torch.load(
            io.BytesIO(self.db.execute("SELECT data FROM decoder").fetchone()[0]),
            weights_only=True,
        )
        weights = d["weights"]
        keys = [
            "reasoner.relation.weight",
            "reasoner.predicate.weight",
            "reasoner.predicate.bias",
        ]
        for k in keys:
            weights[k] = weights[k][:10].clone()
        f = io.BytesIO()
        torch.save(d, f)
        self.db.execute("UPDATE decoder SET data=?", (f.getvalue(),))
        net = Learner(self.m)
        for k in keys:
            self.assertTrue(torch.equal(weights[k], net.state_dict()[k][:10]))

    def test_cli_fresh_repeat_and_append(self):
        db = self.folder / "cli.db"
        txt = self.folder / "test.txt"
        txt.write_text("Isha lives in Prague.\n")
        update = self.folder / "updates.jsonl"
        update.write_text('{"fact":"Isha lives in New Delhi.","version":5}\n')

        def cli(*opts):
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "run.py",
                        "--db",
                        str(db),
                        "train",
                        "--reasoning",
                        *map(str, opts),
                    ],
                ),
                redirect_stdout(io.StringIO()),
            ):
                run.main()

        cli("--fresh", txt)
        cli(txt, update)
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(
                Evidence(conn).ask("Where does Isha live?")["answer"], "New Delhi"
            )
            snapshot = conn.execute("SELECT * FROM episodes").fetchall()
        cli(txt, update)
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(
                snapshot, conn.execute("SELECT * FROM episodes").fetchall()
            )
        h = digest(db)
        with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
            cli("--fresh", txt)
        self.assertEqual(h, digest(db))
