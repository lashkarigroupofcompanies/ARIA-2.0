"""Parity, safety and rollback checks for the accelerated trainer."""

import contextlib
import io
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
import run
from aria.learning import Learner, ASK, REPLY, END
from aria.learning.window import Window
from aria.memory import Memory
from aria.query import Query
from aria.reasoning import initialize


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def compare(self, documents, n=0, window=32, reasoning=True, wide=False):
        results = []
        for engine in ("reference", "window"):
            torch.manual_seed(803)
            with contextlib.closing(Memory(":memory:")) as memory:
                db = memory.frequency.guard
                with memory.batch("x", 0, 1):
                    if reasoning:
                        initialize(db, "{}")
                    if n:
                        memory.frequency.encode([f"t{i}" for i in range(n)])
                    net = Learner(memory, blocks=2)
                    if wide:
                        net.widen()
                    net.engine = engine
                    vals = [net.train_document(iter(doc), window) for doc in documents]
                    net.save()
                    state = {
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    }
                    rows = [
                        list(db.execute(f"SELECT * FROM {t} ORDER BY 1,2"))
                        for t in ("words", "edges", "relations", "single_use")
                    ]
                    results.append((vals, state, rows))
        (a, s, r), (b, t, u) = results
        self.assertEqual(r, u)
        self.assertEqual([v[1] for v in a], [v[1] for v in b])
        for (v, c), (w, _) in zip(a, b):
            self.assertAlmostEqual(v / max(c, 1), w / max(c, 1), delta=1e-5)
        for name in s:
            torch.testing.assert_close(s[name], t[name], atol=2e-6, rtol=2e-5, msg=name)

    def test_future_vocab_rows_excluded(self):
        w = torch.tensor([[1.0, 1.0], [3.0, 2.0], [100.0, 300.0]], requires_grad=True)
        x = torch.tensor([[2.0, 1.0], [0.0, 1.0]], requires_grad=True)
        win = Window()
        win.predict(x[0], 1, 2)
        win.predict(x[1], 2, 3)
        got = win.objective(w, [None, None])
        expected = F.cross_entropy(w[:2] @ x[0], torch.tensor(1)) + F.cross_entropy(
            w @ x[1], torch.tensor(2)
        )
        torch.testing.assert_close(got, expected)
        for ga, gb in zip(
            torch.autograd.grad(got, (w, x)), torch.autograd.grad(expected, (w, x))
        ):
            torch.testing.assert_close(ga, gb)

    def test_repeated_embedding_reads_sum_before_clipping(self):
        w = torch.ones(5, 3, requires_grad=True)
        win = Window()
        a = win.lookup(w, [1, 1, 3])
        b = win.lookup(w, [1, 4])
        (a.sum() + 2 * b.sum() + w.sum()).backward()
        win.merge(w)
        self.assertEqual(w.grad[:, 0].tolist(), [1.0, 5.0, 1.0, 2.0, 3.0])

    def test_unicode_and_vocab_capacity_growth(self):
        self.compare(
            [
                ["t3", "new", "नहीं", "नाम", "广州", "Zoë", "new", "t3", END],
                [ASK, "Zoë", "new", REPLY, "Zoë", END],
            ],
            n=62,
            window=5,
        )

    def test_empty_first_word_and_short_windows(self):
        self.compare(
            [[], ["solo"], [END], [ASK, "never", "north", REPLY, "yes", END]], window=1
        )

    def test_legacy_without_reasoning(self):
        self.compare(
            [["t1", "t2", "not", "t3", "t1", "t1", END]] * 3,
            n=64,
            window=3,
            reasoning=False,
        )

    def test_widen_and_spelling_reuse(self):
        self.compare(
            [["तुम", "तुम", "नहीं", "तुम", "me", "me", "me", "me", END]] * 2, wide=True
        )

    def test_sparse_graph_retrieval(self):
        self.compare(
            [["t1", "t2", "t1", "t3", "t4", "t1", "t4", "t2", END]] * 3, n=5000
        )

    def test_graph_ties_and_dense_fallback(self):
        with contextlib.closing(Memory(":memory:")) as m, m.batch("x", 0, 1):
            m.frequency.encode([f"t{i}" for i in range(4500)])
            model = Learner(m, blocks=2)
            m.link(1, 10, "bridge")
            m.link(1, 8, "inhibits")
            for first, last in [(1, 20), (20, 2300)]:
                m.add_edges((1, i, 1) for i in range(first, last))
                for ctx in [torch.zeros(32), torch.randn(32)]:
                    self.assertEqual(
                        model.retrieve([1, 8], ctx),
                        model.retrieve([1, 8], ctx, local=True),
                    )

    def test_window_restart_exact(self):
        # Two identical committed batches, with and without reloading in between.
        records = [
            b"Nia holds Gold. Gold opens West.",
            b"Correction: Nia holds Jade.",
            b"Jade opens East. Nia lives in Goa.",
        ]

        def simulate(reload):
            torch.manual_seed(512)
            with contextlib.closing(Memory(":memory:")) as m:
                for i, row in enumerate(records):
                    with m.batch("demo", i, i + 1):
                        if not i:
                            initialize(m.frequency.guard, "{}")
                            model = Learner(m, blocks=2)
                        elif reload:
                            model = Learner(m)
                        model.engine = "window"
                        model.train_record(row, "demo", i, window=3)
                        model.save()
                self.assertEqual(m.offset("demo"), 3)
                self.assertEqual(
                    Query(model).answer("Which gate can Nia open?")["answer"], "East"
                )
                return model.state_dict(), list(
                    model.db.execute("SELECT * FROM episode_info ORDER BY 1")
                )

        state, info = simulate(False)
        loaded, stored = simulate(True)
        self.assertEqual(info, stored)
        for k in state:
            self.assertTrue(torch.equal(state[k], loaded[k]), k)

    def test_automatic_switch_at_document_boundary(self):
        with contextlib.closing(Memory(":memory:")) as m, m.batch("train", 0, 1):
            m.frequency.encode([f"x{i}" for i in range(4095)])
            net = Learner(m, blocks=2)
            with patch.object(net, "step", wraps=net.step) as spy:
                net.train_document(["x1", "x2", "new", "x4"])
                self.assertTrue(
                    all(
                        call.kwargs.get("_batch") is None for call in spy.call_args_list
                    )
                )
                spy.reset_mock()
                net.train_document(["x1", "x2"])
                self.assertIsNotNone(spy.call_args.kwargs["_batch"])

    def test_fallback_reloads_clean_state(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "stream.txt"
            f.write_text(
                "Nia holds Red.\nRed opens East.\nMira owns Silver.\n", encoding="utf8"
            )
            original = Learner.train_record
            engines = []

            def inject(net, *args, **kwargs):
                result = original(net, *args, **kwargs)
                engines.append(net.engine)
                if len(engines) == 1:
                    raise torch.cuda.OutOfMemoryError("simulated training allocation")
                return result

            states = []
            for engine in ("reference", "window"):
                torch.manual_seed(688)
                path = Path(folder) / (engine + ".db")
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "run.py",
                            "--db",
                            str(path),
                            "train",
                            "--fresh",
                            "--reasoning",
                            "--engine",
                            engine,
                            str(f),
                        ],
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                    patch.object(
                        Learner,
                        "train_record",
                        inject if engine == "window" else original,
                    ),
                ):
                    run.main()
                with contextlib.closing(Memory(str(path))) as m:
                    model = Learner(m)
                    self.assertEqual(
                        Query(model).answer("Which gate can Nia open?")["answer"],
                        "East",
                    )
                    self.assertEqual(
                        model.db.execute("SELECT count(*) FROM episodes").fetchone()[0],
                        3,
                    )
                    states.append(model.state_dict())
            self.assertEqual(engines, ["window", "reference", "reference", "reference"])
            for k, v in states[0].items():
                self.assertTrue(torch.equal(v, states[1][k]), k)
