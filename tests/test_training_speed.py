"""Regression checks for spelling batching and transaction-local edge updates."""

from contextlib import closing
from unittest import TestCase
from unittest.mock import patch

import torch

from aria.learning import Learner
from aria.learning.spelling import Spelling
from aria.memory import Memory


class TrainingSpeed(TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)

    def test_independent_utf8_states_and_gradients(self):
        model = Spelling()
        words = ["a", "x\\x00y", "hello", "z" * 67, "caf\u00e9", "\u4e2d\u6587"]
        ref = torch.stack([model.encode(w) for w in words])
        batch = model.encode_many(words)
        actual = torch.stack([batch[w] for w in words])
        torch.testing.assert_close(actual, ref)
        params = [*model.bytes.parameters(), *model.sequence.parameters()]
        for a, b in zip(
            torch.autograd.grad(actual.square().sum(), params),
            torch.autograd.grad(ref.square().sum(), params),
        ):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    def test_reuse_stops_at_updates(self):
        with closing(Memory(":memory:")) as m, m.batch("x", 0, 1):
            words = ["a", "b", "c", "d", "e", "f", "g"]
            m.frequency.encode(words)
            net = Learner(m, blocks=2)
            net.spelling_ready = True
            net.engine = "window"
            with patch.object(net.spelling, "encode_many", wraps=net.spelling.encode_many) as calls:
                net.train_document(iter(words), window=3)
            self.assertEqual([list(c.args[0]) for c in calls.call_args_list],
                             [["a", "b"], ["d", "e", "f"]])

    def test_hot_node_order_sign_and_rollback(self):
        with closing(Memory(":memory:")) as m:
            def read():
                return tuple(a.tolist() for a in m.retrieval_edges(1))

            with m.batch("x", 0, 1):
                m.frequency.encode([str(i) for i in range(320)])
                m.add_edges((1, i, 1) for i in range(4, 310, 2))
                m.add_edges([(1, 5, -1), (1, 7, -0.5)])
                m.link(1, 9, "bridge")
                m.link(1, 9, "inhibits")
                read()
                for target in (2, 9, 319, 7, 12, 5, 5):
                    m.observe(1, target)
                    cached = read()
                    m._discard(1)
                    self.assertEqual(cached, read())
                    self.assertEqual(m._cache_bytes, m._cache[1][2])
                self.assertEqual(read()[0][-2:], [9, 9])
                self.assertEqual(sorted(read()[1][-2:]), [1, 2])
            saved = read()
            with self.assertRaises(InterruptedError), m.batch("x", 1, 2):
                read()
                m.observe(1, 11)
                self.assertIn(11, read()[0])
                raise InterruptedError
            self.assertEqual(m.offset("x"), 1)
            self.assertEqual(read(), saved)
