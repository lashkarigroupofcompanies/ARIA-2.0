"""Correctness checks for the transaction-local word/coordinate cache."""
from contextlib import closing
from unittest import TestCase

from aria.memory import Memory


class GraphFast(TestCase):
    def test_cache_rollback_and_id_reuse(self):
        with closing(Memory(":memory:")) as mem:
            f = mem.frequency
            with self.assertRaises(InterruptedError), mem.batch("x", 0, 1):
                idx = f.encode(["lost"])[0]
                self.assertEqual(f.lookup("lost"), idx)
                f.update_position(idx, 9, 10, 11)
                self.assertEqual(f.position(idx), (9, 10, 11))
                raise InterruptedError()
            with mem.batch("x", 0, 1):
                self.assertIsNone(f.lookup("lost"))
                self.assertEqual(f.encode(["new"]), [idx])
                self.assertNotEqual(f.position(idx), (9, 10, 11))
                f.update_position(idx, -1, 1, 0)
                self.assertEqual(f.position(idx), (-1, 1, 0))
            f.guard.execute("UPDATE words SET x=5 WHERE id=?", (idx,))
            with mem.batch("x", 1, 2):
                self.assertEqual(f.position(idx), (5, 1, 0))

    def test_small_edge_sign_zero_relation_and_archive(self):
        with closing(Memory(":memory:")) as mem, mem.batch("x", 0, 1):
            a, b, c = mem.frequency.encode(["a", "b", "c"])
            mem.link(a, b, "bridge")
            mem.add_edges([(a, b, -1.0)])
            for expected in ([1, 2], [2], [0, 2]):
                self.assertEqual(mem.retrieval_edges(a)[1].tolist(), expected)
                mem.observe(a, b)
            self.assertEqual(list(mem.neighbours(a)), [(b, 2.0)])
            mem.observe(a, c)
            mem.observe(a, b)
            mem.prune(inactive_after=1)
            self.assertEqual(list(mem.neighbours(a)), [(b, 3.0)])
            mem.retrieval_edges(a)
            mem.observe(a, c)
            self.assertEqual(list(mem.neighbours(a)), [(b, 3.0), (c, 2.0)])
            self.assertEqual(mem.retrieval_edges(a)[0].tolist(), [b, c, b])
