"""Numerical, graph-ordering and checkpoint checks for the R5 stream engine."""

import math
from contextlib import closing
from unittest import TestCase, skipUnless

import numpy as np
import torch

from aria.learning import END, Learner
from aria.learning.rank import _insert, _kernel, ranked_paths
from aria.learning.scan import scan
from aria.memory import Memory
from aria.reasoning import initialize


class StreamTests(TestCase):
    def test_scan_against_autograd(self):
        torch.manual_seed(17)
        with closing(Memory(":memory:")) as mem, mem.batch("sample", 0, 1):
            initialize(mem.frequency.guard, "{}")
            model = Learner(mem, blocks=2).double()
            with torch.no_grad():
                model.history_gain.fill_(0.35)
                model.reasoner.context.out_proj.weight.normal_(std=0.1)
            cell = model.blocks[0].sequence
            for n, m in ((1, 0), (7, 0), (1, 13), (32, 35)):
                x, past, initial = (torch.randn(size, dtype=torch.double, requires_grad=True)
                                    for size in ((n, 32), (m, 32), (32,)))
                got = scan(model, x, past, initial)
                previous = initial
                words, states = [], []
                for word in x:
                    history = torch.cat([past, *[s[None] for s in states]])
                    if len(history):
                        attention = (history @ word / math.sqrt(32)).softmax(0)
                        word = word + model.history_gain * (attention @ history)
                        word = model.reasoner.attend(word, history)
                    words.append(word)
                    previous = cell(word, previous)
                    states.append(previous)
                expected = torch.stack(words), torch.stack(states)
                torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-10)
                params = (x, past, initial, model.history_gain, *cell.parameters(),
                          *model.reasoner.context.parameters())
                upstream = tuple(torch.randn_like(t) for t in expected)
                actual = torch.autograd.grad(got, params, upstream)
                grads = torch.autograd.grad(expected, params, upstream, allow_unused=True)
                for value, ref in zip(actual, grads):
                    torch.testing.assert_close(value, torch.zeros_like(value) if ref is None else ref,
                                               rtol=1e-8, atol=1e-10)

    def test_ranking_exact_with_cycles_signs_and_cutoff_ties(self):
        rng = np.random.default_rng(23)
        with closing(Memory(":memory:")) as mem, mem.batch("sample", 0, 1):
            mem.frequency.encode([f"w{i}" for i in range(160)])
            model = Learner(mem, blocks=2)
            mem.add_edges((a, b, (-1.) ** b) for a in range(1, 16) for b in range(1, 101))
            for a in range(1, 16):
                mem.link(1, a, "inhibits")
                mem.link(1, a, "bridge")
            for anchors in ((), (151,), (1,), (2, 13, 1, 3)):
                for scores in (np.ones(161, np.float32), rng.integers(0, 4, 161).astype(np.float32),
                               rng.standard_normal(161).astype(np.float32)):
                    scores[16:101] = -np.inf
                    expected = model.retrieve(anchors, None, _scores=scores)
                    for insert in (_insert, _kernel()):
                        if insert is not None:
                            self.assertEqual(ranked_paths(mem, anchors, scores, insert), expected)

    def compare(self, devices):
        def run(engine):
            torch.manual_seed(42)
            with closing(Memory(":memory:")) as mem, mem.batch("data", 0, 1):
                initialize(mem.frequency.guard, "{}")
                mem.frequency.encode(["a", "b", "not", "c", END] + [f"w{i}" for i in range(58)])
                model = Learner(mem, blocks=2, devices=devices)
                model.engine = engine
                model.spelling_ready = True
                # First unknown expands the vocabulary. The next unknown requires
                # a partial flush, with live history across the spelling objective.
                words = ["a", "c", "a", "not", "c", "b", "new", "a", "second", "b", "a", END]
                results = [model.train_document(words, window=w) for w in (32, 4, 1)]
                model.save()
                saved = Learner(mem, devices=devices)
                graph = [sorted(model.db.execute("SELECT * FROM " + t))
                         for t in ("edges", "relations", "words", "graph_clock")]
                return results, graph, {k: v.cpu() for k, v in saved.state_dict().items()}

        legacy, graph, weights = run("window")
        current, new_graph, updated = run("stream")
        self.assertEqual(graph, new_graph)
        for (loss, n), (v, m) in zip(legacy, current):
            self.assertEqual(n, m)
            self.assertAlmostEqual(loss/n, v/m, delta=2e-5)
        torch.testing.assert_close(weights, updated, rtol=5e-5, atol=6e-6)

    def test_cpu(self):
        self.compare(["cpu"])

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        self.compare(["cuda:0"])

    @skipUnless(torch.cuda.device_count() >= 2, "Two CUDA devices required")
    def test_two_gpus(self):
        self.compare(["cuda:0", "cuda:1"])
