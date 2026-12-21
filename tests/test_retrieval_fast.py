"""Compare both hops with exhaustive score and tuple ordering."""
from contextlib import closing
from unittest import TestCase

import torch

from aria.learning import Learner
from aria.memory import Memory


class RetrievalParity(TestCase):
    def test_fused_ranking_matches_exhaustive_paths(self):
        with closing(Memory(":memory:")) as memory, memory.batch("data", 0, 1):
            memory.frequency.encode([f"t{i}" for i in range(4500)])
            memory.add_edges((1, i, (-1.) ** i) for i in range(1, 1501))
            memory.add_edges((2, i, 1.) for i in range(1, 19))
            memory.add_edges((i, 1, 1.) for i in range(3, 18))
            memory.link(2, 6, "bridge")
            memory.link(2, 6, "inhibits")
            memory.link(6, 6, "inhibits")
            net = Learner(memory, blocks=2)
            with torch.no_grad():
                net.words.weight[:, 0] = torch.arange(net.words.num_embeddings) % 11
            context = torch.zeros(net.width)
            context[0] = 1

            def exhaustive(prefixes):
                candidates = []
                for nodes, relations in prefixes:
                    ids, types = memory.retrieval_edges(nodes[-1])
                    for dest, kind in zip(ids.tolist(), types.tolist()):
                        if dest not in nodes:
                            label = ("sequence", "inhibits", "bridge")[kind]
                            path = (nodes + (dest,), relations + (label,))
                            candidates.append((float(scores[dest]), path))
                return [p for _, p in sorted(candidates, reverse=True)[:budget]]

            for anchors in ((4500,), (2, 3, 4, 6), (1, 2, 4500)):
                for budget in (1, 8, 35):
                    for query in (context, torch.zeros_like(context)):
                        scores = net.words.weight.detach() @ query
                        first = exhaustive([((n,), ()) for n in anchors])
                        expected = first + exhaustive(first)
                        for local in (True, False):
                            got = net.retrieve(anchors, query, budget, local=local)
                            self.assertEqual(got, expected)
