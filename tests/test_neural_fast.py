"""Check deferred layers against the sequential training path."""
from contextlib import closing
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from aria.learning import Learner, END
from aria.learning.window import Window
from aria.memory import Memory
from aria.reasoning import initialize


class TailSequenceTests(TestCase):
    def check_device(self, devices):
        torch.set_num_threads(1)

        def run(defer):
            torch.manual_seed(124)
            with closing(Memory(":memory:")) as mem, patch.object(Window, "defer_tail", defer):
                with mem.batch("sample", 0, 1):
                    initialize(mem.frequency.guard, "{}")
                    mem.frequency.encode(["blue", "red", "green", "not", END])
                    model = Learner(mem, devices=devices, blocks=3)
                    keys = set(model.state_dict())
                    model.engine = "window"
                    model.spelling_ready = True
                    # Vary evidence sizes and force spelling and update boundaries.
                    words = ["red", "blue", "red", "new", "green", "red", "not",
                             "green", "red", "another", "red", "blue", "green", END]
                    values = [model.train_document(words, window=w) for w in (6, 4, 1)]
                    self.assertEqual(keys, set(model.state_dict()))
                    model.save()
                    restored = Learner(mem, devices=devices)
                    return values, {k: v.cpu() for k, v in restored.state_dict().items()}

        baseline, weights = run(False)
        optimized, actual = run(True)
        for (val, count), (expected, n) in zip(optimized, baseline):
            self.assertEqual(count, n)
            self.assertAlmostEqual(val / count, expected / n, delta=2e-5)
        for key in weights:
            torch.testing.assert_close(actual[key], weights[key], atol=6e-6, rtol=5e-5, msg=key)

    def test_cpu_sequence(self):
        self.check_device(["cpu"])

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_single_gpu_sequence(self):
        self.check_device(["cuda:0"])

    @skipUnless(torch.cuda.device_count() >= 2, "Two CUDA devices required")
    def test_split_gpu_sequence(self):
        self.check_device(["cuda:0", "cuda:1"])
