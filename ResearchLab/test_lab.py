import unittest
import numpy as np
from lab import models, search, systems
from run import run


class Checks(unittest.TestCase):
    def test_abstains(self):
        self.assertEqual(search.rank("zzzzzz"), [])

    def test_glossary(self):
        self.assertEqual(search.rank("pata", translate=True)[0][0], 8)

    def test_shift_does_not_wrap(self):
        x = np.ones((2, 64))
        for d, col in [(1, 0), (-1, -1)]:
            moved = models.shift(x, d).reshape(-1, 8, 8)
            self.assertEqual(moved[:, :, col].sum(), 0)
            self.assertEqual(moved.sum(), 112)

    def test_search_accounting(self):
        for hindi in (False, True):
            for metrics in search.evaluate(hindi).values():
                self.assertAlmostEqual(metrics["top1"]*20 + len(metrics["misses"]), 20)
                self.assertGreaterEqual(metrics["mrr"], metrics["top1"])

    def test_replay(self):
        self.assertEqual(systems.bandit(4), systems.bandit(4))

    def test_metrics(self):
        data = run(0)
        self.assertEqual(len(data), 8)
        for values in data.values():
            self.assertTrue(np.isfinite(list(values.values())).all())
        self.assertAlmostEqual(data["selective"]["coverage"]*450 +
                               data["selective"]["rejected"], 450)
        self.assertLess(data["edge"]["prototype_bytes"], data["edge"]["full_bytes"])
        for ap in data["graph"].values():
            self.assertTrue(0 <= ap <= 1)
