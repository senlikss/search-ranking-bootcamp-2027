import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import ndcg10


class TestMetric(unittest.TestCase):
    def keys(self, ids):
        return pd.DataFrame({"search_id": ["q"] * len(ids), "item_id": ids})

    def test_ideal(self):
        self.assertAlmostEqual(
            ndcg10(self.keys(["a", "b", "c"]), [0, 1, 3], [0, 1, 3]), 1
        )

    def test_reverse(self):
        self.assertAlmostEqual(
            ndcg10(self.keys(["a", "b", "c"]), [0, 1, 3], [3, 1, 0]),
            (1 / np.log2(3) + 3 / 2) / (3 + 1 / np.log2(3)),
        )

    def test_tie_lexicographic(self):
        self.assertAlmostEqual(
            ndcg10(self.keys(["b", "a"]), [3, 1], [0, 0]),
            (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3)),
        )

    def test_short(self):
        self.assertEqual(ndcg10(self.keys(["a"]), [3], [0]), 1)

    def test_zero_groups_excluded_and_equal_weight(self):
        keys = pd.DataFrame(
            {"search_id": ["z", "q", "q", "r"], "item_id": ["a", "a", "b", "a"]}
        )
        self.assertAlmostEqual(
            ndcg10(keys, [0, 0, 3, 1], [100, 2, 1, -1]), (1 / np.log2(3) + 1) / 2
        )

    def test_all_zero(self):
        self.assertTrue(np.isnan(ndcg10(self.keys(["a"]), [0], [1])))

    def test_top10(self):
        self.assertEqual(
            ndcg10(
                self.keys([f"{i:02}" for i in range(11)]),
                [0] * 10 + [3],
                np.arange(11)[::-1],
            ),
            0,
        )

    def test_linear_gain(self):
        self.assertAlmostEqual(
            ndcg10(self.keys(["a", "b"]), [1, 3], [2, 1]),
            (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3)),
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ndcg10(self.keys(["a"]), [1], [np.inf])

    def test_random_against_slow_reference(self):
        rng = np.random.default_rng(627)
        rows = []
        expected = []
        for q in range(30):
            n = int(rng.integers(1, 25))
            y = rng.choice([0, 1, 3], n)
            s = rng.integers(0, 5, n)
            ids = [f"{i:03}" for i in rng.permutation(n)]
            order = sorted(range(n), key=lambda i: (-s[i], ids[i]))[:10]
            ideal = sorted(y, reverse=True)[:10]
            den = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
            if den:
                expected.append(
                    sum(y[j] / np.log2(i + 2) for i, j in enumerate(order)) / den
                )
            rows.extend((str(q), ids[i], y[i], s[i]) for i in range(n))
        z = pd.DataFrame(
            rows, columns=["search_id", "item_id", "target", "score"]
        ).sample(frac=1, random_state=627)
        self.assertAlmostEqual(
            ndcg10(z, z.target, z.score), np.mean(expected), places=13
        )


if __name__ == "__main__":
    unittest.main()
