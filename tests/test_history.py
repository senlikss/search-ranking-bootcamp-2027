import sys, unittest
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import PastTargetStatistics, FoldStatistics


class TestHistory(unittest.TestCase):
    def data(self):
        return pd.DataFrame(
            {
                "day": [0, 1, 2, 3],
                "target": [1, 3, 0, 1],
                "item_id": ["a"] * 4,
                "category": [1] * 4,
                "location_id": [2] * 4,
                "query": ["тест"] * 4,
                "price": [10, 20, 30, 40],
            }
        )

    def test_current_and_future_labels_do_not_change_past_features(self):
        original = self.data()
        modified = original.copy()
        modified.loc[modified.day >= 1, "target"] = 999
        a = PastTargetStatistics().fit(original).transform(original.loc[[2]])
        b = PastTargetStatistics().fit(modified).transform(original.loc[[2]])
        pd.testing.assert_frame_equal(a, b)

    def test_embargo_excludes_previous_day(self):
        d = self.data()
        d.loc[1, "target"] = 1000
        a = PastTargetStatistics().fit(d).transform(d.loc[[2]])
        self.assertAlmostEqual(
            a.item_id_past_logcount.iloc[0], __import__("numpy").log(2), places=6
        )

    def test_empty_past_has_no_global_target_prior(self):
        d = self.data()
        z = PastTargetStatistics().fit(d).transform(d.loc[[0]])
        self.assertTrue((z.to_numpy() == 0).all())

    def test_unseen_frequency_and_validation_not_fitted(self):
        d = self.data()
        f = FoldStatistics().fit(d.iloc[:1])
        v = d.iloc[[1]].copy()
        v["item_id"] = "unknown"
        z = f.transform(v)
        self.assertEqual(z.item_id_logfreq.iloc[0], 0)


if __name__ == "__main__":
    unittest.main()
