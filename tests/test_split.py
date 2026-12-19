import unittest

import pandas as pd

from evaluate import split


class PublicationSplit(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "url": list("abcdef"), "timedelta": [10, 9, 8, 7, 5, 5],
            "shares": [500, 400, 300, 200, 100, 50], "num_imgs": range(6),
            "kw_avg_avg": range(6), "self_reference_max_shares": range(6),
            "LDA_00": range(6)
        })

    def test_keeps_days_together_and_excludes_outcomes(self):
        old, recent, features, cutoff = split(self.data.sample(frac=1, random_state=42))
        self.assertEqual(cutoff, 5)
        self.assertEqual(set(recent.url), {"e", "f"})
        self.assertGreater(old.timedelta.min(), recent.timedelta.max())
        self.assertEqual(features, ["num_imgs"])

    def test_repeated_url_is_rejected(self):
        self.data.loc[5, "url"] = "a"
        with self.assertRaises(ValueError):
            split(self.data)

    def test_single_day_is_rejected(self):
        with self.assertRaises(ValueError):
            split(self.data.assign(timedelta=5))
