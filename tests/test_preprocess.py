import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocess import (
    CATEGORICAL_COLS, DROP_COLS, FEATURE_COLS,
    load_and_clean, split_data,
)


class PreprocessTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        n = 731
        df = pd.DataFrame({
            "instant": range(1, n + 1),
            "dteday": pd.date_range("2011-01-01", periods=n).astype(str),
            "season": [i % 4 + 1 for i in range(n)],
            "yr": [int(i >= 365) for i in range(n)],
            "mnth": [i % 12 + 1 for i in range(n)],
            "holiday": [0] * n,
            "weekday": [i % 7 for i in range(n)],
            "workingday": [int(i % 7 < 5) for i in range(n)],
            "weathersit": [i % 3 + 1 for i in range(n)],
            "temp": [0.5] * n,
            "atemp": [0.5] * n,
            "hum": [0.6] * n,
            "windspeed": [0.2] * n,
            "casual": [10] * n,
            "registered": list(range(n)),
            "cnt": [10 + i for i in range(n)],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "day.csv"
            df.to_csv(path, index=False)
            X, y = load_and_clean(path)
            legacy = pd.get_dummies(
                df.drop(columns=DROP_COLS),
                columns=CATEGORICAL_COLS, drop_first=True, dtype=int,
            )
            pd.testing.assert_frame_equal(X, legacy.drop(columns=["cnt"]))
            pd.testing.assert_series_equal(y, legacy["cnt"])
            self.assertEqual(list(X.columns), FEATURE_COLS)
            train, test, _, _ = split_data(X, y)
            self.assertEqual(train.shape, (584, 28))
            self.assertEqual(test.shape, (147, 28))


if __name__ == "__main__":
    unittest.main()
