"""Regression tests for scaling, categorical validation, and referral_curve in deep_ensemble.py."""
import unittest

import numpy as np
import pandas as pd

import deep_ensemble as de
from heart_disease import CATEGORICAL, NUMERIC


def _make_synthetic_df(n=40, constant_fbs=False):
    rng = np.random.default_rng(42)
    data = {
        "age": rng.integers(35, 75, n).astype(float),
        "sex": rng.integers(0, 2, n).astype(float),
        "cp": rng.choice(de.CODES["cp"], n).astype(float),
        "trestbps": rng.integers(100, 170, n).astype(float),
        "chol": rng.integers(150, 320, n).astype(float),
        "fbs": np.zeros(n, dtype=float) if constant_fbs else rng.integers(0, 2, n).astype(float),
        "restecg": rng.choice(de.CODES["restecg"], n).astype(float),
        "thalach": rng.integers(95, 190, n).astype(float),
        "exang": rng.integers(0, 2, n).astype(float),
        "oldpeak": rng.uniform(0, 4, n),
        "slope": rng.choice(de.CODES["slope"], n).astype(float),
        "ca": rng.integers(0, 4, n).astype(float),
        "thal": rng.choice(de.CODES["thal"], n).astype(float),
    }
    X = pd.DataFrame(data)[NUMERIC + CATEGORICAL]
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


class DeepEnsembleGuardsTests(unittest.TestCase):
    def test_constant_numeric_feature_produces_finite_predictions(self):
        X, y = _make_synthetic_df(n=40, constant_fbs=True)
        member = de.train_member(X, y, seed=42, max_epochs=5, patience=3)
        X_test = X.iloc[:4].copy()
        X_test.loc[X_test.index[0], "fbs"] = 1.0
        probs = de.predict_members([member], X_test)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))

    def test_unknown_or_missing_categorical_raises_value_error(self):
        X, _ = _make_synthetic_df(n=6)
        mean = X[NUMERIC].mean()
        std = X[NUMERIC].std()
        X_bad = X.copy()
        X_bad.loc[X_bad.index[0], "thal"] = 99.0
        with self.assertRaisesRegex(ValueError, "thal"):
            de.to_tensors(X_bad, mean, std)

        X_nan = X.copy()
        X_nan.loc[X_nan.index[1], "cp"] = np.nan
        with self.assertRaisesRegex(ValueError, "cp"):
            de.to_tensors(X_nan, mean, std)

    def test_referral_curve_handles_shuffled_series_and_bounds(self):
        y_arr = np.array([0, 1, 0, 1, 1, 0])
        p_arr = np.array([0.05, 0.92, 0.48, 0.55, 0.85, 0.12])
        idx = pd.Index([10, 20, 30, 40, 50, 60])
        y_ser = pd.Series(y_arr, index=idx)
        p_ser = pd.Series(p_arr, index=idx)
        fractions = [0.0, 0.5, 1.0]

        expected = de.referral_curve(y_arr, p_arr, [0.0, 0.5])
        actual = de.referral_curve(y_ser, p_ser, fractions)
        self.assertEqual(actual[:2], expected)
        self.assertTrue(np.isnan(actual[2]))

        with self.assertRaises(ValueError):
            de.referral_curve(y_arr, p_arr, [-0.1])
        with self.assertRaises(ValueError):
            de.referral_curve(y_arr, p_arr, [1.2])


if __name__ == "__main__":
    unittest.main()
