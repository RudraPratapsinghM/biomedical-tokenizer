import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.ranking.ebm import FEATURE_COLUMNS, build_features, fit_ebm, load_ebm, score_pool


class TestEBM(unittest.TestCase):
    def setUp(self):
        self.A1 = pd.DataFrame({
            "term": ["alpha beta", "gamma", "delta"],
            "frequency": [100, 1, 10], "dispersion": [10, 1, 5],
            "domain_specificity": [0.2, 0.5, 0.1], "npmi": [0.3, np.nan, -0.2],
            "fragmentation_ratio": [1.4, 1.1, 2.0],
            "fragmentation_pieces": [3, 2, 4], "word_count": [2, 1, 1],
            "shape": ["glued", "reconstructed_hyphen", "reconstructed_charge"],
            "aggregate_label": [4, 2, 3], "agreement_tier": ["High", "Low", "High"],
        })

    def test_feature_schema_and_values(self):
        A1 = build_features(self.A1)
        self.assertEqual(tuple(A1.columns), FEATURE_COLUMNS)
        self.assertAlmostEqual(A1.loc[0, "log_frequency"], 2.0)
        self.assertEqual(A1.loc[1, "log_frequency"], 0)
        self.assertTrue(np.isnan(A1.loc[1, "npmi"]))
        self.assertEqual(A1["npmi_missing"].tolist(), [0, 1, 0])
        self.assertEqual(A1["shape_glued"].tolist(), [1, 0, 0])
        self.assertEqual(A1["shape_reconstructed_hyphen"].tolist(), [0, 1, 0])
        self.assertEqual(A1["shape_reconstructed_charge"].tolist(), [0, 0, 1])

    def test_score_and_ranks(self):
        class A1:
            def predict(self, A2):
                return 100 * A2["domain_specificity"].to_numpy()
        A2 = score_pool(self.A1, {"model": A1(), "features": list(FEATURE_COLUMNS)}, batch_size=2)
        self.assertEqual(A2["term"].tolist(), ["gamma", "alpha beta", "delta"])
        self.assertEqual(A2["ml_rank"].tolist(), [1, 2, 3])

    def test_missing_column(self):
        with self.assertRaises(KeyError):
            build_features(self.A1.drop(columns=["npmi"]))

    def test_untrusted_pickle_rejected(self):
        with self.assertRaisesRegex(ValueError, "trusted"):
            load_ebm("nonexistent.pkl")

    def test_weights_and_settings(self):
        class A1:
            def __init__(self, **A2):
                self.settings = A2
            def fit(self, A2, A3, sample_weight):
                self.features = A2
                self.target = A3
                self.weights = sample_weight
        import types
        with patch.dict(sys.modules, {"interpret": types.ModuleType("interpret"), "interpret.glassbox": types.ModuleType("interpret.glassbox")}):
            sys.modules["interpret.glassbox"].ExplainableBoostingRegressor = A1
            A2 = fit_ebm(self.A1)
        self.assertEqual(A2["model"].settings["interactions"], 10)
        self.assertEqual(A2["model"].settings["outer_bags"], 8)
        self.assertEqual(A2["model"].settings["inner_bags"], 0)
        self.assertEqual(A2["model"].settings["random_state"], 42)
        self.assertEqual(A2["model"].weights.tolist(), [1.0, 0.5, 1.0])
        self.assertEqual(A2["features"], list(FEATURE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
