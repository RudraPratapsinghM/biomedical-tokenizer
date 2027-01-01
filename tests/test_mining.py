import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.mining.candidates import extract_candidates, count_candidates, prune_singletons
from biomed_tokenizer.mining.filters import build_lookups, npmi_pair, passes_edge_filter, fails_numeric_comparison_filter, filter_candidates
from biomed_tokenizer.mining.features import domain_specificity, score_npmi, fragmentation


class MiningTests(unittest.TestCase):
    def test_extraction(self):
        A1 = extract_candidates("<|title|> IL6 - TNF inhibits TNF +".split())
        self.assertIn(("il6-tnf", "reconstructed_hyphen"), A1)
        self.assertIn(("tnf+", "reconstructed_charge"), A1)
        self.assertNotIn(("<|title|>", "glued"), A1)
        self.assertNotIn(("-", "glued"), A1)

    def test_counts(self):
        A1, A2, A3 = count_candidates(["insulin resistance insulin resistance", "insulin resistance"], prune_every=None)
        self.assertEqual(A1["insulin resistance"], 3)
        self.assertEqual(A2["insulin resistance"], 2)
        self.assertEqual(A3["insulin resistance"], "glued")

    def test_numeric_filter(self):
        self.assertTrue(fails_numeric_comparison_filter(["greater", "than", "20"]))
        self.assertFalse(fails_numeric_comparison_filter(["glucose", "20"]))

    def test_npmi(self):
        A1 = [{"term":"in", "frequency":10,"shape":"glued"}, {"term":"vitro", "frequency":20,"shape":"glued"}, {"term":"in vitro", "frequency":8,"shape":"glued"}, {"term":"cell", "frequency":40,"shape":"glued"}]
        A2, A3, A4 = build_lookups(A1)
        self.assertAlmostEqual(npmi_pair("in", "vitro", A2, A3, A4), math.log((8/A4)/((10/A4)*(20/A4)))/(-math.log(8/A4)))
        self.assertTrue(math.isfinite(score_npmi("in vitro", "glued", A2, A3, A4)))
        self.assertTrue(math.isnan(score_npmi("loss of function", "glued", A2, A3, A4)))
        self.assertTrue(math.isnan(score_npmi("il-6", "reconstructed_charge", A2, A3, A4)))

    def test_domain(self):
        A1 = {"rare":1e-10,"common":1e-2}
        A2 = domain_specificity("rare common", "glued", 50, 1000, A1)
        A3 = math.log10(0.05 / math.sqrt(1e-12))
        self.assertAlmostEqual(A2, A3)

    def test_fragmentation(self):
        class A1:
            def encode(self, A2, out_type=str):
                return ["x", "y", "z"]
        self.assertEqual(fragmentation("in vitro", "glued", A1())["fragmentation_ratio"], 1.5)


if __name__ == "__main__":
    unittest.main()
