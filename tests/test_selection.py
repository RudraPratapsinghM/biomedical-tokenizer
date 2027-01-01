import sys
import unittest
from pathlib import Path

A1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A1 / "src"))
from biomed_tokenizer.ranking.saved import load_candidates, rank_candidates
from biomed_tokenizer.ranking.hybrid import read_terms, select_hybrid, phrase_hash, protected_symbols


class TestSelection(unittest.TestCase):
    def test_rankings(self):
        A2 = load_candidates(A1 / "tests/fixtures/eligible_terms.tsv")
        for A3 in (100, 250, 500):
            for A4 in ("SAVED", "EBM"):
                A5 = read_terms(A1 / f"tests/fixtures/{A4}_top{A3}_terms.txt")
                self.assertEqual(rank_candidates(A2, A4.lower(), A3), A5)

    def test_frozen_hybrid(self):
        A2 = read_terms(A1 / "tests/fixtures/SAVED_top100_terms.txt")
        A3 = read_terms(A1 / "tests/fixtures/EBM_top100_terms.txt")
        A4 = select_hybrid(A2, A3)
        self.assertEqual(len(A4), 100)
        self.assertEqual(phrase_hash(A4), "788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93")
        self.assertEqual(len(set(protected_symbols(A4))), 100)


if __name__ == "__main__":
    unittest.main()
