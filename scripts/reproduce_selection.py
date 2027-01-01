import argparse
import sys
from pathlib import Path

A1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A1 / "src"))
from biomed_tokenizer.ranking.saved import load_candidates, rank_candidates, write_terms
from biomed_tokenizer.ranking.hybrid import select_hybrid, phrase_hash


def main():
    A2 = argparse.ArgumentParser()
    A2.add_argument("--candidates", default=str(A1 / "tests/fixtures/eligible_terms.tsv"))
    A2.add_argument("--output", default=str(A1 / "examples/approved_100_terms.txt"))
    A3 = A2.parse_args()
    A4 = load_candidates(A3.candidates)
    A5 = rank_candidates(A4, "saved", 100)
    A6 = rank_candidates(A4, "ebm", 100)
    A7 = select_hybrid(A5, A6)
    write_terms(A7, A3.output)
    print("Selected phrases:", len(A7))
    print("SHA256:", phrase_hash(A7))
    print("Saved to:", A3.output)


if __name__ == "__main__":
    main()
