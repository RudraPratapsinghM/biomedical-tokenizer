import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.mining.candidates import count_candidates, save_candidates


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--corpus", type=Path, required=True)
    A1.add_argument("--out", type=Path, required=True)
    A1.add_argument("--max-lines", type=int)
    A2 = A1.parse_args()
    with A2.corpus.open(encoding="utf-8", errors="replace") as A3:
        A4, A5, A6 = count_candidates(A3, max_lines=A2.max_lines)
    save_candidates(A2.out, A4, A5, A6)
    print(f"{len(A4)} candidates saved to {A2.out}")


if __name__ == "__main__":
    main()
