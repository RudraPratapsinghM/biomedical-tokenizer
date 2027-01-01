import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.ranking.ebm import load_ebm, score_pool


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--pool", type=Path, required=True)
    A1.add_argument("--model", type=Path, required=True)
    A1.add_argument("--out", type=Path, required=True)
    A1.add_argument("--top", type=int, default=10000)
    A1.add_argument("--batch-size", type=int, default=100000)
    A2 = A1.parse_args()
    if A2.top <= 0:
        A1.error("--top must be positive")
    A3 = pd.read_csv(A2.pool, sep="\t", keep_default_na=False, na_values={"domain_specificity": [""], "npmi": [""]})
    A4 = score_pool(A3, load_ebm(A2.model, trusted=True), A2.batch_size)
    A2.out.parent.mkdir(parents=True, exist_ok=True)
    A4.to_csv(A2.out, sep="\t", index=False)
    A4.head(A2.top).to_csv(A2.out.with_name(A2.out.stem + "_top" + str(A2.top) + ".tsv"), sep="\t", index=False)
    print("Scored", len(A4), "candidates")


if __name__ == "__main__":
    main()
