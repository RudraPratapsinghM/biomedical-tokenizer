import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.ranking.ebm import fit_ebm, save_ebm


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--train-table", required=True, type=Path)
    A1.add_argument("--out", required=True, type=Path)
    A1.add_argument("--allow-nonstandard-row-count", action="store_true")
    A2 = A1.parse_args()
    A3 = pd.read_csv(A2.train_table, sep="\t", keep_default_na=False, na_values={"domain_specificity": [""], "npmi": [""]})
    if not A2.allow_nonstandard_row_count and len(A3) != 1040:
        A1.error("Historical full training requires 1,040 labeled rows; use --allow-nonstandard-row-count for development only")
    A4 = fit_ebm(A3)
    print(save_ebm(A4, A2.out))


if __name__ == "__main__":
    main()
