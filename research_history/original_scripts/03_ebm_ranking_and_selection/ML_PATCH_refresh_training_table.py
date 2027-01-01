"""
ML_PATCH_refresh_training_table.py -- fix the 1,040 training rows' own
domain_specificity values, using the corrected pool.

WHY THIS IS NECESSARY, NOT OPTIONAL:
The 1,040 labeled terms were originally scored with the same buggy (MIN-
based) domain_specificity formula as the rest of the pool. If only the pool
gets patched and this table doesn't, retraining would learn from the OLD,
wrong domain_specificity values while scoring the pool with NEW, correct
ones -- a train/inference mismatch that would silently produce a worse or
meaningless model, not just a slightly-off one.

The labels (aggregate_label, human_label, gpt_label, claude_label, etc.)
are untouched -- a human/AI's judgment that a term is important doesn't
change because of a bug in how one feature was computed. Only
domain_specificity (and the formulas derived from it, if present) are
refreshed, by looking each of the 1,040 terms up in the corrected pool.

Usage:
    python ML_PATCH_refresh_training_table.py
"""

import argparse
from pathlib import Path

import pandas as pd

TRAIN_TABLE = Path(r"D:\TRANSFER\P2\ML\labeling_sample\P2_training_table_v2.tsv")
CORRECTED_POOL = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored_v2.tsv")
OUTPUT_PATH = Path(r"D:\TRANSFER\P2\ML\labeling_sample\P2_training_table_v3.tsv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-table", type=Path, default=TRAIN_TABLE)
    ap.add_argument("--pool", type=Path, default=CORRECTED_POOL)
    ap.add_argument("--out", type=Path, default=OUTPUT_PATH)
    ap.add_argument("--quick", action="store_true", help="skip the 1,040-row check (smoke test only)")
    args = ap.parse_args()

    print("=" * 70)
    print("ML_PATCH -- refresh training table's domain_specificity")
    print("=" * 70)

    train = pd.read_csv(args.train_table, sep="\t", keep_default_na=False,
                        na_values={"domain_specificity": [""], "npmi": [""]})
    print(f"Loaded {len(train):,} training rows")
    if not args.quick:
        assert len(train) == 1040, f"expected 1,040 rows, got {len(train)}"

    print(f"Loading corrected pool: {args.pool}")
    pool = pd.read_csv(args.pool, sep="\t", usecols=["term", "domain_specificity"],
                       keep_default_na=False, na_values={"domain_specificity": [""]})
    print(f"Loaded {len(pool):,} pool rows")

    # terms can repeat in the pool only if duplicated upstream (shouldn't happen,
    # but guard against it rather than silently picking an arbitrary one)
    dup = pool["term"].duplicated().sum()
    if dup:
        print(f"NOTE: {dup} duplicate term(s) in the pool -- using the first occurrence of each.")
    pool_lookup = pool.drop_duplicates(subset="term", keep="first").set_index("term")["domain_specificity"]

    old_vals = train["domain_specificity"].copy()
    found_mask = train["term"].isin(pool_lookup.index)
    n_missing = (~found_mask).sum()
    print(f"\nTraining terms found in the corrected pool: {found_mask.sum()} / {len(train)}")
    if n_missing:
        print(f"NOT FOUND ({n_missing}) -- these keep their OLD domain_specificity value "
              f"(flagged below, investigate before trusting them in training):")
        for t in train.loc[~found_mask, "term"].head(20):
            print(f"  {t}")

    train["domain_specificity"] = train["term"].map(pool_lookup).fillna(old_vals)
    train["domain_specificity_CHANGED"] = (train["domain_specificity"] != old_vals) & found_mask

    train.to_csv(args.out, sep="\t", index=False)
    print(f"\nSaved: {args.out}")

    n_changed = train["domain_specificity_CHANGED"].sum()
    delta = (train["domain_specificity"] - old_vals)[train["domain_specificity_CHANGED"]]
    print(f"\nRows with a changed domain_specificity: {n_changed} / {len(train)} ({n_changed/len(train)*100:.1f}%)")
    if n_changed:
        print(f"Mean change: {delta.mean():+.3f}   Median change: {delta.median():+.3f}   "
              f"Max drop: {delta.min():+.3f}   Max rise: {delta.max():+.3f}")

    print("\nLargest 15 changes:")
    biggest = train.loc[train["domain_specificity_CHANGED"]].assign(
        _delta=(train["domain_specificity"] - old_vals)
    ).reindex(train.index).loc[train["domain_specificity_CHANGED"]]
    biggest = biggest.assign(_abs=biggest["domain_specificity"].sub(old_vals[biggest.index]).abs())
    biggest = biggest.sort_values("_abs", ascending=False).head(15)
    for _, r in biggest.iterrows():
        old_v = old_vals.loc[r.name]
        print(f"  {r['term']:<40} {old_v:>8.3f} -> {r['domain_specificity']:>8.3f}  "
              f"(aggregate_label={r['aggregate_label']:.2f})")

    print("\nALL DONE. Next: retrain -- point ML_02_score_pool.py's --train-table at")
    print(f"{args.out.name}, and --pool at P2.1.5_scored_v2.tsv (the patched pool).")
    print("If re-running CV (ML_01_cv_compare.py) first to confirm the fix helps before")
    print("committing to a full retrain, point it at the same two corrected files.")


if __name__ == "__main__":
    main()
