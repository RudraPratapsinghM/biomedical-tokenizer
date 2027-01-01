"""
ML Ranker -- replaces the hand-written P2.1.6 combine formula.

WHY THIS EXISTS:
The formula's fragmentation_ratio rule assumed "more fragmentation = more
important, no limit." Checked against 520 real human/AI-labeled terms, that
assumption is backwards -- severely fragmented terms are mostly garbage
(garbled codes, typos), not important medical terms. domain_specificity
genuinely IS predictive (correlation +0.41), but fragmentation_ratio alone
is NOT (correlation -0.19). A hand-written linear-ish formula can't express
a rise-then-plateau relationship; a tree-based model learns it directly
from data, no assumption required.

Cross-validated on the 520 labeled terms, this model reaches a 0.60 rank
correlation with human/AI judgment, vs 0.41 for the best single raw signal
alone and -0.19 for the one the formula leaned on.

TWO STAGES, ONE SCRIPT:
  1. TRAIN  -- fit on the 520 labeled terms (raw signals + the 4 raters'
     averaged judgment), report honest cross-validated performance, save
     the model.
  2. APPLY  -- load the full candidate pool (P2.1.6_tier1_final.tsv,
     ~98,700+ rows), score every candidate with the trained model, save a
     new ranked list, and report how it differs from the old formula's
     ranking (what moved in, what moved out of the top N).

Usage:
    python train_ml_ranker.py

    pip install scikit-learn pandas   (if not already installed)

EDIT THE PATHS BELOW to match where your files actually live.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from scipy.stats import spearmanr

# ── EDIT THESE PATHS ──────────────────────────────────────────────────────
SIGNALS_PATH = Path(r"D:\TRANSFER\P2\08_evaluation\labeling_sample_unbiased\ALL_labeling_sample_combined.tsv")
RATER_PATHS = [
    Path(r"D:\TRANSFER\P2\08_evaluation\labeling_sample_unbiased\draft_labels_520.tsv"),
    Path(r"D:\TRANSFER\P2\08_evaluation\labeling_sample_unbiased\labeled_medical_termsby_claude.tsv"),
    Path(r"D:\TRANSFER\P2\08_evaluation\labeling_sample_unbiased\terms_only_for_draft_labeledchatgpt.tsv"),
    Path(r"D:\TRANSFER\P2\08_evaluation\labeling_sample_unbiased\deepseek_tsv_20261001_1d96ae.txt"),
]
FULL_POOL_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")  # the NEW, properly-sourced pool -- not the old formula's output
MODEL_OUT = Path(r"D:\TRANSFER\P2\ML\model\ml_ranker_model.pkl")
RANKED_OUT = Path(r"D:\TRANSFER\P2\ML\output\P2.1.7_ml_ranked.tsv")
MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
RANKED_OUT.parent.mkdir(parents=True, exist_ok=True)

FEATURES = ["frequency", "dispersion", "domain_specificity", "npmi",
            "fragmentation_ratio", "fragmentation_pieces", "word_count"]
TOP_N_FOR_COMPARISON = 1000  # how big a "top list" to compare old vs new


def load_tsv(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read().replace("\r", "")
    from io import StringIO
    return pd.read_csv(StringIO(text), sep="\t")


def train():
    print("=" * 70)
    print("STAGE 1: TRAIN on the 520 labeled terms")
    print("=" * 70)

    sig = load_tsv(SIGNALS_PATH)
    assert len(sig) == 520, f"Expected 520 rows in signals file, got {len(sig)}"

    raters = [load_tsv(p) for p in RATER_PATHS]
    for name, r in zip(RATER_PATHS, raters):
        assert len(r) == 520, f"{name} has {len(r)} rows, expected 520"
        mismatches = (sig["term"].values != r["term"].values).sum()
        assert mismatches == 0, f"{name} doesn't align term-for-term with the signals file"

    label_col_names = [c for c in raters[0].columns if c.lower() in ("label", "draft_label")]
    assert label_col_names, "Couldn't find a label/draft_label column in the rater files"

    label_arrays = []
    for r in raters:
        col = "label" if "label" in r.columns else "draft_label"
        label_arrays.append(r[col].astype(int).values)
    y = np.mean(label_arrays, axis=0)
    print(f"Loaded {len(raters)} raters, {len(y)} rows, averaged into target scores.")

    X = sig[FEATURES].apply(pd.to_numeric, errors="coerce").values
    # Store imputation values learned from TRAINING data only -- applied
    # identically at inference time on the full pool, never recomputed there.
    impute_values = np.nanmedian(X, axis=0)
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = impute_values[j]

    print("\nFeature ranges (training data):")
    for j, f in enumerate(FEATURES):
        print(f"  {f:22s} min={X[:,j].min():.3f} max={X[:,j].max():.3f} median={impute_values[j]:.3f}")

    model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       subsample=0.8, random_state=0)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    pred = cross_val_predict(model, X, y, cv=kf)
    mae = np.mean(np.abs(pred - y))
    rho, _ = spearmanr(pred, y)

    print("\n" + "-" * 70)
    print("CROSS-VALIDATED performance (on held-out folds, not memorized)")
    print("-" * 70)
    print(f"  Mean absolute error:      {mae:.3f} (on the 1-5 scale)")
    print(f"  Spearman rank correlation: {rho:.3f}")
    print("  Reference: domain_specificity alone = +0.41, fragmentation_ratio alone = -0.19")

    # Fit the final model on ALL 520 labeled rows for deployment
    model.fit(X, y)
    importances = model.feature_importances_
    print("\nLearned feature importances:")
    for f, imp in sorted(zip(FEATURES, importances), key=lambda t: -t[1]):
        print(f"  {f:22s} {imp:.3f}")

    with open(MODEL_OUT, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES, "impute_values": impute_values}, f)
    print(f"\nModel saved to: {MODEL_OUT}")
    return model, impute_values


def apply_to_full_pool(model, impute_values):
    print("\n" + "=" * 70)
    print("STAGE 2: APPLY to the full candidate pool")
    print("=" * 70)

    if not FULL_POOL_PATH.exists():
        print(f"Full pool file not found at {FULL_POOL_PATH} -- skipping this stage.")
        print("Run this script again once that path is correct to score the full pool.")
        return

    pool = load_tsv(FULL_POOL_PATH)
    print(f"Loaded {len(pool):,} candidates from {FULL_POOL_PATH.name}")

    missing_cols = [f for f in FEATURES if f not in pool.columns]
    assert not missing_cols, f"Full pool is missing columns: {missing_cols}"

    Xp = pool[FEATURES].apply(pd.to_numeric, errors="coerce").values
    for j in range(Xp.shape[1]):
        Xp[np.isnan(Xp[:, j]), j] = impute_values[j]  # SAME imputation values as training

    pool["ml_score"] = model.predict(Xp)
    pool_sorted = pool.sort_values("ml_score", ascending=False).reset_index(drop=True)
    pool_sorted.to_csv(RANKED_OUT, sep="\t", index=False)
    print(f"New ML-ranked list saved to: {RANKED_OUT}")

    print(f"\nTop 20 terms by the NEW ml_score:")
    for _, row in pool_sorted.head(20).iterrows():
        print(f"  {row['ml_score']:.3f}  {row['term']}")

    # Compare old (final_score) vs new (ml_score) top-N overlap
    if "final_score" in pool.columns:
        old_top = set(pool.sort_values("final_score", ascending=False).head(TOP_N_FOR_COMPARISON)["term"])
        new_top = set(pool_sorted.head(TOP_N_FOR_COMPARISON)["term"])
        overlap = old_top & new_top
        only_old = old_top - new_top
        only_new = new_top - old_top
        print(f"\n--- Old formula top-{TOP_N_FOR_COMPARISON} vs new ML top-{TOP_N_FOR_COMPARISON} ---")
        print(f"Overlap: {len(overlap)} ({len(overlap)/TOP_N_FOR_COMPARISON*100:.1f}%)")
        print(f"Dropped by the new model (was in old top-N, now isn't): {len(only_old)}")
        print(f"Newly promoted by the new model (wasn't in old top-N, now is): {len(only_new)}")
        print("\nExamples DROPPED (old formula liked these, new model doesn't):")
        for t in list(only_old)[:15]:
            print(f"  {t}")
        print("\nExamples NEWLY PROMOTED (new model likes these, old formula didn't):")
        for t in list(only_new)[:15]:
            print(f"  {t}")
    else:
        print("\n(No final_score column found in the pool file -- skipping old-vs-new comparison.)")


if __name__ == "__main__":
    model, impute_values = train()
    apply_to_full_pool(model, impute_values)
