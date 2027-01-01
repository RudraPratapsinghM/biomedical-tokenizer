"""
ML_02_score_pool.py -- apply the chosen model to the full candidate pool.

Model choice: EBM, decided in CV_RESULTS_run1.md (tied with Random Forest
and XGBoost on CV Spearman; EBM wins the pre-registered interpretability
tie-break and leads on p100, the precision-in-top-of-list metric).

WHAT IT DOES
  1. Loads the 1,040-row training table, fits EBM on ALL of it (final
     production model, not a CV fold -- the CV step already validated this
     approach).
  2. Loads the full pool (P2.1.5_scored.tsv, 5,482,159 candidates), builds
     the identical feature set used in training, scores every row.
  3. Also computes the OLD FORMULA's score on the same pool (same cached
     percentiles ML_01 used) so the two rankings can be compared directly.
  4. Diagnostics, printed and saved:
       - KEEP LIST cross-check: where do known-good terms rank in the new
         list, vs the overall pool and vs the formula's ranking?
       - Old-vs-new top-N overlap, at a few N values.
       - The domain-specificity blind-spot check flagged as an open item:
         where do common-but-medical-context words (patients, cell, ...)
         land in the new ranking?
       - EBM's own per-feature shape functions, saved as PNGs -- the
         direct, plottable evidence for the fragmentation inverted-U and
         the domain x fragmentation interaction.
  5. Saves the full ranked pool (ml_score + formula_score, sorted by
     ml_score) and a convenience top-10,000 extract.

`sample_group` is never used as a feature (it doesn't exist for the pool
and encodes the sampling strata -- see design doc section 3.8).

USAGE (Anaconda Prompt):
    python ML_02_score_pool.py
    python ML_02_score_pool.py --quick     (tiny smoke test only)
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TRAIN_TABLE = Path(r"D:\TRANSFER\P2\ML\labeling_sample\P2_training_table_v2.tsv")
POOL_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")
PCT_CACHE = Path(r"D:\TRANSFER\P2\ML\model\cv_run1\pool_percentiles.json")
KEEP_LIST_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")
OUT_DIR = Path(r"D:\TRANSFER\P2\ML\output")

TOP_N_EXTRACT = 10_000
OVERLAP_NS = (1000, 5000, 10000)
BLIND_SPOT_WORDS = ["patients", "cell", "galactosidase", "study", "treatment",
                    "disease", "beta-galactosidase", "protein"]
SEED = 42


def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["log_frequency"] = np.log10(df["frequency"].astype(float).clip(lower=1))
    X["log_dispersion"] = np.log10(df["dispersion"].astype(float).clip(lower=1))
    X["domain_specificity"] = df["domain_specificity"].astype(float)
    X["npmi"] = df["npmi"].astype(float)
    X["fragmentation_ratio"] = df["fragmentation_ratio"].astype(float)
    X["fragmentation_pieces"] = df["fragmentation_pieces"].astype(float)
    X["word_count"] = df["word_count"].astype(float)
    X["npmi_missing"] = df["npmi"].isna().astype(float)
    for s in ("glued", "reconstructed_hyphen", "reconstructed_charge"):
        X[f"shape_{s}"] = (df["shape"] == s).astype(float)
    return X


def formula_score(df, pct):
    def norm(s, lo, hi):
        c = s.clip(lo, hi)
        return (c - lo) / (hi - lo) if hi != lo else c * 0
    lf = norm(np.log10(df["frequency"].astype(float).clip(lower=1)), *pct["log_frequency"])
    ds = norm(df["domain_specificity"].astype(float), *pct["domain_specificity"])
    nm = norm(df["npmi"].astype(float), *pct["npmi"])
    M = np.vstack([lf.values, ds.values, nm.values]).T
    nvalid = (~np.isnan(M)).sum(axis=1)
    imp = np.where(nvalid > 0, np.nansum(M, axis=1) / np.maximum(nvalid, 1), np.nan)
    ratio = df["fragmentation_ratio"].astype(float).values
    prot = np.where(ratio > 1.0, (ratio - 1.0) / ratio, 0.0)
    return imp * (1.0 + prot)


def load_keep_list(path):
    terms = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "{" in line or "}" in line or line.endswith(":"):
                continue
            terms.append(line.lower())
    return terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-table", type=Path, default=TRAIN_TABLE)
    ap.add_argument("--pool", type=Path, default=POOL_PATH)
    ap.add_argument("--pct-cache", type=Path, default=PCT_CACHE)
    ap.add_argument("--keep-list", type=Path, default=KEEP_LIST_PATH)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, not a real scoring run")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ML_02 -- fit EBM on all labeled rows, score the full pool" + ("  [QUICK]" if args.quick else ""))
    print("=" * 70)

    # ---------------- fit on all 1,040 rows ----------------
    df_train = pd.read_csv(args.train_table, sep="\t", keep_default_na=False,
                           na_values={"domain_specificity": [""], "npmi": [""]})
    assert len(df_train) == 1040, f"expected 1,040 training rows, got {len(df_train)}"
    X_train = build_features(df_train)
    y_train = df_train["aggregate_label"].values.astype(float)
    w_train = np.where(df_train["agreement_tier"].values == "Low", 0.5, 1.0)
    print(f"Training rows: {len(df_train):,}  (low-agreement rows down-weighted to 0.5)")

    from interpret.glassbox import ExplainableBoostingRegressor
    model = ExplainableBoostingRegressor(interactions=10, outer_bags=8, inner_bags=0,
                                         n_jobs=-1, random_state=SEED)
    t0 = time.time()
    model.fit(X_train, y_train, sample_weight=w_train)
    print(f"EBM fit on all 1,040 rows in {time.time() - t0:.0f}s")
    with open(args.out_dir / "ebm_final_model.pkl", "wb") as f:
        pickle.dump({"model": model, "features": list(X_train.columns)}, f)
    print(f"Saved model: {args.out_dir / 'ebm_final_model.pkl'}")

    # ---------------- formula percentiles (reuse ML_01's cache) ----------------
    if args.pct_cache.exists():
        pct = json.loads(args.pct_cache.read_text())["pct"]
        print(f"Formula percentiles: loaded from {args.pct_cache.name}")
    else:
        print(f"!! {args.pct_cache} not found -- computing fresh from the pool (slower).")
        pool_tmp = pd.read_csv(args.pool, sep="\t", usecols=["frequency", "domain_specificity", "npmi"],
                               keep_default_na=False, na_values={"domain_specificity": [""], "npmi": [""]})
        def pct_of(a):
            a = a.dropna().values
            lo, hi = np.percentile(a, (1, 99))
            return [float(lo), float(hi)]
        pct = {"log_frequency": pct_of(np.log10(pool_tmp["frequency"].clip(lower=1))),
               "domain_specificity": pct_of(pool_tmp["domain_specificity"]),
               "npmi": pct_of(pool_tmp["npmi"])}

    # ---------------- load and score the pool ----------------
    print(f"\nLoading pool: {args.pool}")
    t0 = time.time()
    nrows = 2000 if args.quick else None
    pool = pd.read_csv(args.pool, sep="\t", keep_default_na=False,
                       na_values={"domain_specificity": [""], "npmi": [""]}, nrows=nrows)
    print(f"Loaded {len(pool):,} candidates in {time.time() - t0:.0f}s")
    if not args.quick:
        assert len(pool) > 5_000_000, f"expected ~5.48M pool rows, got {len(pool):,} -- wrong file?"

    missing_cols = [c for c in ["term", "frequency", "dispersion", "domain_specificity", "npmi",
                                "fragmentation_ratio", "fragmentation_pieces", "word_count", "shape"]
                    if c not in pool.columns]
    assert not missing_cols, f"pool is missing columns: {missing_cols}"

    X_pool = build_features(pool)
    X_pool = X_pool[list(X_train.columns)]  # enforce identical column order

    print("Scoring pool with EBM...")
    t0 = time.time()
    pool["ml_score"] = model.predict(X_pool)
    print(f"EBM scoring done in {time.time() - t0:.0f}s")

    print("Scoring pool with the old formula (for comparison)...")
    t0 = time.time()
    pool["formula_score"] = formula_score(pool, pct)
    print(f"Formula scoring done in {time.time() - t0:.0f}s")

    pool_sorted = pool.sort_values("ml_score", ascending=False).reset_index(drop=True)
    pool_sorted["ml_rank"] = np.arange(1, len(pool_sorted) + 1)

    out_full = args.out_dir / ("pool_ranked_QUICKTEST.tsv" if args.quick else "P2_ML_ranked_pool.tsv")
    pool_sorted.to_csv(out_full, sep="\t", index=False)
    print(f"\nSaved full ranked pool: {out_full}  ({out_full.stat().st_size / 1e6:.1f} MB)")

    top_n = pool_sorted.head(TOP_N_EXTRACT)
    out_top = args.out_dir / f"P2_ML_top{TOP_N_EXTRACT}.tsv"
    top_n.to_csv(out_top, sep="\t", index=False)
    print(f"Saved top-{TOP_N_EXTRACT} extract: {out_top}")

    print("\nTop 20 terms by ml_score:")
    for _, row in pool_sorted.head(20).iterrows():
        print(f"  {row['ml_score']:.3f}  {row['term']}")

    # ---------------- diagnostics ----------------
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 1 -- KEEP LIST cross-check")
    print("=" * 70)
    if args.keep_list.exists():
        keep_terms = load_keep_list(args.keep_list)
        idx = pool_sorted.set_index("term")
        found = [t for t in keep_terms if t in idx.index]
        print(f"KEEP LIST terms found in pool: {len(found)} / {len(keep_terms)}")
        if found:
            ranks = idx.loc[found, "ml_rank"]
            if isinstance(ranks, pd.DataFrame):
                ranks = ranks.iloc[:, 0]
            pct_rank = ranks / len(pool_sorted) * 100
            print(f"KEEP LIST mean ml_rank: {ranks.mean():,.0f}  "
                  f"(mean percentile: top {pct_rank.mean():.2f}% of the pool)")
            print(f"KEEP LIST median ml_rank: {ranks.median():,.0f}")
            n_in_top10k = (ranks <= TOP_N_EXTRACT).sum()
            print(f"KEEP LIST terms in the top {TOP_N_EXTRACT:,}: {n_in_top10k} / {len(found)}")
    else:
        print(f"KEEP LIST not found at {args.keep_list} -- skipping.")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC 2 -- old formula vs new ML top-N overlap")
    print("=" * 70)
    formula_sorted_terms = pool.sort_values("formula_score", ascending=False)["term"].values
    ml_sorted_terms = pool_sorted["term"].values
    for n in OVERLAP_NS:
        if n > len(pool):
            continue
        old_top = set(formula_sorted_terms[:n])
        new_top = set(ml_sorted_terms[:n])
        overlap = len(old_top & new_top)
        print(f"  top-{n:,}: overlap = {overlap} ({overlap/n*100:.1f}%), "
              f"dropped by ML = {len(old_top - new_top)}, newly promoted = {len(new_top - old_top)}")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC 3 -- domain-specificity blind-spot check (open item)")
    print("=" * 70)
    idx = pool_sorted.set_index("term")
    print(f"{'Term':<25} {'ml_rank':>12} {'percentile':>12} {'ml_score':>10}")
    for t in BLIND_SPOT_WORDS:
        if t in idx.index:
            row = idx.loc[t]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            pctile = row["ml_rank"] / len(pool_sorted) * 100
            print(f"{t:<25} {row['ml_rank']:>12,.0f} {pctile:>11.2f}% {row['ml_score']:>10.3f}")
        else:
            print(f"{t:<25} not in pool")
    print("\nIf common-but-overused words rank in the top few percent despite being generic,")
    print("the domain-specificity blind spot (Part I.4/I.9 of the handoff doc) may be leaking")
    print("through. Low/mid-pool ranks here are the expected, healthy result.")

    # ---------------- EBM shape functions ----------------
    print("\n" + "=" * 70)
    print("Saving EBM per-feature shape plots (interactive HTML, open in a browser)")
    print("=" * 70)
    try:
        ebm_global = model.explain_global()
        plot_dir = args.out_dir / "ebm_shape_functions"
        plot_dir.mkdir(exist_ok=True)
        saved, failed = [], []
        for i, name in enumerate(ebm_global.data()["names"]):
            safe_name = name.replace(" ", "_").replace("&", "x").replace("/", "-")
            out_path = plot_dir / f"{i:02d}_{safe_name}.html"
            try:
                fig = ebm_global.visualize(i)
                fig.write_html(str(out_path))
                saved.append(out_path.name)
            except Exception as e:
                failed.append((name, str(e)))
        print(f"Saved {len(saved)} / {len(ebm_global.data()['names'])} shape plots to {plot_dir}")
        if failed:
            print(f"FAILED to export {len(failed)}:")
            for name, err in failed:
                print(f"  {name}: {err}")
        print("Open any .html file in a browser -- domain_specificity and fragmentation_ratio")
        print("are the ones worth looking at first (the inverted-U and the interaction).")
    except Exception as e:
        print(f"Could not generate shape plots at all ({e}).")
        print("Run interactively instead: from interpret import show; show(model.explain_global())")

    print("\nALL DONE.")
    print(f"Full ranked pool: {out_full}")
    print(f"Top-{TOP_N_EXTRACT} extract: {out_top}")
    print("Next step: pick an injection size from the top of this list (re-sweep, don't assume")
    print("the old 1,000-term optimum carries over to the new ranking) and re-run the tokenizer")
    print("fertility/MeSH comparison against the formula's list and a random-N list.")


if __name__ == "__main__":
    main()
