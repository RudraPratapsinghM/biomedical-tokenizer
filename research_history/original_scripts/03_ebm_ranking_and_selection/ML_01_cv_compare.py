"""
ML_01_cv_compare.py -- compare baselines and models for the term-importance ranker.

Implements section 3-5 of P2_ML_design_rationale.md. Nothing here is tuned
against KEEP LIST or MeSH, and `sample_group` is never used as a feature.

WHAT IT DOES
  1. Loads the 1,040-row training table (P2_training_table_v2.tsv).
  2. Builds features: log10(frequency), log10(dispersion), domain_specificity,
     npmi, fragmentation_ratio, fragmentation_pieces, word_count, plus
     npmi_missing and one-hot shape.
  3. Runs repeated stratified K-fold CV (default 5 x 5, stratified on label
     tier). Hyperparameters are tuned ONLY inside each training fold.
  4. Models:  mean | domain_specificity alone | old formula |
              linear | linear + splines | random forest | xgboost | EBM
     The old formula needs the 1st/99th percentiles of the FULL pool, so it
     reads --pool once (3 columns) and caches them. If the pool is missing it
     falls back to sample percentiles and renames the baseline
     'formula_APPROX' -- do not report that version.
  5. Metrics per repeat on out-of-fold predictions, reported as mean +/- SD
     across repeats: Spearman, ROC-AUC and precision@k for "important"
     (aggregate_label >= 3), RMSE, MAE; all rows AND the random group C alone.
     Baselines are ranked by their RAW score (not a recalibrated one), so a
     backwards formula cannot look good by having its sign flipped.
  6. For the best real model: a word_count ablation, and a leave-one-rater-out
     check (train on one rater's labels, score against the other's) compared
     with rater-vs-rater agreement.
  7. Writes ML_cv_results.xlsx plus CSV/TSV copies and run_config.json.

The 82 low-agreement rows (label gap >= 2) are down-weighted in TRAINING
(--low-agree-weight, default 0.5) but kept in every evaluation.

USAGE (Anaconda Prompt, not Jupyter):
    pip install scikit-learn xgboost interpret scipy pandas openpyxl
    python ML_01_cv_compare.py
    python ML_01_cv_compare.py --quick        (fast smoke test, reduced settings)
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from openpyxl.styles import Font

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="Missing values detected")

# ---------------- default paths (override with flags) ----------------
TRAIN_TABLE = Path(r"D:\TRANSFER\P2\ML\labeling_sample\P2_training_table_v2.tsv")
POOL_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")
OUT_DIR = Path(r"D:\TRANSFER\P2\ML\model\cv_run1")

IMPORTANT = 3.0          # "important" = aggregate_label >= 3.0
GROUP_C = "C_PURE_RANDOM"
K_ALL = (50, 100)        # precision@k on all rows
K_C = 20                 # precision@k on the random group alone (n = 200)

NUM_COLS = ["log_frequency", "log_dispersion", "domain_specificity", "npmi",
            "fragmentation_ratio", "fragmentation_pieces", "word_count"]
BIN_COLS = ["npmi_missing", "shape_glued", "shape_reconstructed_hyphen",
            "shape_reconstructed_charge"]
REAL_MODELS = ["linear", "linear_splines", "random_forest", "xgboost", "ebm"]
SEED = 42


# ====================================================================
# Data
# ====================================================================
def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["log_frequency"] = np.log10(df["frequency"].astype(float))
    X["log_dispersion"] = np.log10(df["dispersion"].astype(float))
    X["domain_specificity"] = df["domain_specificity"].astype(float)
    X["npmi"] = df["npmi"].astype(float)
    X["fragmentation_ratio"] = df["fragmentation_ratio"].astype(float)
    X["fragmentation_pieces"] = df["fragmentation_pieces"].astype(float)
    X["word_count"] = df["word_count"].astype(float)
    X["npmi_missing"] = df["npmi"].isna().astype(float)
    for s in ("glued", "reconstructed_hyphen", "reconstructed_charge"):
        X[f"shape_{s}"] = (df["shape"] == s).astype(float)
    return X


def pool_percentiles(pool_path, cache_path, sample_df):
    """1st/99th percentiles used by the old formula's normalisation."""
    def pct(arr):
        a = np.asarray(arr, dtype=float)
        a = a[~np.isnan(a)]
        lo, hi = np.percentile(a, (1, 99))
        return [float(lo), float(hi)]

    if pool_path.exists():
        key = {"path": str(pool_path), "size": pool_path.stat().st_size}
        if cache_path.exists():
            c = json.loads(cache_path.read_text())
            if c.get("key") == key:
                print(f"  formula percentiles: cached from the full pool ({cache_path.name})")
                return c["pct"], "pool"
        print(f"  formula percentiles: reading 3 columns of {pool_path.name} (about a minute)...")
        t0 = time.time()
        pool = pd.read_csv(
            pool_path, sep="\t", usecols=["frequency", "domain_specificity", "npmi"],
            dtype={"frequency": "float64"}, keep_default_na=False,
            na_values={"domain_specificity": [""], "npmi": [""]})
        p = {"log_frequency": pct(np.log10(pool["frequency"])),
             "domain_specificity": pct(pool["domain_specificity"]),
             "npmi": pct(pool["npmi"])}
        cache_path.write_text(json.dumps({"key": key, "pct": p}, indent=2))
        print(f"  done in {time.time() - t0:.0f}s over {len(pool):,} pool rows")
        return p, "pool"

    print("  !! POOL FILE NOT FOUND -> using SAMPLE percentiles. The formula baseline is")
    print("  !! only approximate and is renamed 'formula_APPROX'. Do not report it.")
    p = {"log_frequency": pct(np.log10(sample_df["frequency"].astype(float))),
         "domain_specificity": pct(sample_df["domain_specificity"]),
         "npmi": pct(sample_df["npmi"])}
    return p, "sample"


def formula_score(df, pct):
    """Old P2.1.6 formula, exactly as in the original script."""
    def norm(s, lo, hi):
        c = s.clip(lo, hi)
        return (c - lo) / (hi - lo) if hi != lo else c * 0
    lf = norm(np.log10(df["frequency"].astype(float)), *pct["log_frequency"])
    ds = norm(df["domain_specificity"].astype(float), *pct["domain_specificity"])
    nm = norm(df["npmi"].astype(float), *pct["npmi"])
    M = np.vstack([lf.values, ds.values, nm.values]).T
    nvalid = (~np.isnan(M)).sum(axis=1)
    imp = np.where(nvalid > 0, np.nansum(M, axis=1) / np.maximum(nvalid, 1), np.nan)
    ratio = df["fragmentation_ratio"].astype(float).values
    prot = np.where(ratio > 1.0, (ratio - 1.0) / ratio, 0.0)
    return imp * (1.0 + prot)


# ====================================================================
# Model builders (all end in a step named "model" so sample_weight routes)
# ====================================================================
def b_mean(params, cols):
    return Pipeline([("model", DummyRegressor(strategy="mean"))])


def b_single(params, cols):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", LinearRegression())])


def b_linear(params, cols):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", RidgeCV(alphas=np.logspace(-2, 3, 12)))])


def b_splines(params, cols):
    num = [i for i, c in enumerate(cols) if c not in BIN_COLS]
    bn = [i for i, c in enumerate(cols) if c in BIN_COLS]
    ct = ColumnTransformer([
        ("spl", SplineTransformer(n_knots=5, degree=3, knots=params.get("knots", "uniform"),
                                  extrapolation="constant"), num),
        ("bin", "passthrough", bn)])
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("ct", ct),
                     ("scale", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-2, 3, 12)))])


def b_rf(params, cols):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("model", RandomForestRegressor(
                         n_estimators=params.get("n_estimators", 300),
                         min_samples_leaf=params["min_samples_leaf"], max_features=0.6,
                         n_jobs=-1, random_state=SEED))])


def b_xgb(params, cols):
    import xgboost as xgb
    return Pipeline([("model", xgb.XGBRegressor(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=5.0, tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0))])


def b_ebm(params, cols):
    from interpret.glassbox import ExplainableBoostingRegressor
    kw = dict(interactions=params["interactions"], outer_bags=params["outer_bags"],
              inner_bags=0, n_jobs=-1, random_state=SEED)
    if params.get("max_rounds"):
        kw["max_rounds"] = params["max_rounds"]
    return Pipeline([("model", ExplainableBoostingRegressor(**kw))])


def add_interaction(X):
    X = X.copy()
    X["dom_x_frag"] = X["domain_specificity"] * X["fragmentation_ratio"]
    # keep numeric block contiguous before the binary block
    cols = [c for c in X.columns if c not in BIN_COLS] + BIN_COLS
    return X[cols]


def make_specs(quick, formula_name, fscore):
    if quick:
        rf_grid = [{"min_samples_leaf": 5, "n_estimators": 100}]
        xgb_grid = [{"max_depth": 3, "n_estimators": 150}]
        ebm_grid = [{"interactions": 3, "outer_bags": 2, "max_rounds": 100}]
    else:
        rf_grid = [{"min_samples_leaf": m} for m in (3, 5, 10)]
        xgb_grid = [{"max_depth": d, "n_estimators": n} for d in (2, 3) for n in (150, 300)]
        ebm_grid = [{"interactions": 10, "outer_bags": 8, "max_rounds": None}]  # fixed, no inner tuning
    one = [{}]
    return {
        "mean": dict(builder=b_mean, grid=one, rank_col=None, prep=lambda X: X[["domain_specificity"]]),
        "domain_only": dict(builder=b_single, grid=one, rank_col="domain_specificity",
                            prep=lambda X: X[["domain_specificity"]]),
        formula_name: dict(builder=b_single, grid=one, rank_col="formula_score",
                           prep=lambda X: pd.DataFrame({"formula_score": fscore}, index=X.index)),
        "linear": dict(builder=b_linear, grid=one, rank_col=None, prep=lambda X: X),
        "linear_splines": dict(builder=b_splines, grid=one, rank_col=None, prep=add_interaction),
        "random_forest": dict(builder=b_rf, grid=rf_grid, rank_col=None, prep=lambda X: X),
        "xgboost": dict(builder=b_xgb, grid=xgb_grid, rank_col=None, prep=lambda X: X),
        "ebm": dict(builder=b_ebm, grid=ebm_grid, rank_col=None, prep=lambda X: X),
    }


# ====================================================================
# Fitting with inner tuning
# ====================================================================
def fit_w(pipe, X, y, w):
    pipe.fit(X, y, model__sample_weight=w)
    return pipe


def fit_best(spec, Xtr, ytr, wtr):
    cols = list(Xtr.columns)
    grid = spec["grid"]
    if len(grid) == 1:
        return fit_w(spec["builder"](grid[0], cols), Xtr, ytr, wtr)
    kf = KFold(3, shuffle=True, random_state=SEED)
    best, best_err = None, np.inf
    for params in grid:
        errs = []
        for a, b in kf.split(Xtr):
            m = fit_w(spec["builder"](params, cols), Xtr.iloc[a], ytr[a], wtr[a])
            errs.append(np.average((m.predict(Xtr.iloc[b]) - ytr[b]) ** 2, weights=wtr[b]))
        if np.mean(errs) < best_err:
            best, best_err = params, np.mean(errs)
    return fit_w(spec["builder"](best, cols), Xtr, ytr, wtr)


# ====================================================================
# Metrics
# ====================================================================
def _rank_metrics(rank, y, k_list, rng):
    imp = (y >= IMPORTANT).astype(int)
    out = {}
    if np.ptp(rank) == 0:
        out["spearman"], out["auc"] = 0.0, 0.5
    else:
        out["spearman"] = float(spearmanr(rank, y)[0])
        out["auc"] = float(roc_auc_score(imp, rank)) if 0 < imp.sum() < len(imp) else np.nan
    tie = rng.permutation(len(rank))                  # random tie-break
    order = np.lexsort((tie, -rank))
    for k in k_list:
        k_eff = min(k, len(rank))
        out[f"p{k}"] = float(imp[order[:k_eff]].mean())
    return out


def eval_oof(pred, rank, y, maskC, rng):
    m = _rank_metrics(rank, y, K_ALL, rng)
    m["rmse"] = float(np.sqrt(np.mean((pred - y) ** 2)))
    m["mae"] = float(np.mean(np.abs(pred - y)))
    c = _rank_metrics(rank[maskC], y[maskC], (K_C,), rng)
    m["spearman_C"], m["auc_C"], m[f"p{K_C}_C"] = c["spearman"], c["auc"], c[f"p{K_C}"]
    m["rmse_C"] = float(np.sqrt(np.mean((pred[maskC] - y[maskC]) ** 2)))
    return m


# ====================================================================
# CV driver
# ====================================================================
def run_cv(name, spec, X, y_train, w, strata, y_eval, maskC, n_splits, n_repeats, drop=(), verbose=True):
    """y_train: target used for fitting. y_eval: labels the OOF predictions are scored against."""
    Xm = spec["prep"](X)
    if drop:
        Xm = Xm.drop(columns=list(drop))
    n = len(Xm)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    oof_pred = np.full((n_repeats, n), np.nan)
    oof_rank = np.full((n_repeats, n), np.nan)
    t0 = time.time()
    for fi, (tr, te) in enumerate(rskf.split(Xm, strata)):
        rep = fi // n_splits
        mdl = fit_best(spec, Xm.iloc[tr], y_train[tr], w[tr])
        p = mdl.predict(Xm.iloc[te])
        oof_pred[rep, te] = p
        if spec["rank_col"]:
            r = Xm.iloc[te][spec["rank_col"]].values.astype(float)
            oof_rank[rep, te] = np.where(np.isnan(r), p, r)
        else:
            oof_rank[rep, te] = p
        if verbose and (fi + 1) % n_splits == 0:
            print(f"    {name}: repeat {rep + 1}/{n_repeats} done ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(SEED)
    per = pd.DataFrame([eval_oof(oof_pred[r], oof_rank[r], y_eval, maskC, rng) for r in range(n_repeats)])
    return per, oof_pred.mean(axis=0), oof_rank.mean(axis=0), time.time() - t0


def mean_sd(per, cols):
    return {c: f"{per[c].mean():.3f} +/- {per[c].std(ddof=1) if len(per) > 1 else 0.0:.3f}" for c in cols}


# ====================================================================
def main():
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-table", type=Path, default=TRAIN_TABLE)
    ap.add_argument("--pool", type=Path, default=POOL_PATH)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--low-agree-weight", type=float, default=0.5)
    ap.add_argument("--models", default="all", help="comma list, or 'all'")
    ap.add_argument("--skip-extras", action="store_true", help="skip word_count ablation and leave-one-rater-out")
    ap.add_argument("--quick", action="store_true", help="3 folds x 1 repeat, small grids (smoke test only)")
    args = ap.parse_args()
    SEED = args.seed
    if args.quick:
        args.splits, args.repeats = 3, 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ML_01 -- CV comparison of baselines and models" + ("   [QUICK / SMOKE TEST]" if args.quick else ""))
    print("=" * 70)
    df = pd.read_csv(args.train_table, sep="\t", keep_default_na=False,
                     na_values={"domain_specificity": [""], "npmi": [""]})
    assert len(df) == 1040, f"expected 1,040 rows, got {len(df)}"
    print(f"Loaded {len(df):,} labeled terms from {args.train_table.name}")
    print("Missing values per feature column:",
          {c: int(df[c].isna().sum()) for c in ["frequency", "dispersion", "domain_specificity", "npmi",
                                                "fragmentation_ratio", "fragmentation_pieces", "word_count"]
           if df[c].isna().sum()})

    X = build_features(df)
    y = df["aggregate_label"].values.astype(float)
    w = np.where(df["agreement_tier"].values == "Low", args.low_agree_weight, 1.0)
    maskC = (df["sample_group"].values == GROUP_C)
    strata = np.select([y <= 1.0, y <= 2.0, y <= 2.5], [0, 1, 2], default=3)
    print(f"Rows: important (>= {IMPORTANT}) = {(y >= IMPORTANT).sum()}, "
          f"group C = {maskC.sum()} ({(y[maskC] >= IMPORTANT).sum()} important), "
          f"down-weighted low-agreement rows = {(w < 1).sum()} (weight {args.low_agree_weight})")
    print(f"CV: {args.splits}-fold x {args.repeats} repeats, stratified on label tier, seed {SEED}")

    print("\nOld-formula baseline:")
    pct, pct_src = pool_percentiles(args.pool, args.out_dir / "pool_percentiles.json", df)
    fscore = formula_score(df, pct)
    formula_name = "formula" if pct_src == "pool" else "formula_APPROX"
    specs = make_specs(args.quick, formula_name, fscore)

    wanted = list(specs) if args.models == "all" else ["mean", "domain_only", formula_name] + \
        [m for m in args.models.split(",") if m in specs]
    for m, mod in (("xgboost", "xgboost"), ("ebm", "interpret")):
        if m in wanted:
            try:
                __import__(mod)
            except ImportError:
                print(f"\n!! '{mod}' is not installed -> skipping {m}. Install with: pip install {mod}")
                wanted.remove(m)

    results, oof_cols = {}, {}
    print("\nRunning cross-validation...")
    for name in wanted:
        print(f"  [{name}]")
        per, oof_p, oof_r, secs = run_cv(name, specs[name], X, y, w, strata, y, maskC,
                                         args.splits, args.repeats)
        results[name] = dict(per=per, secs=secs)
        oof_cols[f"{name}__pred"] = oof_p
        oof_cols[f"{name}__rank"] = oof_r
        print(f"    -> spearman {per['spearman'].mean():.3f}  auc {per['auc'].mean():.3f}  "
              f"p100 {per['p100'].mean():.3f}  rmse {per['rmse'].mean():.3f}  ({secs:.0f}s)")

    # ---------------- summary tables ----------------
    main_cols = ["spearman", "auc", "p50", "p100", "rmse", "mae"]
    c_cols = ["spearman_C", "auc_C", f"p{K_C}_C", "rmse_C"]
    summ = pd.DataFrame({n: mean_sd(r["per"], main_cols) for n, r in results.items()}).T
    summ["seconds"] = [round(r["secs"]) for r in results.values()]
    sumC = pd.DataFrame({n: mean_sd(r["per"], c_cols) for n, r in results.items()}).T
    order = sorted(results, key=lambda n: -results[n]["per"]["spearman"].mean())
    summ, sumC = summ.loc[order], sumC.loc[order]

    paired = []
    if formula_name in results:
        base = results[formula_name]["per"]
        for n in results:
            if n == formula_name:
                continue
            d = {"model": n}
            for c in ["spearman", "auc", "p100", "spearman_C", "auc_C"]:
                diff = results[n]["per"][c] - base[c]
                d[f"{c} (model - formula)"] = f"{diff.mean():+.3f} +/- {diff.std(ddof=1) if len(diff) > 1 else 0:.3f}"
            paired.append(d)
    paired = pd.DataFrame(paired)

    # ---------------- extras on the best real model ----------------
    extras_rows, loro_rows = [], []
    real_done = [m for m in REAL_MODELS if m in results]
    best = max(real_done, key=lambda n: results[n]["per"]["spearman"].mean()) if real_done else None
    if best and not args.skip_extras:
        print(f"\nExtras on the best real model by Spearman: {best}")
        print("  word_count ablation...")
        per_nw, _, _, _ = run_cv(best + "_no_word_count", specs[best], X, y, w, strata, y, maskC,
                                 args.splits, args.repeats, drop=("word_count",), verbose=False)
        for label, per in ((best, results[best]["per"]), (best + " without word_count", per_nw)):
            extras_rows.append({"variant": label, **mean_sd(per, ["spearman", "auc", "p100", "spearman_C", "auc_C"])})

        print("  leave-one-rater-out...")
        hl, gl = df["human_label"].values.astype(float), df["gpt_label"].values.astype(float)
        rng = np.random.default_rng(SEED)
        rr_all = float(spearmanr(hl, gl)[0])
        rr_C = float(spearmanr(hl[maskC], gl[maskC])[0])
        loro_rows.append({"comparison": "human vs GPT (rater vs rater, reference)",
                          "spearman_all": f"{rr_all:.3f}", "spearman_C": f"{rr_C:.3f}"})
        for tgt, other, nm in ((hl, gl, "human"), (gl, hl, "GPT")):
            # equal weights here: the agreement-tier weights are built from ALL raters,
            # which would leak a little about the held-out rater into training
            per, _, _, _ = run_cv(best, specs[best], X, tgt, np.ones_like(w), strata, other, maskC,
                                  args.splits, args.repeats, verbose=False)
            loro_rows.append({"comparison": f"{best} trained on {nm} labels, scored vs the other rater",
                              "spearman_all": f"{per['spearman'].mean():.3f}",
                              "spearman_C": f"{per['spearman_C'].mean():.3f}"})
        loro_rows.append({"comparison": "raw formula score vs human labels",
                          "spearman_all": f"{spearmanr(fscore, hl)[0]:.3f}",
                          "spearman_C": f"{spearmanr(fscore[maskC], hl[maskC])[0]:.3f}"})
        loro_rows.append({"comparison": "raw formula score vs GPT labels",
                          "spearman_all": f"{spearmanr(fscore, gl)[0]:.3f}",
                          "spearman_C": f"{spearmanr(fscore[maskC], gl[maskC])[0]:.3f}"})
    extras_df, loro_df = pd.DataFrame(extras_rows), pd.DataFrame(loro_rows)

    # ---------------- write outputs ----------------
    oof = df[["sample_group", "term", "aggregate_label", "human_label", "gpt_label", "agreement_tier"]].copy()
    for k, v in oof_cols.items():
        oof[k] = v
    oof.to_csv(args.out_dir / "cv_oof_predictions.tsv", sep="\t", index=False)
    summ.to_csv(args.out_dir / "cv_summary.csv")
    sumC.to_csv(args.out_dir / "cv_groupC.csv")
    config = dict(vars(args), train_table=str(args.train_table), pool=str(args.pool), out_dir=str(args.out_dir),
                  formula_percentile_source=pct_src, formula_percentiles=pct,
                  best_real_model=best, models_run=list(results))
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=str))

    readme = pd.DataFrame({"README": [
        "Cross-validated comparison for the term-importance ranker (see P2_ML_design_rationale.md).",
        "Metrics are computed on OUT-OF-FOLD predictions per repeat; +/- is the SD across repeats.",
        "SD across repeats understates true uncertainty (repeats reuse the same 1,040 rows). Treat models within 1 SD as tied.",
        "Baselines (domain_only, formula) are ranked by their RAW score, so a backwards formula cannot look good.",
        "'important' = aggregate_label >= 3.0. p50/p100 = precision among the top 50/100 predictions (all rows);",
        f"p{K_C}_C = precision among the top {K_C} predictions on the 200 random-group rows.",
        "Group C is the only unbiased draw from the pool; groups A and B are stratified.",
        f"Formula percentiles source: {pct_src}" + ("" if pct_src == "pool" else "  <-- APPROXIMATE, do not report the formula row"),
        "EBM uses fixed settings (no inner tuning) to bound runtime.",
        "Leave-one-rater-out trains with equal row weights (agreement-tier weights would leak the held-out rater).",
        f"Low-agreement rows down-weighted to {args.low_agree_weight} in training only.",
        "Best real model for the extras: " + str(best),
    ]})
    xlsx = args.out_dir / "ML_cv_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        summ.to_excel(xw, sheet_name="Summary_all_rows")
        sumC.to_excel(xw, sheet_name="Summary_group_C")
        if len(paired):
            paired.to_excel(xw, sheet_name="Paired_vs_formula", index=False)
        if len(extras_df):
            extras_df.to_excel(xw, sheet_name="word_count_ablation", index=False)
        if len(loro_df):
            loro_df.to_excel(xw, sheet_name="Rater_ceiling", index=False)
        oof.to_excel(xw, sheet_name="OOF_predictions", index=False)
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    70, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]) + 2))

    print("\n" + "=" * 70)
    print("RESULTS -- all rows (out-of-fold, mean +/- SD across repeats), best Spearman first")
    print("=" * 70)
    print(summ.to_string())
    print("\n" + "=" * 70)
    print("RESULTS -- random group C only (n=200, the only unbiased draw)")
    print("=" * 70)
    print(sumC.to_string())
    if len(paired):
        print("\nPaired difference vs the old formula (positive = model better):")
        print(paired.to_string(index=False))
    if len(extras_df):
        print("\nword_count ablation on", best, ":")
        print(extras_df.to_string(index=False))
    if len(loro_df):
        print("\nLeave-one-rater-out vs the rater ceiling (Spearman):")
        print(loro_df.to_string(index=False))
    print(f"\nSaved everything to {args.out_dir}")
    print(f"Open {xlsx.name} for the tables. Models within 1 SD of each other count as tied (design doc, section 5).")


if __name__ == "__main__":
    main()
