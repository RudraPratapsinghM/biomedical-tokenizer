"""
ML_PATCH_domain_specificity.py -- apply the geometric-mean fix to the
EXISTING fully-scored pool, without re-running NPMI or fragmentation.

WHY A PATCH INSTEAD OF RE-RUNNING THE WHOLE CHAIN:
P2.1.4 and P2.1.5 both read the previous stage's output and ADD columns
(npmi, then fragmentation_ratio/pieces) -- neither one recomputes or filters
based on domain_specificity, and neither changes which rows survive. So
P2.1.5_scored.tsv already contains every row and every raw number needed
to recompute domain_specificity correctly; only that one column was wrong.
Re-running P2.1.4 (the ~146s stopword rescan + NPMI) and P2.1.5 (tokenizing
5.48M terms) would reproduce byte-identical results for every column except
domain_specificity, at real time cost, for no benefit.

THE FIX: geometric mean across a term's component words' general-English
frequency, instead of MIN. MIN let one rare sub-word (a gene name, drug
code, cell-line id) single-handedly set an entire phrase's score to maximum
even when every other word was ordinary English. Confirmed on real data:
"il-10 and il-12p40" dropped from domain_specificity +4.461 to -1.382.

This script recomputes total_corpus_tokens and the component-word lookups
IDENTICALLY to the original P2.1.3 script, from this same pool file (which
has the same rows P2.1.3 produced, just with more columns added since) --
so the recomputed baseline is exactly consistent, not an approximation.

Usage:
    python ML_PATCH_domain_specificity.py
    python ML_PATCH_domain_specificity.py --quick   (smoke test only)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from wordfreq import word_frequency

POOL_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")
OUTPUT_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored_v2.tsv")
FLOOR_FREQ = 1e-10


def get_component_words(term: str, shape: str):
    if shape == "reconstructed_hyphen":
        return term.split("-")
    if shape == "reconstructed_charge":
        return [term.rstrip("+")]
    return term.split(" ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=POOL_PATH)
    ap.add_argument("--out", type=Path, default=OUTPUT_PATH)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    print("=" * 70)
    print("ML_PATCH -- geometric-mean domain_specificity fix" + ("  [QUICK]" if args.quick else ""))
    print("=" * 70)

    print(f"\nLoading pool: {args.pool}")
    t0 = time.time()
    nrows = 50_000 if args.quick else None
    df = pd.read_csv(
        args.pool, sep="\t", keep_default_na=False,
        na_values={"domain_specificity": [""], "npmi": [""]}, nrows=nrows,
    )
    print(f"Loaded {len(df):,} rows in {time.time() - t0:.0f}s")
    if not args.quick:
        assert len(df) > 5_000_000, f"expected ~5.48M rows, got {len(df):,} -- wrong file?"

    old_domain_specificity = df["domain_specificity"].copy()

    # ---- identical to the original P2.1.3 computation ----
    total_corpus_tokens = int(df[df["shape"] == "glued"].loc[
        df["term"].str.count(" ") == 0, "frequency"
    ].sum())
    print(f"Total corpus tokens (recomputed from this pool): {total_corpus_tokens:,}")

    print("\nExtracting unique component words...")
    all_words = set()
    component_cache = {}
    for term, shape in zip(df["term"], df["shape"]):
        comps = get_component_words(str(term), shape)
        component_cache[(term, shape)] = comps
        all_words.update(comps)
    print(f"Unique component words: {len(all_words):,}")

    print("Querying wordfreq for each unique word...")
    t0 = time.time()
    word_freq_cache = {w: word_frequency(w, "en") for w in all_words}
    print(f"Done in {time.time() - t0:.0f}s. "
          f"{sum(1 for v in word_freq_cache.values() if v == 0):,} words unknown to wordfreq.")

    print("\nRecomputing domain_specificity with the geometric-mean fix...")
    general_freqs = []
    for term, shape in zip(df["term"], df["shape"]):
        comps = component_cache[(term, shape)]
        comp_freqs = [word_freq_cache.get(w, 0.0) for w in comps]
        comp_freqs = [f if f > 0 else FLOOR_FREQ for f in comp_freqs]
        log_mean = sum(np.log(f) for f in comp_freqs) / len(comp_freqs)
        general_freqs.append(float(np.exp(log_mean)))

    p_corpus = df["frequency"].astype(float).values / total_corpus_tokens
    df["domain_specificity"] = np.log10(p_corpus / np.array(general_freqs))

    df.to_csv(args.out, sep="\t", index=False)
    print(f"\nSaved: {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB)")

    print("\n" + "=" * 70)
    print("VALIDATION -- before vs after, the specific failure cases")
    print("=" * 70)
    df_idx = df.set_index("term")
    check_terms = ["il-10 and il-12p40", "il-1beta and il-6", "expression of kruppel-like factor",
                   "case of purtscher-like retinopathy", "the", "patients", "cell", "galactosidase"]
    print(f"{'Term':<40} {'OLD':>10} {'NEW':>10} {'change':>10}")
    old_idx = pd.Series(old_domain_specificity.values, index=df["term"].values)
    for t in check_terms:
        if t in df_idx.index:
            new_row = df_idx.loc[t]
            if isinstance(new_row, pd.DataFrame):
                new_row = new_row.iloc[0]
            new_val = new_row["domain_specificity"]
            old_val = old_idx.get(t, float("nan"))
            if isinstance(old_val, pd.Series):
                old_val = old_val.iloc[0]
            print(f"{t:<40} {old_val:>10.3f} {new_val:>10.3f} {new_val - old_val:>+10.3f}")
        else:
            print(f"{t:<40} not in this pool")

    print("\nExpect: phrases dominated by one rare sub-word (il-10/il-12p40 style) drop sharply.")
    print("Expect: genuinely specific single terms (galactosidase) and common words (the, patients)")
    print("        change little, since they only ever had one component word to begin with.")

    print("\nALL DONE.")
    if not args.quick:
        print(f"Next: retrain -- point ML_02_score_pool.py's --pool at {args.out.name} instead of")
        print("P2.1.5_scored.tsv, and ML_01_cv_compare.py's --pool the same way if you re-run CV.")
        print("The 1,040-row training table also needs its domain_specificity values refreshed from")
        print("this corrected pool before retraining -- the labels don't change, only this one column.")


if __name__ == "__main__":
    main()
