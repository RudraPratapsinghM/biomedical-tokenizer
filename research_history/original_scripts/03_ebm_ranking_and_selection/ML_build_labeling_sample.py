"""
ML -- Build the new labeling sample from the properly-sourced P2.1.5 pool.

Same proven design as the original 520-term sample (stratified grid on raw
signals, pre-cutoff, structurally independent of any formula), scaled to
~1,040 terms (double the original 520), and sourced from the NEW,
correctly-built candidate pool instead of the old 200M-word corpus.

Deliberate change: domain-specificity quartile boundaries are RECOMPUTED
fresh from this pool's own distribution, not reused from the old corpus --
the scale behaves differently here (confirmed: 'galactosidase' scored
below 'patients' in this run), so reusing old boundaries would silently
misclassify terms.

Three groups, same structure as before:
  A: stratified grid (glued shape only) -- fragmentation_ratio bucket x
     domain_specificity quartile, 40 terms/cell x 16 cells = 640
  B: special shapes (reconstructed_hyphen + reconstructed_charge),
     random sample, 200
  C: pure random (any shape), uniform sample, 200

Usage:
    python ML_build_labeling_sample.py
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.5_scored.tsv")
OUT_DIR = Path(r"D:\TRANSFER\P2\ML\labeling_sample")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PER_CELL = 40      # Group A: 40 x 16 cells = 640
N_SPECIAL = 200       # Group B
N_RANDOM = 200        # Group C
SEED = 42

FRAG_BUCKETS = [
    ("none(=1.0)", 1.0, 1.0),
    ("mild(1.0-1.5)", 1.0, 1.5),
    ("moderate(1.5-2.5)", 1.5, 2.5),
    ("severe(2.5+)", 2.5, float("inf")),
]


def frag_bucket(ratio: float) -> str:
    if ratio == 1.0:
        return "none(=1.0)"
    if 1.0 < ratio <= 1.5:
        return "mild(1.0-1.5)"
    if 1.5 < ratio <= 2.5:
        return "moderate(1.5-2.5)"
    return "severe(2.5+)"


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print("Loading full scored pool...")
    print("=" * 60)
    df = pd.read_csv(
        INPUT_PATH, sep="\t",
        dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category",
               "domain_specificity": "float64", "npmi": "float64",
               "fragmentation_ratio": "float64", "fragmentation_pieces": "int32",
               "word_count": "int32"},
        keep_default_na=False,
        na_values={"domain_specificity": [""], "npmi": [""]},
    )
    df = df[df["term"].astype(str).str.strip() != ""].copy()
    print(f"Loaded {len(df):,} candidates")

    glued = df[df["shape"] == "glued"].copy()
    print(f"\n'glued' shape candidates (eligible for Group A): {len(glued):,}")

    valid_dom = glued["domain_specificity"].dropna()
    q1, q2, q3 = valid_dom.quantile([0.25, 0.5, 0.75])
    print(f"\nDomain-specificity quartile boundaries (recomputed from this pool):")
    print(f"  low:       <= {q1:.3f}")
    print(f"  medium:    {q1:.3f} to {q2:.3f}")
    print(f"  high:      {q2:.3f} to {q3:.3f}")
    print(f"  very_high: > {q3:.3f}")

    def dom_bucket(val):
        if pd.isna(val):
            return None
        if val <= q1:
            return "low"
        if val <= q2:
            return "medium"
        if val <= q3:
            return "high"
        return "very_high"

    glued["frag_bucket"] = glued["fragmentation_ratio"].apply(frag_bucket)
    glued["dom_bucket"] = glued["domain_specificity"].apply(dom_bucket)
    glued = glued[glued["dom_bucket"].notna()].copy()

    print("\n" + "=" * 60)
    print("GROUP A -- stratified grid")
    print("=" * 60)
    group_a_rows = []
    for frag_name, _, _ in FRAG_BUCKETS:
        for dom_name in ["low", "medium", "high", "very_high"]:
            cell = glued[(glued["frag_bucket"] == frag_name) & (glued["dom_bucket"] == dom_name)]
            n_available = len(cell)
            n_take = min(N_PER_CELL, n_available)
            sampled = cell.sample(n=n_take, random_state=SEED) if n_take > 0 else cell
            sampled = sampled.copy()
            sampled["sample_group"] = f"A_{frag_name}_{dom_name}"
            group_a_rows.append(sampled)
            flag = "  <-- SHORT" if n_take < N_PER_CELL else ""
            print(f"  A_{frag_name}_{dom_name:<10} available={n_available:>10,}  took={n_take:>4}{flag}")
    group_a = pd.concat(group_a_rows, ignore_index=True)
    print(f"\nGroup A total: {len(group_a):,}")

    print("\n" + "=" * 60)
    print("GROUP B -- special shapes")
    print("=" * 60)
    special = df[df["shape"].isin(["reconstructed_hyphen", "reconstructed_charge"])]
    print(f"Available: {len(special):,}")
    n_take_b = min(N_SPECIAL, len(special))
    group_b = special.sample(n=n_take_b, random_state=SEED).copy()
    group_b["sample_group"] = "B_SPECIAL_SHAPES"
    print(f"Took: {len(group_b):,}")

    print("\n" + "=" * 60)
    print("GROUP C -- pure random")
    print("=" * 60)
    n_take_c = min(N_RANDOM, len(df))
    group_c = df.sample(n=n_take_c, random_state=SEED).copy()
    group_c["sample_group"] = "C_PURE_RANDOM"
    print(f"Took: {len(group_c):,}")

    combined = pd.concat([group_a, group_b, group_c], ignore_index=True)
    combined["label"] = ""
    combined["notes"] = ""

    cols = ["sample_group", "term", "frequency", "dispersion", "domain_specificity",
            "npmi", "fragmentation_ratio", "fragmentation_pieces", "word_count",
            "shape", "label", "notes"]
    combined = combined[cols]

    full_path = OUT_DIR / "ALL_labeling_sample_combined_v2.tsv"
    combined.to_csv(full_path, sep="\t", index=False)
    print(f"\n{'=' * 60}")
    print(f"TOTAL SAMPLE: {len(combined):,} terms")
    print(f"Saved: {full_path}")

    terms_only = combined[["sample_group", "term", "word_count", "shape"]]
    terms_only_path = OUT_DIR / "terms_only_for_labeling_v2.tsv"
    terms_only.to_csv(terms_only_path, sep="\t", index=False)
    print(f"Saved: {terms_only_path}")

    dup_terms = combined["term"].duplicated().sum()
    print(f"\nDuplicate terms across the whole sample: {dup_terms} "
          f"(same term can land in more than one group -- expected, not an error)")

    print("\nSample composition by group:")
    print(combined["sample_group"].value_counts())


if __name__ == "__main__":
    main()
