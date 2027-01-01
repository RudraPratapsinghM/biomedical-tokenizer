"""
ML / P2.1.2 -- Frequency + Dispersion Floors

Logic UNCHANGED from the fully verified source. Only paths repointed.

Usage:
    python ML_P2.1.2_floors.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

INPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.1_candidates_filtered.tsv")
OUTPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.2_survivors.tsv")
KEEP_LIST_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")

FREQ_FLOOR = 5
DISP_FLOOR = 3

print("=" * 60)
print("ML / P2.1.2 -- Frequency + Dispersion Floors")
print("=" * 60)
print("\nLoading P2.1.1 (fragment-filtered) candidate table...")
df = pd.read_csv(
    INPUT_TSV, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category"},
    keep_default_na=False, na_values=[],
)
df = df[df["term"].astype(str).str.strip() != ""].copy()
print(f"Loaded {len(df):,} candidates")

space_counts = df["term"].str.count(" ")
conditions = [
    df["shape"] == "reconstructed_hyphen",
    df["shape"] == "reconstructed_charge",
    space_counts == 0,
    space_counts == 1,
    space_counts == 2,
    space_counts == 3,
]
choices = ["hyphen compound", "charge compound", "unigram", "bigram", "trigram", "4-gram"]
df["group"] = np.select(conditions, choices, default="other")

before_counts = df["group"].value_counts()

print(f"\nApplying floors: frequency >= {FREQ_FLOOR}, dispersion >= {DISP_FLOOR}")
survivors = df[(df["frequency"] >= FREQ_FLOOR) & (df["dispersion"] >= DISP_FLOOR)].copy()
after_counts = survivors["group"].value_counts()

print(f"\nBEFORE: {len(df):,} total candidates")
print(f"AFTER:  {len(survivors):,} total candidates")
print(f"Removed: {len(df) - len(survivors):,} ({(1 - len(survivors)/len(df))*100:.1f}%)")
print()
print(f"{'GROUP':<18} {'BEFORE':>12} {'AFTER':>12} {'% KEPT':>8}")
for group in ["unigram", "bigram", "trigram", "4-gram", "hyphen compound", "charge compound"]:
    b = before_counts.get(group, 0)
    a = after_counts.get(group, 0)
    pct = (a / b * 100) if b else 0
    print(f"{group:<18} {b:>12,} {a:>12,} {pct:>7.1f}%")

survivors[["term", "frequency", "dispersion", "shape"]].to_csv(OUTPUT_TSV, sep="\t", index=False)
print(f"\nSaved: {OUTPUT_TSV}")
print(f"Size: {OUTPUT_TSV.stat().st_size / 1e6:.1f} MB")

print("\n" + "=" * 60)
print("VALIDATION -- real KEEP LIST terms")
print("=" * 60)


def load_keep_list_clean(path):
    terms = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "{" in line or "}" in line or line.endswith(":"):
                continue
            terms.append(line.lower())
    return terms


keep_terms_clean = load_keep_list_clean(KEEP_LIST_PATH)
print(f"KEEP LIST real terms: {len(keep_terms_clean):,}")
survivor_terms = set(survivors["term"])
lost = [t for t in keep_terms_clean if t not in survivor_terms]
print(f"\nReal KEEP LIST terms that DID NOT survive: {len(lost):,}")
if lost:
    print("Lost terms:", lost)
    print("(Reference from the original run: 3 known slash-notation losses -- balb/c, c57bl/6, dba/2.")
    print(" If the lost list here is meaningfully longer/different, investigate before moving on.)")
else:
    print("ALL real KEEP LIST terms survived the floors.")

print("\n" + "=" * 60)
print("ALL DONE -- P2.1.2_survivors.tsv ready for ML/P2.1.3 (domain-specificity)")
print("=" * 60)
