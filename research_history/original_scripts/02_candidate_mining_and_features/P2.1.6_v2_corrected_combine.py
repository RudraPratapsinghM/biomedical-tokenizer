# ============================================================
# P2.1.6 v2 — Final Combine, CORRECTED
#
# Fix: fragmentation was one of four EQUALLY-weighted, averaged signals
# -- correlation with final_score was -0.298 (backwards), 90.3% of the
# top 236 were already whole (zero benefit from protection), ZERO
# hyphenated terms made the top 236 despite hyphenated compounds being
# P1's single strongest result (100% vs BioGPT's 0%).
#
# Root cause: fragmentation answers a DIFFERENT question than the other
# three signals. log_frequency/domain_specificity/npmi ask "is this a
# real, important term?" fragmentation asks "would protecting this
# actually help?" Averaging them equally let importance alone win,
# even for terms that gain nothing from protection.
#
# Fix: base_score = importance signals only (freq/domspec/npmi).
#      fragmentation becomes a MULTIPLICATIVE boost (1.0x neutral when
#      not fragmented -- matches P1's own precedent of protecting some
#      non-fragmenting terms too -- up to 2.0x when genuinely fragmented).
#      final_score = base_score * fragmentation_boost
#
# Also fixes a second real finding: comma-separated large numbers
# ("molecular weight of 60,000") slipping through as candidates --
# general pattern-based filter, not a hand-picked list.
# ============================================================

import pandas as pd
import numpy as np
import re
from kneed import KneeLocator
from pathlib import Path
import time

# ---------------- Config ----------------
INPUT_TSV      = Path(r"D:\TRANSFER\P2\00_inputs\corpus\P2.1.5_scored.tsv")
OUTPUT_TSV     = Path(r"D:\TRANSFER\P2\00_inputs\corpus\P2.1.6_tier1_final_v2.tsv")
KEEP_LIST_PATH = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")

TRAIL_PCT   = 0.05
TRAIL_FLOOR = 20
CLIP_PCTL   = (1, 99)
CURVE_DOWNSAMPLE = 500
MAX_FRAGMENTATION_BOOST = 1.0   # boost ranges 1.0x (neutral) to (1.0 + this)x

COMMA_NUMBER_RE = re.compile(r"\d{1,3}(,\d{3})+")

print("=" * 60)
print("P2.1.6 v2 — CORRECTED Final Combine")
print("=" * 60)

# ---------------- Load ----------------
print("\nLoading P2.1.5 scored table...")
t0 = time.time()
df = pd.read_csv(
    INPUT_TSV, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category",
           "domain_specificity": "float64", "npmi": "float64",
           "fragmentation_pieces": "int32", "word_count": "int32",
           "fragmentation_ratio": "float64"},
    keep_default_na=False,
    na_values={"domain_specificity": [""], "npmi": [""]},
)
df = df[df["term"].astype(str).str.strip() != ""].copy()
print(f"Loaded {len(df):,} candidates in {time.time()-t0:.0f}s")

df["log_frequency"] = np.log10(df["frequency"])

# ---------------- NEW: comma-number filter ----------------
print("\nApplying comma-number filter...")
comma_mask = df["term"].str.contains(COMMA_NUMBER_RE, regex=True)
n_comma = comma_mask.sum()
print(f"Removing {n_comma:,} candidates with comma-separated large numbers "
      f"(e.g. 'molecular weight of 60,000')")
df = df[~comma_mask].copy()
print(f"Remaining: {len(df):,}")

# ---------------- Fragmentation: ratio==1.0 -> not applicable (unchanged) ----------------
df["fragmentation_ratio_for_scoring"] = df["fragmentation_ratio"].where(df["fragmentation_ratio"] > 1.0, np.nan)
n_applicable = df["fragmentation_ratio_for_scoring"].notna().sum()
print(f"\nCandidates with genuine fragmentation evidence: {n_applicable:,} / {len(df):,}")

# ---------------- Normalize ----------------
def normalize(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    lo, hi = np.percentile(valid, CLIP_PCTL)
    clipped = series.clip(lo, hi)
    if hi == lo:
        return clipped * 0
    return (clipped - lo) / (hi - lo)

print("\nNormalizing signals...")
for col in ["log_frequency", "domain_specificity", "npmi", "fragmentation_ratio_for_scoring"]:
    df[f"{col}_norm"] = normalize(df[col])
    print(f"  {col:<32} -> {df[f'{col}_norm'].notna().sum():,} valid values")

# ---------------- CORRECTED COMBINE: base_score (3 importance signals) ----------------
print("\nComputing base_score (importance signals only: freq/domspec/npmi)...")
base_cols = ["log_frequency_norm", "domain_specificity_norm", "npmi_norm"]
base_matrix = df[base_cols].to_numpy()
base_valid_mask = ~np.isnan(base_matrix)
base_n_valid = base_valid_mask.sum(axis=1)
base_sums = np.nansum(base_matrix, axis=1)
df["base_score"] = np.where(base_n_valid > 0, base_sums / base_n_valid, np.nan)

# ---------------- Fragmentation as MULTIPLICATIVE boost ----------------
print("Computing fragmentation_boost (1.0x neutral -> up to "
      f"{1+MAX_FRAGMENTATION_BOOST:.1f}x for max fragmentation)...")
frag_norm = df["fragmentation_ratio_for_scoring_norm"]
df["fragmentation_boost"] = np.where(
    frag_norm.notna(),
    1.0 + MAX_FRAGMENTATION_BOOST * frag_norm.fillna(0),
    1.0  # neutral -- no evidence, no penalty, matches P1's own precedent
)

df["final_score"] = df["base_score"] * df["fragmentation_boost"]

before = len(df)
df = df[df["final_score"].notna()].copy()
print(f"Candidates with a usable final score: {len(df):,} / {before:,}")

# ---------------- Sort, elbow ----------------
print("\n" + "=" * 60)
print("Finding the elbow")
print("=" * 60)
df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
scores_sorted = df["final_score"].to_numpy()
n_total = len(scores_sorted)

sample_idx = np.arange(0, n_total, CURVE_DOWNSAMPLE)
sample_scores = scores_sorted[sample_idx]
sample_x = np.arange(len(sample_scores))

kl = KneeLocator(sample_x, sample_scores, curve="convex", direction="decreasing")
if kl.knee is None:
    raise RuntimeError("No elbow found.")
elbow_index = int(sample_idx[kl.knee])
print(f"Elbow found at index: {elbow_index:,} / {n_total:,}")
print(f"Score at elbow: {scores_sorted[elbow_index]:.4f}")

trail_size = max(round(TRAIL_PCT * elbow_index), TRAIL_FLOOR)
cutoff_index = min(elbow_index + trail_size, n_total)
print(f"Trail size: {trail_size:,}  |  Cutoff index: {cutoff_index:,}")

df["tier"] = "DROPPED"
df.loc[:elbow_index - 1, "tier"] = "CORE"
df.loc[elbow_index:cutoff_index - 1, "tier"] = "BORDERLINE"

n_core = (df["tier"] == "CORE").sum()
n_borderline = (df["tier"] == "BORDERLINE").sum()
n_dropped = (df["tier"] == "DROPPED").sum()
print(f"\nCORE: {n_core:,}  BORDERLINE: {n_borderline:,}  DROPPED: {n_dropped:,}")

# ---------------- Save ----------------
final_cols = [
    "term", "final_score", "base_score", "fragmentation_boost", "tier",
    "frequency", "dispersion", "domain_specificity", "npmi",
    "fragmentation_ratio", "fragmentation_pieces", "word_count", "shape",
]
output_df = df.loc[df["tier"] != "DROPPED", final_cols].copy()
output_df["decision"] = ""
output_df.to_csv(OUTPUT_TSV, sep="\t", index=False)
print(f"\nSaved: {OUTPUT_TSV}  ({OUTPUT_TSV.stat().st_size / 1e6:.1f} MB)")
print(f"Rows: {len(output_df):,}")

# ---------------- Validation: does the fix actually work? ----------------
print("\n" + "=" * 60)
print("VALIDATION — did the fix actually work?")
print("=" * 60)
core = df[df["tier"] == "CORE"].reset_index(drop=True)
core["rank"] = np.arange(1, len(core) + 1)

corr = df["final_score"].corr(df["fragmentation_pieces"])
print(f"New correlation (final_score vs fragmentation_pieces): {corr:.3f}  (was -0.298)")

hyphenated = df[df["term"].str.contains("-", regex=False)].copy()
hyphenated_ranked = hyphenated.merge(
    df[["term"]].reset_index().rename(columns={"index": "rank0"}),
    on="term", how="left"
)
hyphenated_ranked["rank"] = hyphenated_ranked["rank0"] + 1
for n in [236, 1000, 5000, 10000]:
    count = (hyphenated_ranked["rank"] <= n).sum()
    print(f"Hyphenated terms in top {n:>6,}: {count}  (was 0/1/13/49 before the fix)")

# ---------------- REPORTING ONLY: KEEP LIST ----------------
print("\n" + "=" * 60)
print("REPORTING — KEEP LIST cross-check")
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

keep_terms = load_keep_list_clean(KEEP_LIST_PATH)
df_full_idx = df.set_index("term")
tier_counts = {"CORE": 0, "BORDERLINE": 0, "DROPPED": 0, "NOT_IN_TABLE": 0}
for t in keep_terms:
    if t in df_full_idx.index:
        row = df_full_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        tier_counts[row["tier"]] += 1
    else:
        tier_counts["NOT_IN_TABLE"] += 1

print(f"Real KEEP LIST terms: {len(keep_terms):,} total")
for tier, count in tier_counts.items():
    print(f"  {tier:<14} {count:,}  ({count/len(keep_terms)*100:.1f}%)")

print("\n" + "=" * 60)
print("ALL DONE")
print("=" * 60)
