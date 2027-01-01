# ============================================================
# P2.1.4 (corrected) — NPMI (Collocation Strength)
#
# Fix added: candidates like "in vitro"/"a priori" were landing on nan
# because their only pair touches a stopword at the EDGE, and P2.1.4's
# exclusion rule (correctly built to protect middle-stopword terms like
# "loss of function") was discarding that pair with nothing left to
# fall back on.
#
# Fix, precisely scoped: ONLY for candidates whose first or last word is
# itself a stopword (the exact P2.1.1 rescue condition) AND which have
# zero content-only pairs, fall back to the RAW (non-excluded) edge-pair
# score. This is safe because that candidate already passed P2.1.1's
# 0.263 cohesion threshold to exist in the pool at all -- the raw score
# is already-validated evidence, not a new guess. Middle-stopword terms
# like "loss of function" never touched P2.1.1's edge check and are
# NOT eligible for this fallback -- they correctly stay nan.
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import re
import time

# ---------------- Config ----------------
CORPUS_PATH     = Path(r"D:\TRANSFER\P2\00_inputs\corpus\corpus_moses_vanilla.txt")
FULL_TABLE_PATH = Path(r"D:\TRANSFER\P2\00_inputs\corpus\word_freqs_corpus_moses_vanilla_cleaned.tsv")
SURVIVOR_PATH   = Path(r"D:\TRANSFER\P2\00_inputs\corpus\P2.1.3_scored.tsv")
OUTPUT_TSV      = Path(r"D:\TRANSFER\P2\00_inputs\corpus\P2.1.4_scored.tsv")
KEEP_LIST_PATH  = Path(r"D:\TRANSFER\P2\00_inputs\baselines\KEEP LIST.txt")

MISSING_PAIR_FLOOR_COUNT = 0.5
WORD_SPLIT_RE = re.compile(r"[\s-]+")
DIGIT_RE = re.compile(r"^\d+$")

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being", "by", "with", "as",
    "that", "this", "these", "those", "it", "its", "from", "which", "not",
    "no", "so", "if", "than", "then", "also", "can", "may", "could", "would",
    "will", "shall", "has", "have", "had", "do", "does", "did", "we", "our",
}

print("=" * 60)
print("P2.1.4 (corrected) — NPMI")
print("=" * 60)

# ---------------- Rescan for real stopword + digit frequencies ----------------
print("\nRescanning corpus for stopword + digit frequencies...")
t0 = time.time()
stopword_counts = {w: 0 for w in STOPWORDS}
digit_counts = {}
with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        for tok in line.split():
            tl = tok.lower()
            if tl in stopword_counts:
                stopword_counts[tl] += 1
            elif DIGIT_RE.match(tok):
                digit_counts[tok] = digit_counts.get(tok, 0) + 1
print(f"Done in {time.time()-t0:.0f}s")

# ---------------- Build lookups ----------------
print("\nLoading full pre-floor table, building lookups...")
full_df = pd.read_csv(
    FULL_TABLE_PATH, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category"},
    keep_default_na=False, na_values=[],
)
full_df = full_df[full_df["term"].astype(str).str.strip() != ""].copy()

uni_mask = (full_df["shape"] == "glued") & (full_df["term"].str.count(" ") == 0)
unigram_freq = dict(zip(full_df.loc[uni_mask, "term"], full_df.loc[uni_mask, "frequency"]))
unigram_freq.update(stopword_counts)
unigram_freq.update(digit_counts)

bi_mask = (full_df["shape"] == "glued") & (full_df["term"].str.count(" ") == 1)
bigram_freq = {}
for term, freq in zip(full_df.loc[bi_mask, "term"], full_df.loc[bi_mask, "frequency"]):
    w1, w2 = term.split(" ", 1)
    bigram_freq[(w1, w2)] = int(freq)

N = int(full_df.loc[uni_mask, "frequency"].sum()) + sum(stopword_counts.values()) + sum(digit_counts.values())
print(f"Lookups ready. N={N:,}")

# ---------------- NPMI scoring, WITH the edge-rescue fallback ----------------
def npmi_pair(w1: str, w2: str) -> float:
    c1 = unigram_freq.get(w1, 0)
    c2 = unigram_freq.get(w2, 0)
    c12 = bigram_freq.get((w1, w2), None)
    if c1 == 0 or c2 == 0:
        return -1.0
    if c12 is None:
        c12 = MISSING_PAIR_FLOOR_COUNT
    p1, p2, p12 = c1 / N, c2 / N, c12 / N
    pmi = np.log(p12 / (p1 * p2))
    return float(pmi / (-np.log(p12)))


def get_words(term: str, shape: str):
    if shape == "reconstructed_hyphen":
        return term.split("-")
    return [w for w in WORD_SPLIT_RE.split(term) if w]


def score_npmi(term: str, shape: str):
    if shape == "reconstructed_charge":
        return np.nan
    words = get_words(term, shape)
    if len(words) < 2:
        return np.nan

    pairs = list(zip(words[:-1], words[1:]))
    content_pairs = [(w1, w2) for w1, w2 in pairs
                      if w1.lower() not in STOPWORDS and w2.lower() not in STOPWORDS]

    if content_pairs:
        return min(npmi_pair(w1, w2) for w1, w2 in content_pairs)

    # No content-only pairs. Only fall back to raw edge cohesion if this
    # term's FIRST or LAST word is itself a stopword -- the exact P2.1.1
    # rescue condition. Middle-stopword terms (loss of function) never
    # meet this and correctly stay nan.
    first_is_stop = words[0].lower() in STOPWORDS
    last_is_stop = words[-1].lower() in STOPWORDS
    if first_is_stop or last_is_stop:
        raw_scores = []
        if first_is_stop:
            raw_scores.append(npmi_pair(words[0], words[1]))
        if last_is_stop:
            raw_scores.append(npmi_pair(words[-2], words[-1]))
        return max(raw_scores)

    return np.nan  # genuine no-evidence case, stays honest nan

# ---------------- Load survivors, score ----------------
print("\nLoading P2.1.3 survivor table...")
df = pd.read_csv(
    SURVIVOR_PATH, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category",
           "domain_specificity": "float64"},
    keep_default_na=False,
    na_values={"domain_specificity": [""]},
)
df = df[df["term"].astype(str).str.strip() != ""].copy()
print(f"Loaded {len(df):,} candidates")

print("Scoring NPMI (with edge-rescue fallback)...")
df["npmi"] = [score_npmi(t, s) for t, s in zip(df["term"], df["shape"])]
print("Done.")

# ---------------- Save ----------------
df.to_csv(OUTPUT_TSV, sep="\t", index=False)
print(f"\nSaved: {OUTPUT_TSV}  ({OUTPUT_TSV.stat().st_size / 1e6:.1f} MB)")

# ---------------- Validation ----------------
print("\n" + "=" * 60)
print("VALIDATION — spot check")
print("=" * 60)
spot_check = ["patients with", "polymerase chain reaction",
              "beta-galactosidase", "chain reaction", "cell membrane",
              "dose-dependent", "alpha-fetoprotein", "loss of function",
              "in vitro", "a priori", "per os", "il-6", "il-1"]

df_idx = df.set_index("term")
print(f"{'TERM':<28} {'DOMAIN_SPEC':>12} {'NPMI':>10}")
print("-" * 52)
for t in spot_check:
    if t in df_idx.index:
        row = df_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        ds, nm = row["domain_specificity"], row["npmi"]
        nm_str = f"{nm:>10.2f}" if not pd.isna(nm) else f"{'nan (n/a)':>10}"
        print(f"{t:<28} {ds:>12.2f} {nm_str}")
    else:
        print(f"{t:<28} NOT in survivor table")

print("\n" + "=" * 60)
print("VALIDATION — KEEP LIST multi-word coverage")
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
multiword_keep_terms = [t for t in keep_terms if " " in t or "-" in t]

found_npmi, na_count = [], 0
for t in multiword_keep_terms:
    if t in df_idx.index:
        row = df_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if not pd.isna(row["npmi"]):
            found_npmi.append(row["npmi"])
        else:
            na_count += 1

found_npmi = np.array(found_npmi)
print(f"Multi-word KEEP LIST terms with a REAL NPMI score: {len(found_npmi):,} / {len(multiword_keep_terms):,}")
print(f"(compare to before this fix: 106 real / 10 n/a)")
print(f"Honestly n/a: {na_count:,}")
for p in [0, 5, 10, 25, 50, 75, 90, 100]:
    print(f"  p{p:<4} = {np.percentile(found_npmi, p):.3f}")

print("\n" + "=" * 60)
print("ALL DONE — P2.1.4_scored.tsv ready for P2.1.5 (fragmentation)")
print("=" * 60)
