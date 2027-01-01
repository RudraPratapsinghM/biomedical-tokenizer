"""
ML / P2.1.4 -- NPMI (Collocation Strength), with edge-rescue fallback

Logic UNCHANGED from the fully verified, final-fixed source. Only paths
repointed. Stopword-touching pairs are excluded from the weakest-link
calculation (stopwords are trivially "weak" with everything); but for
candidates whose edge stopword already survived P2.1.1's cohesion check
(e.g. "in vitro", "a priori"), falls back to the raw edge-pair score
instead of leaving them nan -- that raw score is already-validated
evidence, not a new guess. Middle-stopword terms ("loss of function")
correctly stay nan, since they never touched P2.1.1's edge check.

Usage:
    python ML_P2.1.4_npmi.py
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

CORPUS_PATH = Path(r"D:\TRANSFER\P2\10_full_corpus_run\corpus_train_sample_mixed.txt")
FULL_TABLE_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\word_freqs_corpus_train_sample_mixed.tsv")
SURVIVOR_PATH = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.3_scored.tsv")
OUTPUT_TSV = Path(r"D:\TRANSFER\P2\ML\pipeline\P2.1.4_scored.tsv")

MISSING_PAIR_FLOOR_COUNT = 0.5

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being", "by", "with", "as",
    "that", "this", "these", "those", "it", "its", "from", "which", "not",
    "no", "so", "if", "than", "then", "also", "can", "may", "could", "would",
    "will", "shall", "has", "have", "had", "do", "does", "did", "we", "our",
}
DIGIT_RE = re.compile(r"^\d+$")
WORD_SPLIT_RE = re.compile(r"[\s-]+")

print("=" * 60)
print("ML / P2.1.4 -- NPMI (with edge-rescue fallback)")
print("=" * 60)

print("\nRescanning corpus for real stopword + digit frequencies...")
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
print(f"Unigram lookup size: {len(unigram_freq):,}")

bi_mask = (full_df["shape"] == "glued") & (full_df["term"].str.count(" ") == 1)
bigram_freq = {}
for term, freq in zip(full_df.loc[bi_mask, "term"], full_df.loc[bi_mask, "frequency"]):
    w1, w2 = term.split(" ", 1)
    bigram_freq[(w1, w2)] = int(freq)
print(f"Bigram lookup size: {len(bigram_freq):,}")

N = int(full_df.loc[uni_mask, "frequency"].sum()) + sum(stopword_counts.values()) + sum(digit_counts.values())
print(f"Total corpus tokens (N): {N:,}")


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
    content_scores = []
    edge_scores = []
    for i, (w1, w2) in enumerate(pairs):
        s = npmi_pair(w1, w2)
        touches_stopword = w1.lower() in STOPWORDS or w2.lower() in STOPWORDS
        if not touches_stopword:
            content_scores.append(s)
        if i == 0 and w1.lower() in STOPWORDS:
            edge_scores.append(s)
        if i == len(pairs) - 1 and w2.lower() in STOPWORDS:
            edge_scores.append(s)

    if content_scores:
        return min(content_scores)
    if edge_scores:
        return max(edge_scores)
    return np.nan


print("\nLoading P2.1.3 survivor table...")
df = pd.read_csv(
    SURVIVOR_PATH, sep="\t",
    dtype={"term": str, "frequency": "int32", "dispersion": "int32", "shape": "category",
           "domain_specificity": "float64"},
    keep_default_na=False, na_values={"domain_specificity": [""]},
)
df = df[df["term"].astype(str).str.strip() != ""].copy()
print(f"Loaded {len(df):,} candidates")

print("Scoring NPMI (with edge-rescue fallback)...")
df["npmi"] = [score_npmi(t, s) for t, s in zip(df["term"], df["shape"])]
print("Done.")

df.to_csv(OUTPUT_TSV, sep="\t", index=False)
print(f"\nSaved: {OUTPUT_TSV}  ({OUTPUT_TSV.stat().st_size/1e6:.1f} MB)")

print("\n" + "=" * 60)
print("VALIDATION -- spot check")
print("=" * 60)
df_idx = df.set_index("term")
spot = ["patients with", "polymerase chain reaction", "beta-galactosidase",
        "loss of function", "in vitro", "a priori", "per os"]
for t in spot:
    if t in df_idx.index:
        row = df_idx.loc[t]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        npmi_val = row["npmi"]
        print(f"  {t:<30} npmi={'nan' if pd.isna(npmi_val) else f'{npmi_val:.3f}'}")
    else:
        print(f"  {t:<30} NOT in this corpus")
print("\nExpect: 'in vitro'/'a priori'/'per os' show REAL positive numbers (edge-rescue working).")
print("Expect: 'loss of function' stays nan (middle-stopword, correctly NOT rescued).")
print("\nALL DONE -- P2.1.4_scored.tsv ready for ML/P2.1.5 (fragmentation)")
